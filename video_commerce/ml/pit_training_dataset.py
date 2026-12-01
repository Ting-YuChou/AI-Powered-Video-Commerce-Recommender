"""Fail-closed reader for immutable manifest-guarded PIT Parquet datasets."""

from __future__ import annotations

from collections import OrderedDict, Counter
from dataclasses import dataclass, replace
import hashlib
import json
import os
from pathlib import Path
import shutil
import sqlite3
import time
from typing import Any, Dict, List, Mapping

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from video_commerce.common.feature_history_contracts import payload_sha256
from video_commerce.common.models import CandidateProduct, UserFeatures
from video_commerce.ml.content_artifacts import (
    SUPPORTED_CONTENT_ARTIFACT_SCHEMA_VERSIONS,
    attach_content_artifact_lineage,
    content_artifact_suffix,
    decode_content_feature_artifact,
    estimated_decoded_size,
    load_content_feature_artifact,
)
from video_commerce.ml.candidate_embedding_sidecar import (
    CANDIDATE_SIDECAR_SCHEMA_VERSION,
    CandidateEmbeddingSidecar,
)
from video_commerce.ml.ranking_features import FeatureBundle
from video_commerce.ml.din import parse_din_behavior_sequences
from video_commerce.ml.ranking_training import (
    RANKING_LABEL_DEFINITION_VERSION,
    AttributionFacts,
    RankingTrainingExample,
)
from video_commerce.ml.pit_streaming import (
    PitSpoolBuilder,
    VerifiedPitSource,
    iter_arrow_batch_rows,
)


class PitTrainingDatasetError(ValueError):
    """Raised when a PIT export cannot be safely used for model training."""


class PitTrainingDatasetUnavailable(PitTrainingDatasetError):
    """Raised while a greenfield deployment is waiting for its first pointer."""


class PitDatasetQualityError(PitTrainingDatasetError):
    """Raised when a well-formed PIT manifest fails a data-quality threshold."""


def validate_pit_manifest_quality(
    manifest: Mapping[str, Any],
    *,
    min_online_offline_parity_ratio: float,
    max_quarantine_ratio: float,
) -> Dict[str, float]:
    """Fail closed on low online/offline parity or a high quarantine share."""
    try:
        parity = float(manifest["online_offline_parity_ratio"])
        row_count = int(manifest["row_count"])
        quarantine_count = int(manifest.get("quarantine_row_count", 0))
    except (KeyError, TypeError, ValueError) as exc:
        raise PitDatasetQualityError(
            "PIT dataset manifest is missing parity or quarantine counts"
        ) from exc
    if not np.isfinite(parity) or not 0.0 <= parity <= 1.0:
        raise PitDatasetQualityError("PIT dataset parity ratio is invalid")
    if row_count < 0 or quarantine_count < 0:
        raise PitDatasetQualityError("PIT dataset row counts are invalid")
    total = row_count + quarantine_count
    quarantine_ratio = quarantine_count / total if total else 0.0
    if parity < float(min_online_offline_parity_ratio):
        raise PitDatasetQualityError(
            f"PIT dataset online/offline parity {parity:.6f} is below "
            f"{float(min_online_offline_parity_ratio):.6f}"
        )
    if quarantine_ratio > float(max_quarantine_ratio):
        raise PitDatasetQualityError(
            f"PIT dataset quarantine ratio {quarantine_ratio:.6f} exceeds "
            f"{float(max_quarantine_ratio):.6f}"
        )
    return {
        "online_offline_parity_ratio": parity,
        "quarantine_ratio": quarantine_ratio,
    }


@dataclass(frozen=True)
class PitTrainingDataset:
    dataset_version: str
    materialization_run_id: str
    feature_definition_version: str
    label_definition_version: str
    manifest_uri: str
    iceberg_snapshot_id: str
    schema_hash: str
    quarantine_rows: int
    examples: List[RankingTrainingExample]
    candidate_embedding_sidecar: Dict[str, Any] | None = None
    attribution_cutoff: float = 0.0
    min_as_of_ts: float = 0.0
    max_as_of_ts: float = 0.0
    manifest_sha256: str = ""


class RankingTrainingSource:
    """Re-iterable typed ranking examples backed by one verified SQLite spool."""

    def __init__(
        self,
        source: VerifiedPitSource,
        *,
        feature_definition_version: str,
        label_definition_version: str,
        content_cache_bytes: int = 512 * 1024 * 1024,
        observability=None,
    ) -> None:
        self.source = source
        self.feature_definition_version = str(feature_definition_version)
        self.label_definition_version = str(label_definition_version)
        self.content_cache_bytes = max(0, int(content_cache_bytes))
        self._content_cache: OrderedDict[str, tuple[int, Any]] = OrderedDict()
        self._content_cache_size = 0
        self._candidate_sidecar = self._load_candidate_sidecar()
        self.observability = observability

    @property
    def path(self) -> Path:
        return self.source.path

    @property
    def work_dir(self) -> Path:
        return self.source.path.parent.parent / "work"

    @property
    def row_count(self) -> int:
        return self.source.row_count

    @property
    def group_count(self) -> int:
        return self.source.group_count

    @property
    def lineage(self) -> Mapping[str, Any]:
        return dict(self.source.metadata.get("lineage") or {})

    def __getattr__(self, name: str):
        lineage_aliases = {
            "dataset_version": "dataset_version",
            "materialization_run_id": "materialization_run_id",
            "manifest_uri": "manifest_uri",
            "iceberg_snapshot_id": "iceberg_snapshot_id",
            "schema_hash": "schema_hash",
            "quarantine_rows": "quarantine_rows",
            "attribution_cutoff": "attribution_cutoff",
            "min_as_of_ts": "min_as_of_ts",
            "max_as_of_ts": "max_as_of_ts",
            "manifest_sha256": "manifest_sha256",
        }
        if name in lineage_aliases:
            return self.lineage.get(lineage_aliases[name])
        if name == "candidate_embedding_sidecar":
            return self.lineage.get("candidate_embedding_sidecar")
        raise AttributeError(name)

    def assign_splits(
        self,
        *,
        holdout_days: int,
        attribution_cutoff: float,
        validation_fraction: float,
        calibration_fraction: float = 0.0,
        purge_seconds: float = 0.0,
    ) -> None:
        self.source.assign_ranking_splits(
            holdout_days=holdout_days,
            attribution_cutoff=attribution_cutoff,
            validation_fraction=validation_fraction,
            calibration_fraction=calibration_fraction,
            purge_seconds=purge_seconds,
        )

    def row_count_for_split(self, split: str) -> int:
        return self.source.row_count_for_split(split)

    def reindex_value_buckets(self, resolver) -> None:
        def resolve_payload(payload: Mapping[str, Any]) -> int:
            metadata = payload.get("product_metadata")
            if metadata is None and payload.get("product_metadata_json") is not None:
                metadata = json.loads(payload["product_metadata_json"])
            return int(resolver(metadata if isinstance(metadata, dict) else {}))

        self.source.reindex_value_buckets(resolve_payload)

    def compute_value_transform_stats(self, **kwargs):
        return self.source.compute_value_transform_stats(**kwargs)

    def reindex_value_labels(self, label_builder):
        rejected = Counter()

        def resolve(payload):
            example = PitTrainingDatasetReader._normalize_training_row(
                payload, self.feature_definition_version, self.label_definition_version
            )
            labels = label_builder.build(example.attribution)
            if labels.value_rejection_reason:
                rejected[labels.value_rejection_reason] += 1
            return labels.business_value, labels.value_mask

        self.source.reindex_value_labels(resolve)
        return dict(rejected)

    def value_mask_coverage(self, split: str = "training") -> float:
        return self.source.value_mask_coverage(split)

    def evaluation_slice_stats(self) -> Mapping[str, Any]:
        exposures: dict[str, int] = {}
        prices_db = sqlite3.connect(":memory:")
        prices_db.execute("CREATE TABLE prices(value REAL NOT NULL)")
        try:
            for examples in self.iter_example_batches(
                split="training", batch_rows=1024, seed=42, epoch=0
            ):
                for example in examples:
                    product_id = str(example.bundle.candidate.product_id)
                    exposures[product_id] = exposures.get(product_id, 0) + 1
                    prices_db.execute(
                        "INSERT INTO prices(value) VALUES (?)",
                        (
                            float(
                                example.bundle.product_metadata.get("price", 0.0) or 0.0
                            ),
                        ),
                    )
            prices_db.commit()
            count = int(prices_db.execute("SELECT COUNT(*) FROM prices").fetchone()[0])
            if count:
                position = (count - 1) * 0.9
                lower_index = int(np.floor(position))
                upper_index = int(np.ceil(position))
                lower = float(
                    prices_db.execute(
                        "SELECT value FROM prices ORDER BY value LIMIT 1 OFFSET ?",
                        (lower_index,),
                    ).fetchone()[0]
                )
                upper = float(
                    prices_db.execute(
                        "SELECT value FROM prices ORDER BY value LIMIT 1 OFFSET ?",
                        (upper_index,),
                    ).fetchone()[0]
                )
                price_p90 = lower + (upper - lower) * (position - lower_index)
            else:
                price_p90 = float("inf")
        finally:
            prices_db.close()
        ordered = sorted(exposures, key=lambda product: (-exposures[product], product))
        head_count = max(1, int(np.ceil(len(ordered) * 0.2))) if ordered else 0
        return {
            "exposures": exposures,
            "head_products": frozenset(ordered[:head_count]),
            "high_price_threshold": price_p90,
        }

    def iter_example_batches(
        self,
        *,
        split: str,
        batch_rows: int,
        seed: int,
        epoch: int = 0,
    ):
        for rows in self.source.iter_group_batches(
            split=split,
            batch_rows=batch_rows,
            seed=seed,
            epoch=epoch,
        ):
            if self.observability is not None:
                self.observability.observe_pit_stream_batch("ranking", len(rows))
            examples = []
            for row in rows:
                example = PitTrainingDatasetReader._normalize_training_row(
                    row,
                    self.feature_definition_version,
                    self.label_definition_version,
                )
                reference = example.bundle.context.get("content_feature_ref")
                if isinstance(reference, dict):
                    example = replace(
                        example,
                        multimodal_content=self._load_content(reference),
                    )
                if self._candidate_sidecar is not None:
                    values = self._candidate_sidecar.get(
                        example.bundle.candidate.product_id,
                        as_of_ts=example.bundle.as_of_ts,
                    )
                    embeddings: Dict[str, Any] = {}
                    if values is not None:
                        presence = values.pop("presence")
                        for index, modality in enumerate(
                            ("image", "text", "two_tower")
                        ):
                            if bool(presence[index]):
                                embeddings[modality] = values[modality].tolist()
                        embeddings["available_at"] = float(values["available_at"])
                    example = replace(example, candidate_embeddings=embeddings)
                examples.append(example)
            yield examples

    def _load_candidate_sidecar(self):
        reference = self.lineage.get("candidate_embedding_sidecar")
        if not isinstance(reference, dict):
            return None
        relative = str(reference.get("staged_path") or "")
        if not relative:
            return None
        return CandidateEmbeddingSidecar.load_memmap(self.path / relative)

    def _load_content(self, reference: Mapping[str, Any]):
        digest = str(reference.get("sha256") or "")
        cached = self._content_cache.pop(digest, None)
        if cached is not None:
            if self.observability is not None:
                self.observability.record_pit_stream_cache("hit")
            self._content_cache[digest] = cached
            return cached[1]
        schema = str(reference.get("schema_version") or "")
        path = self.path / "content" / f"{digest}{content_artifact_suffix(schema)}"
        if self.observability is not None:
            self.observability.record_pit_stream_cache("miss")
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise PitTrainingDatasetError("staged content artifact checksum mismatch")
        try:
            features, created_at = decode_content_feature_artifact(raw, schema)
            attach_content_artifact_lineage(
                features,
                uri=str(reference.get("uri") or ""),
                sha256=digest,
                schema_version=schema,
                created_at=(
                    reference.get("created_at")
                    if reference.get("created_at") is not None
                    else created_at
                ),
            )
        except ValueError as exc:
            raise PitTrainingDatasetError(
                f"staged content artifact is invalid: {exc}"
            ) from exc
        # The budget counts decoded memory: a compact v4 archive decodes to as
        # many Python floats as the JSON encoding of the same features.
        size = estimated_decoded_size(features)
        if size <= self.content_cache_bytes:
            while (
                self._content_cache
                and self._content_cache_size + size > self.content_cache_bytes
            ):
                _, (evicted_size, _) = self._content_cache.popitem(last=False)
                self._content_cache_size -= evicted_size
            self._content_cache[digest] = (size, features)
            self._content_cache_size += size
        return features


def arrow_schema_sha256(schema: pa.Schema) -> str:
    return hashlib.sha256(schema.serialize().to_pybytes()).hexdigest()


class PitTrainingDatasetReader:
    """Resolve latest once, pin one manifest, and validate every shard before loading."""

    def __init__(
        self,
        object_storage,
        *,
        expected_feature_definition_version: str,
        expected_label_definition_version: str = RANKING_LABEL_DEFINITION_VERSION,
        require_candidate_sidecar: bool = False,
        observability=None,
        min_online_offline_parity_ratio: float | None = None,
        max_quarantine_ratio: float | None = None,
    ):
        self.object_storage = object_storage
        self.expected_feature_definition_version = expected_feature_definition_version
        self.expected_label_definition_version = expected_label_definition_version
        self.require_candidate_sidecar = require_candidate_sidecar
        self.observability = observability
        if min_online_offline_parity_ratio is None or max_quarantine_ratio is None:
            from video_commerce.common.config import FeatureLakeConfig

            feature_lake = FeatureLakeConfig()
            if min_online_offline_parity_ratio is None:
                min_online_offline_parity_ratio = (
                    feature_lake.pit_min_online_offline_parity_ratio
                )
            if max_quarantine_ratio is None:
                max_quarantine_ratio = feature_lake.pit_max_quarantine_ratio
        self.min_online_offline_parity_ratio = float(min_online_offline_parity_ratio)
        self.max_quarantine_ratio = float(max_quarantine_ratio)

    def _validate_quality(self, manifest: Mapping[str, Any]) -> Dict[str, float]:
        return validate_pit_manifest_quality(
            manifest,
            min_online_offline_parity_ratio=self.min_online_offline_parity_ratio,
            max_quarantine_ratio=self.max_quarantine_ratio,
        )

    async def read(self, dataset_uri: str) -> PitTrainingDataset:
        try:
            return await self._read_pinned(dataset_uri)
        except PitTrainingDatasetUnavailable:
            raise
        except PitTrainingDatasetError as exc:
            if self.observability is not None:
                self.observability.record_pit_manifest_validation_failure(
                    type(exc).__name__
                )
            raise

    async def validate_and_stage(
        self,
        dataset_uri: str,
        *,
        staging_dir: str | Path,
        batch_rows: int,
        max_group_rows: int,
        max_bytes: int,
        content_cache_bytes: int = 512 * 1024 * 1024,
    ) -> RankingTrainingSource:
        """Validate a pinned manifest batchwise before exposing any training row."""
        validation_started = time.monotonic()
        pointer = await self._read_json_uri(dataset_uri, kind="latest pointer")
        manifest_uri = str(pointer.get("manifest_uri") or "").strip()
        pointer_run_id = str(pointer.get("materialization_run_id") or "").strip()
        if not manifest_uri or not pointer_run_id:
            raise PitTrainingDatasetError(
                "PIT latest pointer is missing manifest_uri or materialization_run_id"
            )
        manifest = await self._read_json_uri(manifest_uri, kind="manifest")
        try:
            contract = self._validate_streaming_manifest(manifest, pointer_run_id)
        except PitTrainingDatasetError as exc:
            if self.observability is not None:
                self.observability.record_pit_manifest_validation_failure(
                    type(exc).__name__
                )
            raise
        manifest_sha = payload_sha256(manifest)
        sidecar_reference = self._validate_candidate_sidecar_reference(
            manifest.get("candidate_embedding_sidecar"),
            minimum_as_of=contract["min_as_of_ts"],
        )
        lineage = {
            **contract,
            "manifest_uri": manifest_uri,
            "manifest_sha256": manifest_sha,
            "pit_reader_mode": "streaming",
            "pit_stream_contract_version": "pit_stream_v1",
            "candidate_embedding_sidecar": sidecar_reference,
        }
        builder = PitSpoolBuilder(
            staging_dir,
            generation_id=f"ranking-{manifest_sha}",
            kind="ranking",
            max_group_rows=max_group_rows,
            max_bytes=max_bytes,
            lineage=lineage,
        )
        content_references: dict[str, dict[str, Any]] = {}
        try:
            pinned_schema: pa.Schema | None = None
            seen_rows = 0
            for shard in manifest["shards"]:
                path, cleanup = await self._materialize_streaming_shard(shard)
                try:
                    parquet = pq.ParquetFile(path)
                    schema = parquet.schema_arrow
                    if arrow_schema_sha256(schema) != contract["schema_hash"]:
                        raise PitTrainingDatasetError(
                            f"PIT Parquet shard schema mismatch for {shard['uri']}"
                        )
                    if pinned_schema is None:
                        pinned_schema = schema
                    elif schema != pinned_schema:
                        raise PitTrainingDatasetError(
                            "PIT Parquet shard schema mismatch"
                        )
                    for batch in parquet.iter_batches(
                        batch_size=max(1, int(batch_rows))
                    ):
                        spool_rows = []
                        for row in iter_arrow_batch_rows(batch):
                            example = self._normalize_training_row(
                                row,
                                contract["feature_definition_version"],
                                contract["label_definition_version"],
                            )
                            reference = example.bundle.context.get(
                                "content_feature_ref"
                            )
                            if reference is not None:
                                if not isinstance(reference, dict):
                                    raise PitTrainingDatasetError(
                                        "content artifact reference must be an object"
                                    )
                                content_references[
                                    str(reference.get("sha256") or "")
                                ] = dict(reference)
                            spool_rows.append(
                                {
                                    "group_id": example.impression_id,
                                    "row_id": example.observation_id,
                                    "as_of_ts": example.bundle.as_of_ts,
                                    "business_value": example.attribution.attributed_value,
                                    "value_bucket": -1,
                                    "is_purchase": example.attribution.attributed_purchase,
                                    "payload": row,
                                }
                            )
                        builder.add_rows(spool_rows)
                        seen_rows += len(spool_rows)
                finally:
                    if cleanup and os.path.exists(path):
                        os.remove(path)
            if seen_rows != int(manifest["row_count"]):
                raise PitTrainingDatasetError(
                    f"PIT dataset row count mismatch: expected {manifest['row_count']}, got {seen_rows}"
                )
            for reference in content_references.values():
                await self._stage_content_artifact(reference, builder.staging_path)
            if sidecar_reference is not None:
                await self._stage_candidate_sidecar(
                    sidecar_reference, builder.staging_path
                )
            verified = builder.finalize(expected_rows=seen_rows)
            source = RankingTrainingSource(
                verified,
                feature_definition_version=contract["feature_definition_version"],
                label_definition_version=contract["label_definition_version"],
                content_cache_bytes=content_cache_bytes,
                observability=self.observability,
            )
            if self.observability is not None:
                try:
                    import psutil

                    peak_rss = int(psutil.Process().memory_info().rss)
                except Exception:
                    peak_rss = 0
                self.observability.observe_pit_stream_validation(
                    kind="ranking",
                    duration_seconds=time.monotonic() - validation_started,
                    rows=verified.row_count,
                    staging_bytes=verified.staging_bytes,
                    largest_group_rows=int(
                        verified.metadata.get("largest_group_rows", 0)
                    ),
                    peak_rss_bytes=peak_rss,
                )
            return source
        except Exception:
            builder.abort()
            if self.observability is not None:
                self.observability.record_pit_stream_failure("validation")
            raise

    def _validate_streaming_manifest(
        self, manifest: Mapping[str, Any], pointer_run_id: str
    ) -> dict[str, Any]:
        if manifest.get("status") != "complete":
            raise PitTrainingDatasetError("PIT dataset manifest is not complete")
        run_id = str(manifest.get("materialization_run_id") or "").strip()
        if run_id != pointer_run_id:
            raise PitTrainingDatasetError(
                "PIT latest pointer and manifest materialization_run_id do not match"
            )
        feature_version = str(manifest.get("feature_definition_version") or "")
        label_version = str(manifest.get("label_definition_version") or "")
        if feature_version != self.expected_feature_definition_version:
            raise PitTrainingDatasetError(
                "PIT dataset feature definition version does not match the trainer"
            )
        if label_version != self.expected_label_definition_version:
            raise PitTrainingDatasetError(
                "PIT dataset label definition version does not match the trainer"
            )
        schema_hash = str(manifest.get("schema_hash") or "")
        if len(schema_hash) != 64:
            raise PitTrainingDatasetError(
                "PIT dataset manifest has invalid schema hash"
            )
        if not manifest.get("iceberg_table_id") or not manifest.get(
            "iceberg_snapshot_id"
        ):
            raise PitTrainingDatasetError(
                "PIT dataset manifest is missing Iceberg table or snapshot ID"
            )
        shards = manifest.get("shards")
        if not isinstance(shards, list) or not shards:
            raise PitTrainingDatasetError("PIT dataset manifest has no Parquet shards")
        try:
            attribution_cutoff = float(manifest["attribution_cutoff"])
            min_as_of_ts = float(manifest["min_as_of_ts"])
            max_as_of_ts = float(manifest["max_as_of_ts"])
            row_count = int(manifest["row_count"])
        except (KeyError, TypeError, ValueError) as exc:
            raise PitTrainingDatasetError(
                "PIT dataset manifest metadata is invalid"
            ) from exc
        if (
            row_count < 0
            or not all(
                np.isfinite(value)
                for value in (attribution_cutoff, min_as_of_ts, max_as_of_ts)
            )
            or min_as_of_ts > max_as_of_ts
            or max_as_of_ts > attribution_cutoff
        ):
            raise PitTrainingDatasetError(
                "PIT dataset manifest metadata is inconsistent"
            )
        quality = self._validate_quality(manifest)
        return {
            **quality,
            "dataset_version": str(manifest.get("dataset_version") or ""),
            "materialization_run_id": run_id,
            "feature_definition_version": feature_version,
            "label_definition_version": label_version,
            "iceberg_snapshot_id": str(manifest["iceberg_snapshot_id"]),
            "schema_hash": schema_hash,
            "attribution_cutoff": attribution_cutoff,
            "min_as_of_ts": min_as_of_ts,
            "max_as_of_ts": max_as_of_ts,
            "row_count": row_count,
        }

    async def _materialize_streaming_shard(self, shard: Any):
        if not isinstance(shard, dict):
            raise PitTrainingDatasetError("PIT manifest shard entry must be an object")
        uri = str(shard.get("uri") or "").strip()
        expected_size = int(shard.get("byte_size", -1))
        expected_hash = str(shard.get("sha256") or "")
        if not uri or expected_size < 0 or len(expected_hash) != 64:
            raise PitTrainingDatasetError("PIT manifest shard entry is incomplete")
        try:
            path, cleanup = await self.object_storage.materialize_for_processing(
                uri, suggested_suffix=".parquet"
            )
        except (OSError, FileNotFoundError) as exc:
            raise PitTrainingDatasetError(
                f"PIT Parquet shard is missing: {uri}"
            ) from exc
        if os.path.getsize(path) != expected_size:
            if cleanup:
                os.remove(path)
            raise PitTrainingDatasetError(f"PIT Parquet shard size mismatch for {uri}")
        if self._sha256(path) != expected_hash:
            if cleanup:
                os.remove(path)
            raise PitTrainingDatasetError(
                f"PIT Parquet shard checksum mismatch for {uri}"
            )
        return path, cleanup

    def _validate_candidate_sidecar_reference(
        self, reference: Any, *, minimum_as_of: float
    ) -> dict[str, Any] | None:
        if reference is None:
            if self.require_candidate_sidecar:
                raise PitTrainingDatasetError(
                    "PIT dataset manifest is missing candidate sidecar"
                )
            return None
        if not isinstance(reference, dict):
            raise PitTrainingDatasetError(
                "PIT candidate sidecar reference must be an object"
            )
        resolved = dict(reference)
        try:
            training_cutoff = float(resolved.get("training_cutoff"))
        except (TypeError, ValueError) as exc:
            raise PitTrainingDatasetError(
                "PIT candidate sidecar training cutoff is invalid"
            ) from exc
        if (
            not str(resolved.get("uri") or "")
            or len(str(resolved.get("sha256") or "")) != 64
            or resolved.get("schema_version") != CANDIDATE_SIDECAR_SCHEMA_VERSION
            or not str(resolved.get("model_version") or "")
            or not np.isfinite(training_cutoff)
            or training_cutoff < 0.0
            or training_cutoff > minimum_as_of
        ):
            raise PitTrainingDatasetError(
                "PIT candidate sidecar reference is incomplete or incompatible"
            )
        resolved["training_cutoff"] = training_cutoff
        resolved["staged_path"] = "sidecars/candidates"
        return resolved

    async def _stage_candidate_sidecar(
        self, reference: Mapping[str, Any], staging_path: Path
    ) -> None:
        path, cleanup = await self.object_storage.materialize_for_processing(
            str(reference["uri"]), suggested_suffix=".npz"
        )
        try:
            CandidateEmbeddingSidecar.materialize_memmap(
                path,
                staging_path / str(reference["staged_path"]),
                expected_sha256=str(reference["sha256"]),
                expected_model_version=str(reference["model_version"]),
                expected_training_cutoff=float(reference["training_cutoff"]),
            )
        except (OSError, ValueError) as exc:
            raise PitTrainingDatasetError(
                f"unable to resolve PIT candidate sidecar: {exc}"
            ) from exc
        finally:
            if cleanup and os.path.exists(path):
                os.remove(path)

    async def _stage_content_artifact(
        self, reference: Mapping[str, Any], staging_path: Path
    ) -> None:
        uri = str(reference.get("uri") or "")
        digest = str(reference.get("sha256") or "")
        schema = str(reference.get("schema_version") or "")
        content_id = str(reference.get("content_id") or "")
        if (
            not uri
            or len(digest) != 64
            or schema not in SUPPORTED_CONTENT_ARTIFACT_SCHEMA_VERSIONS
            or not content_id
        ):
            raise PitTrainingDatasetError(
                "content artifact reference is incomplete or incompatible"
            )
        suffix = content_artifact_suffix(schema)
        path, cleanup = await self.object_storage.materialize_for_processing(
            uri, suggested_suffix=suffix
        )
        try:
            raw = Path(path).read_bytes()
            if hashlib.sha256(raw).hexdigest() != digest:
                raise PitTrainingDatasetError("content artifact checksum mismatch")
            features, _created_at = decode_content_feature_artifact(raw, schema)
            if features.content_id != content_id:
                raise PitTrainingDatasetError("content artifact content_id mismatch")
            target = staging_path / "content" / f"{digest}{suffix}"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(raw)
        except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
            if isinstance(exc, PitTrainingDatasetError):
                raise
            raise PitTrainingDatasetError(
                f"unable to resolve PIT content artifact: {exc}"
            ) from exc
        finally:
            if cleanup and os.path.exists(path):
                os.remove(path)

    async def _read_pinned(self, dataset_uri: str) -> PitTrainingDataset:
        pointer = await self._read_json_uri(dataset_uri, kind="latest pointer")
        manifest_uri = str(pointer.get("manifest_uri") or "").strip()
        pointer_run_id = str(pointer.get("materialization_run_id") or "").strip()
        if not manifest_uri or not pointer_run_id:
            raise PitTrainingDatasetError(
                "PIT latest pointer is missing manifest_uri or materialization_run_id"
            )

        manifest = await self._read_json_uri(manifest_uri, kind="manifest")
        if manifest.get("status") != "complete":
            raise PitTrainingDatasetError("PIT dataset manifest is not complete")
        run_id = str(manifest.get("materialization_run_id") or "").strip()
        if run_id != pointer_run_id:
            raise PitTrainingDatasetError(
                "PIT latest pointer and manifest materialization_run_id do not match"
            )
        definition_version = str(manifest.get("feature_definition_version") or "")
        if definition_version != self.expected_feature_definition_version:
            raise PitTrainingDatasetError(
                "PIT dataset feature definition version does not match the trainer"
            )
        label_definition_version = str(manifest.get("label_definition_version") or "")
        if label_definition_version != self.expected_label_definition_version:
            raise PitTrainingDatasetError(
                "PIT dataset label definition version does not match the trainer"
            )
        dataset_version = str(manifest.get("dataset_version") or "").strip()
        if not dataset_version:
            raise PitTrainingDatasetError(
                "PIT dataset manifest is missing dataset_version"
            )
        iceberg_table_id = str(manifest.get("iceberg_table_id") or "").strip()
        iceberg_snapshot_id = str(manifest.get("iceberg_snapshot_id") or "").strip()
        if not iceberg_table_id or not iceberg_snapshot_id:
            raise PitTrainingDatasetError(
                "PIT dataset manifest is missing Iceberg table or snapshot ID"
            )
        expected_schema_hash = str(manifest.get("schema_hash") or "").strip()
        if len(expected_schema_hash) != 64:
            raise PitTrainingDatasetError(
                "PIT dataset manifest has invalid schema hash"
            )
        try:
            attribution_cutoff = float(manifest["attribution_cutoff"])
            min_as_of_ts = float(manifest["min_as_of_ts"])
            max_as_of_ts = float(manifest["max_as_of_ts"])
        except (KeyError, TypeError, ValueError) as exc:
            raise PitTrainingDatasetError(
                "PIT dataset manifest has invalid holdout timestamps"
            ) from exc
        if (
            not all(
                np.isfinite(value)
                for value in (attribution_cutoff, min_as_of_ts, max_as_of_ts)
            )
            or min_as_of_ts > max_as_of_ts
            or max_as_of_ts > attribution_cutoff
        ):
            raise PitTrainingDatasetError(
                "PIT dataset manifest holdout timestamps are inconsistent"
            )
        self._validate_quality(manifest)
        shards = manifest.get("shards")
        if not isinstance(shards, list) or not shards:
            raise PitTrainingDatasetError("PIT dataset manifest has no Parquet shards")

        tables: List[pa.Table] = []
        pinned_schema: pa.Schema | None = None
        for shard in shards:
            table = await self._read_verified_shard(
                shard,
                expected_schema_hash=expected_schema_hash,
                expected_definition_version=definition_version,
            )
            if pinned_schema is None:
                pinned_schema = table.schema
            elif table.schema != pinned_schema:
                raise PitTrainingDatasetError("PIT Parquet shard schema mismatch")
            tables.append(table)

        table = pa.concat_tables(tables)
        expected_rows = int(manifest.get("row_count", -1))
        if expected_rows < 0 or table.num_rows != expected_rows:
            raise PitTrainingDatasetError(
                f"PIT dataset row count mismatch: expected {expected_rows}, got {table.num_rows}"
            )
        examples = [
            self._normalize_training_row(
                row, definition_version, label_definition_version
            )
            for row in table.to_pylist()
        ]
        content_cache: dict[str, Any] = {}
        resolved_examples = []
        for example in examples:
            reference = example.bundle.context.get("content_feature_ref")
            if reference is None:
                resolved_examples.append(example)
                continue
            if not isinstance(reference, dict):
                raise PitTrainingDatasetError(
                    "content artifact reference must be an object"
                )
            digest = str(reference.get("sha256") or "")
            try:
                content = content_cache.get(digest)
                if content is None:
                    content = await load_content_feature_artifact(
                        self.object_storage, reference
                    )
                    content_cache[digest] = content
            except (OSError, ValueError) as exc:
                raise PitTrainingDatasetError(
                    f"unable to resolve PIT content artifact: {exc}"
                ) from exc
            resolved_examples.append(replace(example, multimodal_content=content))
        examples = resolved_examples
        candidate_sidecar_reference = manifest.get("candidate_embedding_sidecar")
        if candidate_sidecar_reference is None:
            if self.require_candidate_sidecar:
                raise PitTrainingDatasetError(
                    "PIT dataset manifest is missing candidate sidecar"
                )
        else:
            if not isinstance(candidate_sidecar_reference, dict):
                raise PitTrainingDatasetError(
                    "PIT candidate sidecar reference must be an object"
                )
            uri = str(candidate_sidecar_reference.get("uri") or "").strip()
            sha256 = str(candidate_sidecar_reference.get("sha256") or "").strip()
            schema_version = str(
                candidate_sidecar_reference.get("schema_version") or ""
            ).strip()
            model_version = str(
                candidate_sidecar_reference.get("model_version") or ""
            ).strip()
            try:
                training_cutoff = float(
                    candidate_sidecar_reference.get("training_cutoff")
                )
            except (TypeError, ValueError) as exc:
                raise PitTrainingDatasetError(
                    "PIT candidate sidecar training cutoff is invalid"
                ) from exc
            if (
                not uri
                or len(sha256) != 64
                or schema_version != CANDIDATE_SIDECAR_SCHEMA_VERSION
                or not model_version
                or not np.isfinite(training_cutoff)
                or training_cutoff < 0.0
            ):
                raise PitTrainingDatasetError(
                    "PIT candidate sidecar reference is incomplete or incompatible"
                )
            minimum_as_of = min(float(example.bundle.as_of_ts) for example in examples)
            if training_cutoff > minimum_as_of:
                raise PitTrainingDatasetError(
                    "PIT candidate sidecar training cutoff exceeds dataset history"
                )
            try:
                (
                    sidecar_path,
                    should_delete,
                ) = await self.object_storage.materialize_for_processing(
                    uri,
                    suggested_suffix=".npz",
                )
                try:
                    sidecar = CandidateEmbeddingSidecar.load(
                        sidecar_path,
                        expected_sha256=sha256,
                        expected_model_version=model_version,
                        expected_training_cutoff=training_cutoff,
                    )
                finally:
                    if should_delete and os.path.exists(sidecar_path):
                        os.remove(sidecar_path)
            except (OSError, ValueError) as exc:
                raise PitTrainingDatasetError(
                    f"unable to resolve PIT candidate sidecar: {exc}"
                ) from exc

            pinned_examples = []
            for example in examples:
                values = sidecar.get(
                    example.bundle.candidate.product_id,
                    as_of_ts=example.bundle.as_of_ts,
                )
                embeddings: Dict[str, Any] = {}
                if values is not None:
                    presence = values.pop("presence")
                    for index, modality in enumerate(("image", "text", "two_tower")):
                        if bool(presence[index]):
                            embeddings[modality] = values[modality].tolist()
                    embeddings["available_at"] = float(values["available_at"])
                pinned_examples.append(
                    replace(example, candidate_embeddings=embeddings)
                )
            examples = pinned_examples
        return PitTrainingDataset(
            dataset_version=dataset_version,
            materialization_run_id=run_id,
            feature_definition_version=definition_version,
            label_definition_version=label_definition_version,
            manifest_uri=manifest_uri,
            iceberg_snapshot_id=iceberg_snapshot_id,
            schema_hash=expected_schema_hash,
            quarantine_rows=max(0, int(manifest.get("quarantine_row_count", 0))),
            examples=examples,
            candidate_embedding_sidecar=candidate_sidecar_reference,
            attribution_cutoff=attribution_cutoff,
            min_as_of_ts=min_as_of_ts,
            max_as_of_ts=max_as_of_ts,
            manifest_sha256=payload_sha256(manifest),
        )

    async def _read_json_uri(self, uri: str, *, kind: str) -> Dict[str, Any]:
        try:
            path, should_delete = await self.object_storage.materialize_for_processing(
                uri, suggested_suffix=".json"
            )
        except Exception as exc:
            if kind == "latest pointer" and self._is_not_found(exc):
                raise PitTrainingDatasetUnavailable(
                    f"PIT {kind} is unavailable: {uri}"
                ) from exc
            raise PitTrainingDatasetError(f"unable to read PIT {kind}: {exc}") from exc
        try:
            with open(path, "r", encoding="utf-8") as handle:
                payload = json.load(handle)
        except FileNotFoundError as exc:
            if kind == "latest pointer":
                raise PitTrainingDatasetUnavailable(
                    f"PIT {kind} is unavailable: {uri}"
                ) from exc
            raise PitTrainingDatasetError(f"unable to read PIT {kind}: {exc}") from exc
        except (OSError, json.JSONDecodeError) as exc:
            raise PitTrainingDatasetError(f"unable to read PIT {kind}: {exc}") from exc
        finally:
            if should_delete and os.path.exists(path):
                os.remove(path)
        if not isinstance(payload, dict):
            raise PitTrainingDatasetError(f"PIT {kind} must be a JSON object")
        return payload

    @staticmethod
    def _is_not_found(exc: Exception) -> bool:
        if isinstance(exc, FileNotFoundError):
            return True
        response = getattr(exc, "response", None)
        if not isinstance(response, dict):
            return False
        code = str((response.get("Error") or {}).get("Code") or "")
        return code in {"404", "NoSuchKey", "NotFound"}

    async def _read_verified_shard(
        self,
        shard: Any,
        *,
        expected_schema_hash: str,
        expected_definition_version: str,
    ) -> pa.Table:
        if not isinstance(shard, dict):
            raise PitTrainingDatasetError("PIT manifest shard entry must be an object")
        uri = str(shard.get("uri") or "").strip()
        expected_size = int(shard.get("byte_size", -1))
        expected_hash = str(shard.get("sha256") or "").strip()
        if not uri or expected_size < 0 or len(expected_hash) != 64:
            raise PitTrainingDatasetError("PIT manifest shard entry is incomplete")
        try:
            path, should_delete = await self.object_storage.materialize_for_processing(
                uri, suggested_suffix=".parquet"
            )
        except (OSError, FileNotFoundError) as exc:
            raise PitTrainingDatasetError(
                f"PIT Parquet shard is missing: {uri}"
            ) from exc
        try:
            if not os.path.exists(path):
                raise PitTrainingDatasetError(f"PIT Parquet shard is missing: {uri}")
            actual_size = os.path.getsize(path)
            if actual_size != expected_size:
                raise PitTrainingDatasetError(
                    f"PIT Parquet shard size mismatch for {uri}"
                )
            actual_hash = self._sha256(path)
            if actual_hash != expected_hash:
                raise PitTrainingDatasetError(
                    f"PIT Parquet shard checksum mismatch for {uri}"
                )
            try:
                table = pq.read_table(path)
            except Exception as exc:
                raise PitTrainingDatasetError(
                    f"unable to read PIT Parquet shard {uri}: {exc}"
                ) from exc
            if arrow_schema_sha256(table.schema) != expected_schema_hash:
                raise PitTrainingDatasetError(
                    f"PIT Parquet shard schema mismatch for {uri}"
                )
            if "feature_definition_version" not in table.column_names:
                raise PitTrainingDatasetError(
                    "PIT Parquet shard schema is missing feature_definition_version"
                )
            versions = set(table.column("feature_definition_version").to_pylist())
            if versions != {expected_definition_version}:
                raise PitTrainingDatasetError(
                    "PIT Parquet shard feature definition version mismatch"
                )
            return table
        finally:
            if should_delete and os.path.exists(path):
                os.remove(path)

    @staticmethod
    def _normalize_training_row(
        row: Dict[str, Any],
        definition_version: str,
        label_definition_version: str,
    ) -> RankingTrainingExample:
        if row.get("as_of_ts") is None:
            raise PitTrainingDatasetError("PIT training row is missing as_of_ts")
        if len(str(row.get("feature_bundle_hash") or "")) != 64:
            raise PitTrainingDatasetError(
                "PIT training row is missing feature_bundle_hash"
            )
        if len(str(row.get("online_feature_bundle_hash") or "")) != 64:
            raise PitTrainingDatasetError(
                "PIT training row is missing online_feature_bundle_hash"
            )
        if row.get("feature_definition_version") != definition_version:
            raise PitTrainingDatasetError(
                "PIT training row feature definition version does not match manifest"
            )
        if row.get("label_definition_version") != label_definition_version:
            raise PitTrainingDatasetError(
                "PIT training row label definition version does not match manifest"
            )
        normalized = dict(row)
        for source, target in (
            ("user_features_json", "user_features"),
            ("product_metadata_json", "product_metadata"),
            ("context_json", "context"),
            ("candidate_features_json", "candidate_scores"),
            ("behavior_sequences_json", "behavior_sequences"),
        ):
            raw = normalized.pop(source, None)
            if raw is None:
                continue
            if (
                source == "behavior_sequences_json"
                and len(str(raw).encode("utf-8")) > 512_000
            ):
                raise PitTrainingDatasetError(
                    "PIT training row has oversized behavior_sequences_json"
                )
            try:
                normalized[target] = json.loads(raw)
            except (TypeError, json.JSONDecodeError) as exc:
                raise PitTrainingDatasetError(
                    f"PIT training row has invalid {source}: {exc}"
                ) from exc
        bundle_payload = {
            "as_of_ts": float(normalized["as_of_ts"]),
            "candidate_features": normalized.get("candidate_scores") or {},
            "context": normalized.get("context") or {},
            "feature_definition_version": definition_version,
            "product_id": str(normalized.get("product_id") or ""),
            "product_metadata": normalized.get("product_metadata") or {},
            "user_features": normalized.get("user_features") or {},
            "user_id": str(normalized.get("user_id") or ""),
        }
        if normalized.get("behavior_sequences") is not None:
            bundle_payload["behavior_sequences"] = normalized["behavior_sequences"]
        expected_bundle_hash = payload_sha256(bundle_payload)
        if normalized["feature_bundle_hash"] != expected_bundle_hash:
            raise PitTrainingDatasetError(
                "PIT training row feature_bundle_hash does not match final bundle"
            )
        impression_id = str(normalized.get("impression_id") or "").strip()
        observation_id = str(normalized.get("observation_id") or "").strip()
        user_id = str(normalized.get("user_id") or "").strip()
        product_id = str(normalized.get("product_id") or "").strip()
        if not all((impression_id, observation_id, user_id, product_id)):
            raise PitTrainingDatasetError(
                "PIT training row is missing impression, observation, user, or product ID"
            )
        user_payload = normalized.get("user_features")
        product_metadata = normalized.get("product_metadata")
        context = normalized.get("context")
        scores = normalized.get("candidate_scores")
        if not isinstance(user_payload, dict) or not user_payload:
            raise PitTrainingDatasetError("PIT training row is missing user features")
        if not isinstance(product_metadata, dict) or not product_metadata:
            raise PitTrainingDatasetError(
                "PIT training row is missing product metadata"
            )
        if not isinstance(context, dict):
            raise PitTrainingDatasetError("PIT training row is missing context")
        required_scores = {
            "collaborative_score",
            "content_similarity_score",
            "popularity_score",
            "combined_score",
        }
        if not isinstance(scores, dict) or not required_scores.issubset(scores):
            raise PitTrainingDatasetError(
                "PIT training row is missing complete candidate scores"
            )
        user_payload = dict(user_payload)
        user_payload.setdefault("user_id", user_id)
        user_payload.setdefault("last_active", float(normalized["as_of_ts"]))
        purchase_value = normalized.get("attributed_purchase_value")
        gross_value = normalized.get("attributed_gmv")
        if purchase_value is not None or gross_value is not None:
            normalized["attributed_value"] = (
                purchase_value if purchase_value is not None else gross_value
            )
            normalized["attributed_value_source"] = (
                "purchase_value" if purchase_value is not None else "gmv"
            )
            normalized["attributed_value_conflict"] = (
                purchase_value is not None
                and gross_value is not None
                and not np.isclose(
                    float(purchase_value), float(gross_value), rtol=0.0, atol=1e-9
                )
            )
        try:
            user_features = UserFeatures(**user_payload)
            candidate = CandidateProduct(
                product_id=product_id,
                collaborative_score=float(scores["collaborative_score"])
                if scores["collaborative_score"] is not None
                else None,
                content_similarity_score=float(scores["content_similarity_score"])
                if scores["content_similarity_score"] is not None
                else None,
                popularity_score=float(scores["popularity_score"])
                if scores["popularity_score"] is not None
                else None,
                combined_score=float(scores["combined_score"]),
                source="pit_observation",
                retrieval_signals=scores.get("retrieval_signals") or {},
                fusion_policy_version=scores.get("fusion_policy_version"),
                source_registry_version=scores.get("source_registry_version"),
                candidate_pool_position=scores.get("candidate_pool_position"),
            )
            attribution = AttributionFacts(
                attributed_action=str(normalized.get("attributed_action") or ""),
                attributed_click=bool(normalized.get("attributed_click")),
                attributed_purchase=bool(normalized.get("attributed_purchase")),
                attributed_value=normalized.get("attributed_value"),
                attributed_value_source=normalized.get("attributed_value_source"),
                attributed_value_currency=normalized.get("attributed_value_currency"),
                attributed_value_conflict=bool(
                    normalized.get("attributed_value_conflict", False)
                ),
            )
            bundle = FeatureBundle(
                as_of_ts=float(normalized["as_of_ts"]),
                feature_definition_version=definition_version,
                user_features=user_features,
                product_metadata=dict(product_metadata),
                context=dict(context),
                candidate=candidate,
                behavior_sequences=(
                    parse_din_behavior_sequences(
                        normalized["behavior_sequences"],
                        expected_as_of_ts=float(normalized["as_of_ts"]),
                    )
                    if normalized.get("behavior_sequences") is not None
                    else None
                ),
            )
            return RankingTrainingExample(
                observation_id=observation_id,
                impression_id=impression_id,
                bundle=bundle,
                attribution=attribution,
            )
        except (TypeError, ValueError) as exc:
            raise PitTrainingDatasetError(
                f"PIT training row typed contract validation failed: {exc}"
            ) from exc

    @staticmethod
    def _sha256(path: str) -> str:
        digest = hashlib.sha256()
        with open(path, "rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()
