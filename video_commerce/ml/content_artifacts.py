"""Immutable, checksummed content-feature artifacts for PIT-safe training.

An artifact is one immutable object named by its SHA-256. A PIT reference pins
its URI, checksum, schema version, and creation time, so a training run always
reads the exact bytes it was materialized against. Two encodings exist:

- ``content_feature_artifact_v2`` and ``_v3``: canonical JSON of the features.
- ``content_feature_artifact_v4``: an ``.npz`` archive. Frame embeddings, frame
  timestamps, and OCR/ASR text embeddings are binary arrays; every other field
  is canonical JSON in ``features_json``. Decoding gives back exactly the
  features that were encoded.

Readers accept every encoding, and an artifact once referenced stays readable.
Writers publish JSON unless ``MODEL_CONTENT_ARTIFACT_FORMAT=npz``, which may
be set only after every service that reads artifacts understands v4. Features
with a v4 artifact are stored in Postgres and Redis as a serving view
(``content_serving_view``), so the archive is the only full copy.
"""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import os
from typing import Any, Awaitable, Callable, Mapping, Optional

import numpy as np

from video_commerce.common.models import (
    CONTENT_ARTIFACT_SCHEMA_VERSION_V4,
    ContentFeatures,
    require_full_content_features,
)
from video_commerce.data_plane.object_storage import ObjectStorage


CONTENT_ARTIFACT_SCHEMA_VERSION = "content_feature_artifact_v2"
CONTENT_ARTIFACT_SCHEMA_VERSION_V3 = "content_feature_artifact_v3"
JSON_CONTENT_ARTIFACT_SCHEMA_VERSIONS = frozenset(
    {CONTENT_ARTIFACT_SCHEMA_VERSION, CONTENT_ARTIFACT_SCHEMA_VERSION_V3}
)
# MODEL_CONTENT_ARTIFACT_FORMAT: "json" publishes v2/v3, "npz" publishes v4.
CONTENT_ARTIFACT_FORMATS = ("json", "npz")
SUPPORTED_CONTENT_ARTIFACT_SCHEMA_VERSIONS = {
    CONTENT_ARTIFACT_SCHEMA_VERSION,
    CONTENT_ARTIFACT_SCHEMA_VERSION_V3,
    CONTENT_ARTIFACT_SCHEMA_VERSION_V4,
}

_LINEAGE_FIELDS = (
    "artifact_uri",
    "artifact_sha256",
    "artifact_schema_version",
    "artifact_created_at",
)

# v4 archive members: name -> (dtype, dimensions). Exactly these, nothing else.
_V4_MEMBERS = {
    "frame_embeddings": ("<f4", 2),
    "frame_timestamps": ("<f8", 1),
    "ocr_embeddings": ("<f4", 2),
    "ocr_embedding_track_index": ("<i8", 1),
    "asr_embeddings": ("<f4", 2),
    "asr_embedding_segment_index": ("<i8", 1),
    "features_json": ("|u1", 1),
}
_V4_FLOAT_MEMBERS = (
    "frame_embeddings",
    "frame_timestamps",
    "ocr_embeddings",
    "asr_embeddings",
)

# A decoded embedding value is a Python float in a list: an 8-byte list slot
# and a 24-byte float object. Ids, text, polygons, and scores are small next
# to the embeddings (about 28k values for a typical video) and share one
# allowance.
_DECODED_FLOAT_BYTES = 32
_DECODED_BASE_BYTES = 16 * 1024


def _artifact_schema_version(features: ContentFeatures) -> str:
    if features.multimodal_schema_version == "temporal_multimodal_v3":
        return CONTENT_ARTIFACT_SCHEMA_VERSION_V3
    return CONTENT_ARTIFACT_SCHEMA_VERSION


def content_artifact_suffix(schema_version: str) -> str:
    """The file suffix for an artifact of this schema."""
    if schema_version == CONTENT_ARTIFACT_SCHEMA_VERSION_V4:
        return ".npz"
    return ".json"


def content_artifact_reference(features: ContentFeatures) -> dict[str, Any] | None:
    """Return the immutable lineage fields safe to persist in PIT examples."""
    if not all(
        (
            features.artifact_uri,
            features.artifact_sha256,
            features.artifact_schema_version,
            features.artifact_created_at is not None,
        )
    ):
        return None
    return {
        "content_id": features.content_id,
        "uri": features.artifact_uri,
        "sha256": features.artifact_sha256,
        "schema_version": features.artifact_schema_version,
        "created_at": float(features.artifact_created_at),
    }


def decode_content_feature_artifact(
    payload_bytes: bytes, schema_version: str
) -> tuple[ContentFeatures, Optional[float]]:
    """Parse checksum-verified artifact bytes of the given schema.

    Returns the features and the artifact's recorded creation time. The
    lineage fields (``artifact_*``) are left for the caller to set from the
    reference. Raises ValueError when the bytes do not match the schema.
    """
    if schema_version == CONTENT_ARTIFACT_SCHEMA_VERSION_V4:
        payload = _decode_v4_payload(payload_bytes)
    elif schema_version in JSON_CONTENT_ARTIFACT_SCHEMA_VERSIONS:
        try:
            payload = json.loads(payload_bytes)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError("content artifact is not valid JSON") from exc
    else:
        raise ValueError(f"unsupported content artifact schema {schema_version!r}")
    if (
        not isinstance(payload, dict)
        or payload.get("schema_version") != schema_version
        or not isinstance(payload.get("features"), dict)
    ):
        raise ValueError("content artifact schema mismatch")
    if payload["features"].get("heavy_fields_externalized"):
        raise ValueError("content artifact holds a serving view, not full features")
    created_at = payload.get("created_at")
    return ContentFeatures(**payload["features"]), (
        float(created_at) if created_at is not None else None
    )


def attach_content_artifact_lineage(
    features: ContentFeatures,
    *,
    uri: str,
    sha256: str,
    schema_version: str,
    created_at: Optional[float],
) -> ContentFeatures:
    if created_at is None:
        raise ValueError("content artifact has no creation time")
    features.artifact_uri = uri
    features.artifact_sha256 = sha256
    features.artifact_schema_version = schema_version
    features.artifact_created_at = float(created_at)
    return features


def estimated_decoded_size(features: ContentFeatures) -> int:
    """Approximate memory of decoded features, for cache budgets.

    Counted from the features, so an artifact costs the same whatever its
    encoding: a compact v4 archive decodes to as many Python floats as JSON.
    """
    values = (
        len(features.visual_embedding)
        + len(features.retrieval_visual_embedding)
        + len(features.frame_timestamps_seconds)
        + sum(len(row) for row in features.frame_embeddings)
    )
    segments = (
        features.audio_features.asr_segments
        if features.audio_features is not None
        else []
    )
    for item in [*features.ocr_tracks, *segments]:
        embedding = item.get("text_embedding") if isinstance(item, dict) else None
        if isinstance(embedding, (list, tuple)):
            values += len(embedding)
    return _DECODED_BASE_BYTES + _DECODED_FLOAT_BYTES * values


async def load_content_feature_artifact(
    storage: ObjectStorage,
    reference: dict[str, Any],
) -> ContentFeatures:
    """Load exactly the artifact named by a PIT reference and verify its lineage."""
    uri = str(reference.get("uri") or "").strip()
    expected_sha256 = str(reference.get("sha256") or "").strip()
    expected_schema = str(reference.get("schema_version") or "").strip()
    expected_content_id = str(reference.get("content_id") or "").strip()
    if (
        not uri
        or len(expected_sha256) != 64
        or expected_schema not in SUPPORTED_CONTENT_ARTIFACT_SCHEMA_VERSIONS
        or not expected_content_id
    ):
        raise ValueError("content artifact reference is incomplete or incompatible")
    path, should_delete = await storage.materialize_for_processing(
        uri, suggested_suffix=content_artifact_suffix(expected_schema)
    )
    try:
        # Reading, checksumming, and decoding are CPU work: off the event loop,
        # which a serving process shares with its requests.
        return await asyncio.to_thread(
            _read_verified_content_artifact,
            path,
            uri=uri,
            sha256=expected_sha256,
            schema_version=expected_schema,
            content_id=expected_content_id,
            created_at=reference.get("created_at"),
        )
    finally:
        if should_delete and os.path.exists(path):
            os.remove(path)


def _read_verified_content_artifact(
    path: str,
    *,
    uri: str,
    sha256: str,
    schema_version: str,
    content_id: str,
    created_at: Any,
) -> ContentFeatures:
    with open(path, "rb") as handle:
        payload_bytes = handle.read()
    if hashlib.sha256(payload_bytes).hexdigest() != sha256:
        raise ValueError("content artifact checksum mismatch")
    features, recorded_created_at = decode_content_feature_artifact(
        payload_bytes, schema_version
    )
    if features.content_id != content_id:
        raise ValueError("content artifact content_id mismatch")
    return attach_content_artifact_lineage(
        features,
        uri=uri,
        sha256=sha256,
        schema_version=schema_version,
        created_at=created_at if created_at is not None else recorded_created_at,
    )


def _canonical_json_bytes(payload: Mapping[str, Any]) -> bytes:
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _artifact_feature_fields(features: ContentFeatures) -> dict[str, Any]:
    """The fields an artifact stores: lineage cleared, serving-view flag left out."""
    require_full_content_features(features, "a content feature artifact")
    fields = features.dict()
    for field in _LINEAGE_FIELDS:
        fields[field] = None
    # Always false in an artifact. Leaving it out keeps v2/v3 bytes, and so
    # their checksums, what they were before the flag existed.
    fields.pop("heavy_fields_externalized", None)
    return fields


def canonical_content_feature_bytes(features: ContentFeatures) -> bytes:
    return _canonical_json_bytes(
        {
            "schema_version": _artifact_schema_version(features),
            "created_at": float(features.created_at),
            "features": _artifact_feature_fields(features),
        }
    )


def _float32_matrix(rows: list[Any], name: str) -> np.ndarray:
    """Rows of equal length as float32; refuses values float32 would change."""
    if not rows:
        return np.zeros((0, 0), dtype="<f4")
    # Decoding gives floats back, so only floats round-trip exactly. OCR and
    # ASR embeddings are untyped dict values, where numpy would quietly turn
    # "0.5", 1, or True into a float.
    if not all(
        isinstance(row, (list, tuple))
        and all(isinstance(value, float) for value in row)
        for row in rows
    ):
        raise ValueError(f"{name} must be rows of floats")
    try:
        values = np.asarray(rows, dtype=np.float64)
    except ValueError as exc:
        raise ValueError(f"{name} must be rows of one length") from exc
    if values.ndim != 2:
        raise ValueError(f"{name} must be rows of one length")
    if not np.isfinite(values).all():
        raise ValueError(f"{name} must be finite")
    # A value beyond float32's range becomes inf; the comparison below
    # rejects it, so the cast's overflow warning is noise.
    with np.errstate(over="ignore"):
        matrix = values.astype("<f4")
    if not np.array_equal(matrix.astype(np.float64), values):
        raise ValueError(f"{name} has values that float32 cannot hold exactly")
    return matrix


def _externalize_text_embeddings(
    items: Any, name: str
) -> tuple[np.ndarray, np.ndarray]:
    """Move non-empty ``text_embedding`` lists out of OCR tracks or ASR segments.

    Returns the embeddings as rows and, for each row, the position of the item
    it came from. Items without an embedding (or with an empty one) keep their
    field as it is.
    """
    rows: list[Any] = []
    positions: list[int] = []
    for position, item in enumerate(items or []):
        if not isinstance(item, dict):
            continue
        embedding = item.get("text_embedding")
        if isinstance(embedding, (list, tuple)) and len(embedding) > 0:
            rows.append(list(embedding))
            positions.append(position)
            del item["text_embedding"]
    return (
        _float32_matrix(rows, f"{name} text embeddings"),
        np.asarray(positions, dtype="<i8"),
    )


def encode_content_feature_artifact_v4(features: ContentFeatures) -> bytes:
    """Encode features as a ``content_feature_artifact_v4`` archive.

    Decoding the result gives back exactly these features (lineage fields
    cleared). The same features always encode to the same bytes with one
    numpy and Python version. Raises ValueError for a serving view,
    non-finite values, rows of different lengths, or an embedding value that
    float32 cannot hold exactly.
    """
    fields = _artifact_feature_fields(features)
    frames = _float32_matrix(fields.pop("frame_embeddings"), "frame_embeddings")
    timestamps = np.asarray(fields.pop("frame_timestamps_seconds"), dtype="<f8")
    if timestamps.ndim != 1 or not np.isfinite(timestamps).all():
        raise ValueError("frame_timestamps_seconds must be finite numbers")
    ocr, ocr_index = _externalize_text_embeddings(fields.get("ocr_tracks"), "OCR")
    audio = fields.get("audio_features")
    asr, asr_index = _externalize_text_embeddings(
        audio.get("asr_segments") if isinstance(audio, dict) else None, "ASR"
    )
    features_json = _canonical_json_bytes(
        {
            "schema_version": CONTENT_ARTIFACT_SCHEMA_VERSION_V4,
            "created_at": float(features.created_at),
            "features": fields,
        }
    )
    members = {
        "frame_embeddings": frames,
        "frame_timestamps": timestamps,
        "ocr_embeddings": ocr,
        "ocr_embedding_track_index": ocr_index,
        "asr_embeddings": asr,
        "asr_embedding_segment_index": asr_index,
        "features_json": np.frombuffer(features_json, dtype="|u1"),
    }
    buffer = io.BytesIO()
    # Uncompressed: float embeddings barely compress, and stored members keep
    # the bytes simple. Zip entries carry a fixed 1980 timestamp.
    np.savez(buffer, **{name: members[name] for name in _V4_MEMBERS})
    return buffer.getvalue()


def _read_v4_members(payload_bytes: bytes) -> dict[str, np.ndarray]:
    try:
        archive = np.load(io.BytesIO(payload_bytes), allow_pickle=False)
    except Exception as exc:  # np.load raises several types for bad input
        raise ValueError("content artifact is not a readable npz archive") from exc
    if not isinstance(archive, np.lib.npyio.NpzFile):
        raise ValueError("content artifact is not an npz archive")
    with archive:
        if len(archive.files) != len(_V4_MEMBERS) or set(archive.files) != set(
            _V4_MEMBERS
        ):
            raise ValueError(
                f"content artifact members {sorted(archive.files)} do not match v4"
            )
        members = {}
        for name, (dtype, dimensions) in _V4_MEMBERS.items():
            try:
                array = archive[name]
            except Exception as exc:  # pickled or malformed member
                raise ValueError(
                    f"content artifact member {name} is unreadable"
                ) from exc
            if array.dtype != np.dtype(dtype) or array.ndim != dimensions:
                raise ValueError(
                    f"content artifact member {name} must be {dimensions}-D {dtype}"
                )
            members[name] = array
    for name in _V4_FLOAT_MEMBERS:
        if not np.isfinite(members[name]).all():
            raise ValueError(f"content artifact member {name} must be finite")
    return members


def _restore_text_embeddings(
    items: Any, embeddings: np.ndarray, positions: np.ndarray, name: str
) -> None:
    if len(positions) != len(embeddings):
        raise ValueError(f"content artifact {name} embeddings and index differ")
    if not len(positions):
        return
    if not isinstance(items, list):
        raise ValueError(f"content artifact has {name} embeddings but no {name}")
    if (
        positions[0] < 0
        or positions[-1] >= len(items)
        or np.any(np.diff(positions) <= 0)
    ):
        raise ValueError(f"content artifact {name} index is out of range or unordered")
    for row, position in zip(embeddings, positions.tolist()):
        item = items[position]
        if not isinstance(item, dict) or "text_embedding" in item:
            raise ValueError(
                f"content artifact {name}[{position}] cannot take an embedding"
            )
        item["text_embedding"] = row.tolist()


def _decode_v4_payload(payload_bytes: bytes) -> dict[str, Any]:
    members = _read_v4_members(payload_bytes)
    try:
        payload = json.loads(members["features_json"].tobytes().decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("content artifact features_json is not valid JSON") from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("features"), dict):
        raise ValueError("content artifact schema mismatch")
    fields = payload["features"]
    for name in ("frame_embeddings", "frame_timestamps_seconds"):
        if name in fields:
            raise ValueError(f"content artifact features_json must not hold {name}")
    fields["frame_embeddings"] = members["frame_embeddings"].tolist()
    fields["frame_timestamps_seconds"] = members["frame_timestamps"].tolist()
    _restore_text_embeddings(
        fields.get("ocr_tracks"),
        members["ocr_embeddings"],
        members["ocr_embedding_track_index"],
        "ocr_tracks",
    )
    audio = fields.get("audio_features")
    _restore_text_embeddings(
        audio.get("asr_segments") if isinstance(audio, dict) else None,
        members["asr_embeddings"],
        members["asr_embedding_segment_index"],
        "asr_segments",
    )
    return payload


async def publish_content_feature_artifact(
    storage: ObjectStorage,
    features: ContentFeatures,
    *,
    artifact_format: str = "json",
) -> ContentFeatures:
    """Publish the features once as an immutable artifact; return them with
    its lineage attached.

    ``npz`` publishes a v4 archive, after which Postgres and Redis store the
    features as a serving view (``content_serving_view``).
    """
    if artifact_format == "npz":
        payload = encode_content_feature_artifact_v4(features)
        schema_version = CONTENT_ARTIFACT_SCHEMA_VERSION_V4
        content_type = "application/octet-stream"
    elif artifact_format == "json":
        payload = canonical_content_feature_bytes(features)
        schema_version = _artifact_schema_version(features)
        content_type = "application/json"
    else:
        raise ValueError(f"unknown content artifact format {artifact_format!r}")
    digest = hashlib.sha256(payload).hexdigest()
    object_name = storage.build_content_feature_object_name(
        content_id=features.content_id,
        sha256=digest,
        suffix=content_artifact_suffix(schema_version),
    )
    uri = await storage.persist_immutable_bytes(
        payload,
        object_name=object_name,
        content_type=content_type,
    )
    published = features.copy(deep=True)
    published.artifact_uri = uri
    published.artifact_sha256 = digest
    published.artifact_schema_version = schema_version
    published.artifact_created_at = float(features.created_at)
    return published


async def persist_content_features(
    features: ContentFeatures,
    *,
    object_storage: ObjectStorage | None,
    system_store: Any,
    feature_store: Any,
    artifact_format: str = "json",
    before_online_projection: Optional[
        Callable[[ContentFeatures], Awaitable[None]]
    ] = None,
) -> ContentFeatures:
    """Publish immutable bytes before advancing durable and online pointers.

    Returns the full features with the artifact lineage. The stores keep a
    serving view of them when the artifact is a v4 archive.
    ``before_online_projection`` gets the published features just before
    Redis does, e.g. to write the multimodal context a serving view needs.
    """
    # Checked here too: without object storage nothing below would refuse a
    # serving view, and the durable row would keep a view whose vectors are
    # nowhere.
    require_full_content_features(features, "persisting content features")
    published = (
        await publish_content_feature_artifact(
            object_storage, features, artifact_format=artifact_format
        )
        if object_storage is not None
        else features
    )
    if system_store is not None:
        await system_store.upsert_content_feature_artifact(
            published.content_id,
            published.dict(),
            schema_version=published.multimodal_schema_version,
        )
    if before_online_projection is not None:
        await before_online_projection(published)
    await feature_store.store_content_features(published.content_id, published)
    return published
