"""Store content features written before npz as serving views.

With ``MODEL_CONTENT_ARTIFACT_FORMAT=npz``, new and reprocessed content gets a
v4 archive and Postgres and Redis keep a serving view. Rows written before
that keep the full features next to a JSON artifact. This script slims them,
one row at a time:

1. Load the row's artifact and check that it holds exactly the row's
   features. A row whose artifact differs, or that has no artifact, stays
   whole.
2. Publish the features as a v4 archive, read it back, and check it the same
   way. The JSON artifact stays: logged impressions and PIT datasets pin it.
3. With trimodal ranking on, write the archive's ``cfmm:`` context. If that
   fails, the row stays whole and a rerun retries it.
4. Store the serving view in Postgres only if the row still references the
   artifact checked in step 1, so content reprocessed meanwhile is kept.
5. Put the view in Redis only if Redis still holds the old features, keeping
   their expiry. Otherwise Redis keeps what it has until it expires and is
   read from Postgres again.

The default dry run checks steps 1 and 2 in memory and writes nothing.
``--apply`` needs ``MODEL_CONTENT_ARTIFACT_FORMAT=npz``, which needs S3 object
storage. Rows are examined in content id order. ``--limit N`` stops after N
rows, and the report's ``next_after`` continues with ``--after``. A rerun
skips the rows already slimmed.

Exit codes: 0; 1 when a row failed, a context could not be written, or the
run stopped on an error (``error`` in the report); 2 when the configuration
cannot work, before anything is written.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from typing import Any, Dict, Optional

from video_commerce.common.config import Config
from video_commerce.common.models import (
    CONTENT_ARTIFACT_SCHEMA_VERSION_V4,
    ContentFeatures,
)
from video_commerce.data_plane.feature_store import FeatureStore
from video_commerce.data_plane.object_storage import ObjectStorage
from video_commerce.data_plane.system_store import SystemStore
from video_commerce.ml.content_artifacts import (
    content_artifact_reference,
    decode_content_feature_artifact,
    encode_content_feature_artifact_v4,
    load_content_feature_artifact,
    publish_content_feature_artifact,
)
from video_commerce.ml.content_multimodal_cache import (
    cache_content_multimodal_context,
)

PAGE_SIZE = 100

# They name the artifact, not the video, and differ between two artifacts of
# the same features.
_LINEAGE_FIELDS = frozenset(
    {
        "artifact_uri",
        "artifact_sha256",
        "artifact_schema_version",
        "artifact_created_at",
    }
)


class _Skip(Exception):
    """Not slimmed, and not an error: the row changed or has no artifact."""


class _Refuse(Exception):
    """Not slimmed: the row or its artifact needs a look."""


class _ContextFailed(Exception):
    """Not slimmed: its cfmm context could not be written. A rerun retries."""


class _Misconfigured(Exception):
    """The run cannot work as configured; nothing was written."""


def differing_fields(stored: ContentFeatures, row: ContentFeatures) -> list[str]:
    """The fields, lineage aside, whose values differ between the two."""
    left = stored.dict()
    right = row.dict()
    return sorted(
        name
        for name in set(left) | set(right)
        if name not in _LINEAGE_FIELDS and left.get(name) != right.get(name)
    )


def _check_same(stored: ContentFeatures, row: ContentFeatures, what: str) -> None:
    fields = differing_fields(stored, row)
    if fields:
        raise _Refuse(f"{what} differs from the row in {', '.join(fields)}")


async def _load_whole_row(store: Any, content_id: str) -> ContentFeatures:
    payload = await store.get_content_feature_artifact(content_id)
    if payload is None or payload.get("heavy_fields_externalized"):
        raise _Skip("changed: deleted or slimmed since it was listed")
    return ContentFeatures(**payload)


async def _check_artifact(storage: Any, row: ContentFeatures) -> None:
    reference = content_artifact_reference(row)
    if reference is None:
        raise _Skip("no artifact reference: reprocess it to publish one")
    if storage.is_remote_uri(reference["uri"]) and not storage.is_remote:
        # Every such row would fail as "unreadable" although it is fine.
        raise _Misconfigured(
            "rows reference s3:// artifacts: set OBJECT_STORAGE_BACKEND=s3 "
            "and its credentials to read them"
        )
    try:
        stored = await load_content_feature_artifact(storage, reference)
    except Exception as exc:
        raise _Refuse(f"artifact unreadable: {exc}") from exc
    _check_same(stored, row, "artifact")


def _check_v4_encoding(row: ContentFeatures) -> None:
    try:
        payload = encode_content_feature_artifact_v4(row)
    except ValueError as exc:
        raise _Refuse(f"v4 archive refused: {exc}") from exc
    decoded, _created_at = decode_content_feature_artifact(
        payload, CONTENT_ARTIFACT_SCHEMA_VERSION_V4
    )
    _check_same(decoded, row, "v4 archive")


async def _publish_v4(storage: Any, row: ContentFeatures) -> ContentFeatures:
    try:
        published = await publish_content_feature_artifact(
            storage, row, artifact_format="npz"
        )
    except ValueError as exc:
        raise _Refuse(f"v4 archive refused: {exc}") from exc
    # The same features, available since the same time: PIT keeps treating
    # them as it did.
    published.artifact_created_at = row.artifact_created_at
    reference = content_artifact_reference(published)
    try:
        # An existing object of that name is not rewritten, so check what
        # the view will point at.
        stored = await load_content_feature_artifact(storage, reference)
    except Exception as exc:
        raise _Refuse(f"v4 archive unreadable: {exc}") from exc
    _check_same(stored, row, "v4 archive")
    return published


class _Report:
    def __init__(self, apply: bool):
        self.apply = apply
        self.examined = 0
        self.slimmed = 0
        self.skipped: Dict[str, str] = {}
        self.failed: Dict[str, str] = {}
        self.redis = {"replaced": 0, "current": 0, "missing": 0, "other": 0}
        self.cache_failures: Dict[str, str] = {}
        self.context_failures: Dict[str, str] = {}
        self.error: Optional[str] = None

    def exit_code(self) -> int:
        return 1 if self.failed or self.context_failures or self.error else 0

    def as_dict(self, *, stopped_at_limit: bool, next_after: Optional[str]):
        return {
            "mode": "apply" if self.apply else "dry-run",
            "examined": self.examined,
            "slimmed": self.slimmed,
            "skipped": self.skipped,
            "failed": self.failed,
            "redis": self.redis,
            "cache_failures": self.cache_failures,
            "context_failures": self.context_failures,
            "error": self.error,
            "stopped_at_limit": stopped_at_limit,
            "next_after": next_after,
        }


async def _slim(
    content_id: str,
    *,
    store: Any,
    storage: Any,
    feature_store: Any,
    apply: bool,
    trimodal: bool,
    report: _Report,
) -> None:
    row = await _load_whole_row(store, content_id)
    await _check_artifact(storage, row)
    if not apply:
        _check_v4_encoding(row)
        report.slimmed += 1
        return
    # A row that already has a v4 archive gets the same one back.
    published = await _publish_v4(storage, row)
    if trimodal:
        # Before the view is stored anywhere, so that trimodal ranking always
        # finds its context. If the row then changes, the context belongs to
        # an archive nothing references, and expires.
        try:
            await cache_content_multimodal_context(
                feature_store, published, object_storage=storage
            )
        except Exception as exc:
            raise _ContextFailed(str(exc)) from exc
    if not await store.replace_content_feature_artifact(
        content_id,
        published.dict(),
        schema_version=published.multimodal_schema_version,
        expected_artifact_sha256=str(row.artifact_sha256),
    ):
        raise _Skip("changed: reprocessed or slimmed while being checked")
    report.slimmed += 1
    try:
        outcome = await feature_store.replace_cached_content_features(
            content_id,
            published,
            expected_artifact_sha256=str(row.artifact_sha256),
        )
    except Exception as exc:
        # Redis keeps the full features until they expire.
        report.cache_failures[content_id] = str(exc)
    else:
        report.redis[outcome] += 1


async def run(
    *,
    limit: Optional[int],
    apply: bool,
    after: Optional[str] = None,
    page_size: int = PAGE_SIZE,
) -> int:
    config = Config()
    if apply and (
        config.model_config.content_artifact_format != "npz"
        or config.object_storage_config.backend != "s3"
    ):
        print(
            "--apply needs MODEL_CONTENT_ARTIFACT_FORMAT=npz and "
            "OBJECT_STORAGE_BACKEND=s3: every reader must handle v4 archives "
            "and serving views first",
            file=sys.stderr,
        )
        return 2
    storage = ObjectStorage(config.object_storage_config)
    store = SystemStore(config.database_config)
    if not store.enabled:
        # A disabled store lists nothing, which would read as "all slimmed".
        print(
            "DATABASE_ENABLE=true and DATABASE_URL are required: the rows to "
            "slim are in Postgres",
            file=sys.stderr,
        )
        return 2
    # A dry run reads Postgres and object storage only.
    feature_store = (
        FeatureStore(config.redis_config, config.cache_config) if apply else None
    )
    report = _Report(apply)
    trimodal = bool(config.ranking_config.trimodal_enabled)
    cursor = after
    stopped_at_limit = False
    try:
        await storage.initialize()
        await store.initialize()
        if feature_store is not None:
            await feature_store.initialize()
        while not stopped_at_limit:
            page = await store.list_whole_content_feature_ids(
                after=cursor, limit=page_size
            )
            if not page:
                break
            for content_id in page:
                if limit is not None and report.examined >= limit:
                    stopped_at_limit = True
                    break
                report.examined += 1
                cursor = content_id
                try:
                    await _slim(
                        content_id,
                        store=store,
                        storage=storage,
                        feature_store=feature_store,
                        apply=apply,
                        trimodal=trimodal,
                        report=report,
                    )
                except _Skip as exc:
                    report.skipped[content_id] = str(exc)
                except _Refuse as exc:
                    report.failed[content_id] = str(exc)
                except _ContextFailed as exc:
                    report.context_failures[content_id] = str(exc)
                except _Misconfigured:
                    raise
                except Exception as exc:
                    report.failed[content_id] = f"{type(exc).__name__}: {exc}"
    except _Misconfigured as exc:
        print(str(exc), file=sys.stderr)
        return 2
    except Exception as exc:
        # Setup or a page query failed: still report what was done, and
        # where to continue.
        report.error = f"{type(exc).__name__}: {exc}"
    finally:
        if feature_store is not None:
            await feature_store.close()
        await store.close()
    print(
        json.dumps(
            report.as_dict(
                stopped_at_limit=stopped_at_limit,
                next_after=cursor if stopped_at_limit or report.error else None,
            ),
            indent=2,
            sort_keys=True,
        )
    )
    return report.exit_code()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Publish v4 archives and store serving views; default only checks",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Stop after examining this many rows (default: all)",
    )
    parser.add_argument(
        "--after",
        default=None,
        help="Start after this content id: a previous report's next_after",
    )
    args = parser.parse_args()
    limit = None if args.limit is None else max(1, args.limit)
    raise SystemExit(asyncio.run(run(limit=limit, apply=args.apply, after=args.after)))


if __name__ == "__main__":
    main()
