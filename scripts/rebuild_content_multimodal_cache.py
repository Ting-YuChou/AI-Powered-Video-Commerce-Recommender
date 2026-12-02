"""Write the cfmm multimodal contexts of served serving views.

Content stored as a serving view (``MODEL_CONTENT_ARTIFACT_FORMAT=npz``) keeps
its frame and OCR/ASR text embeddings in the v4 artifact. With
``RANKING_TRIMODAL_ENABLED``, ranking reads their packed form from
``cfmm:<content_id>:<artifact_sha256>``, and the recommendation service
rebuilds a missing one on demand, one artifact load per miss. Run this when
turning trimodal ranking on, so that requests do not wait for those loads.

It scans the content features in Redis (``cf:*``), the content being served,
and builds a context for every serving view without a current one. A rerun
skips the views that have one, so an interrupted run can simply be repeated.
A view that is not in Redis gets its context on demand once it is requested.
The default dry run loads and packs each artifact without writing to Redis.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from typing import Optional

from video_commerce.common.config import Config
from video_commerce.data_plane.feature_store import FeatureStore
from video_commerce.data_plane.object_storage import ObjectStorage
from video_commerce.ml.content_multimodal_cache import (
    build_content_multimodal_context,
    cache_content_multimodal_context,
    is_current_multimodal_context,
)


async def run(*, limit: Optional[int], apply: bool) -> int:
    config = Config()
    storage = ObjectStorage(config.object_storage_config)
    feature_store = FeatureStore(config.redis_config, config.cache_config)
    await storage.initialize()
    await feature_store.initialize()
    built = []
    failed = {}
    current = 0
    stopped_at_limit = False
    seen = set()
    try:
        async for content_id in feature_store.scan_content_feature_ids():
            if content_id in seen:
                continue
            seen.add(content_id)
            features = await feature_store.get_content_features(content_id)
            if (
                features is None
                or not features.heavy_fields_externalized
                or not features.artifact_sha256
            ):
                continue
            cached = await feature_store.get_content_multimodal_context(
                content_id, features.artifact_sha256
            )
            if is_current_multimodal_context(cached):
                current += 1
                continue
            if limit is not None and len(built) + len(failed) >= limit:
                stopped_at_limit = True
                break
            try:
                if apply:
                    await cache_content_multimodal_context(
                        feature_store, features, object_storage=storage
                    )
                else:
                    await build_content_multimodal_context(
                        features, object_storage=storage
                    )
            except Exception as exc:
                failed[content_id] = str(exc)
            else:
                built.append(content_id)
        print(
            json.dumps(
                {
                    "mode": "apply" if apply else "dry-run",
                    "contexts": len(built),
                    "already_current": current,
                    "failed": failed,
                    "stopped_at_limit": stopped_at_limit,
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 1 if failed else 0
    finally:
        await feature_store.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Stop after this many views without a context (default: all)",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Write the contexts to Redis; default only loads and packs them",
    )
    args = parser.parse_args()
    limit = None if args.limit is None else max(1, args.limit)
    raise SystemExit(asyncio.run(run(limit=limit, apply=args.apply)))


if __name__ == "__main__":
    main()
