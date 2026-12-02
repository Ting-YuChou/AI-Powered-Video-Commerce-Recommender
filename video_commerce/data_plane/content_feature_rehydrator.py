"""Re-project durable content features into Redis after the projection expires.

Redis holds content features with ``CACHE_CONTENT_FEATURES_TTL``, while Postgres
``content_feature_artifacts`` is authoritative. Nothing else rewrites the Redis
key after the content worker completes, so without this a video loses its
content features on the serving path one TTL after it was processed.

For a serving view, trimodal ranking also needs the ``cfmm:`` multimodal
context, which only the immutable artifact can rebuild; ``load_multimodal_context``
does that with an injected loader.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections import OrderedDict
from typing import Any, Awaitable, Callable, Dict, Optional

from video_commerce.common.models import ContentFeatures

logger = logging.getLogger(__name__)


class ContentFeatureRehydrator:
    """Load one content's durable features on a Redis miss and re-project them.

    Concurrent misses for the same content share one load. Callers await the
    load under their own timeout; ``asyncio.shield`` keeps it running past that
    timeout, so a slow load still repairs Redis for the next request. Content
    IDs without a durable artifact are remembered for ``negative_ttl_seconds``
    so unknown IDs cannot turn every request into a Postgres read. Read errors
    are not remembered and retry on the next miss.
    """

    def __init__(
        self,
        *,
        feature_store: Any,
        system_store: Any,
        max_concurrency: int = 4,
        max_inflight: int = 256,
        negative_ttl_seconds: float = 60.0,
        max_negative_entries: int = 10000,
        observability: Any = None,
        multimodal_context_loader: Optional[
            Callable[[ContentFeatures], Awaitable[Optional[Dict[str, Any]]]]
        ] = None,
    ):
        self._feature_store = feature_store
        self._system_store = system_store
        self._semaphore = asyncio.Semaphore(max(1, int(max_concurrency)))
        self._max_inflight = max(1, int(max_inflight))
        self._negative_ttl_seconds = max(0.0, float(negative_ttl_seconds))
        self._max_negative_entries = max(0, int(max_negative_entries))
        self._observability = observability
        self._inflight: Dict[str, asyncio.Task] = {}
        self._not_found_until: "OrderedDict[str, float]" = OrderedDict()
        # Builds, stores, and returns a serving view's cfmm context. Artifact
        # loads get their own concurrency so they never hold up Postgres reads.
        self._multimodal_context_loader = multimodal_context_loader
        self._multimodal_semaphore = asyncio.Semaphore(max(1, int(max_concurrency)))
        self._multimodal_inflight: Dict[str, asyncio.Task] = {}
        self._multimodal_failed_until: "OrderedDict[str, float]" = OrderedDict()

    async def load(self, content_id: str) -> Optional[ContentFeatures]:
        # Without a system store this only rebuilds multimodal contexts
        # (RECOMMENDATION_CONTENT_FEATURES_REHYDRATE_ENABLED=false).
        if not content_id or self._system_store is None:
            return None
        if self._recently_not_found(self._not_found_until, content_id):
            self._record("negative_cached")
            return None
        task = self._inflight.get(content_id)
        if task is None:
            if len(self._inflight) >= self._max_inflight:
                self._record("shed")
                return None
            task = asyncio.create_task(
                self._rehydrate(content_id),
                name=f"content-feature-rehydrate-{content_id}",
            )
            self._inflight[content_id] = task
            task.add_done_callback(
                lambda done, key=content_id: self._forget_inflight(
                    self._inflight, key, done
                )
            )
        return await asyncio.shield(task)

    async def load_multimodal_context(
        self, features: ContentFeatures
    ) -> Optional[Dict[str, Any]]:
        """Rebuild a serving view's missing ``cfmm:`` context from its artifact.

        Concurrent requests for one artifact share a rebuild, which keeps
        running past the caller's timeout like ``load``. A failed rebuild is
        not retried for ``negative_ttl_seconds``, so an unreachable or broken
        artifact cannot turn every request into an object storage read.
        """
        if (
            self._multimodal_context_loader is None
            or not features.heavy_fields_externalized
            or not features.content_id
            or not features.artifact_sha256
        ):
            return None
        key = f"{features.content_id}:{features.artifact_sha256}"
        if self._recently_not_found(self._multimodal_failed_until, key):
            self._record_multimodal("negative_cached")
            return None
        task = self._multimodal_inflight.get(key)
        if task is None:
            if len(self._multimodal_inflight) >= self._max_inflight:
                self._record_multimodal("shed")
                return None
            task = asyncio.create_task(
                self._rebuild_multimodal_context(key, features),
                name=f"content-multimodal-rebuild-{features.content_id}",
            )
            self._multimodal_inflight[key] = task
            task.add_done_callback(
                lambda done, key=key: self._forget_inflight(
                    self._multimodal_inflight, key, done
                )
            )
        return await asyncio.shield(task)

    async def close(self) -> None:
        tasks = [*self._inflight.values(), *self._multimodal_inflight.values()]
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._inflight.clear()
        self._multimodal_inflight.clear()

    async def _rebuild_multimodal_context(
        self, key: str, features: ContentFeatures
    ) -> Optional[Dict[str, Any]]:
        async with self._multimodal_semaphore:
            try:
                context = await self._multimodal_context_loader(features)
            except Exception as exc:
                self._remember_not_found(self._multimodal_failed_until, key)
                self._record_multimodal("error")
                logger.warning(
                    "content_multimodal_context_rebuild_failed: content_id=%s error=%s",
                    features.content_id,
                    exc,
                )
                return None
            self._record_multimodal("rebuilt" if context is not None else "empty")
            return context

    async def _rehydrate(self, content_id: str) -> Optional[ContentFeatures]:
        async with self._semaphore:
            try:
                payload = await self._system_store.get_content_feature_artifact(
                    content_id, hot_path=True
                )
            except Exception as exc:
                self._record("error")
                logger.warning(
                    "content_feature_rehydrate_read_failed: content_id=%s error=%s",
                    content_id,
                    exc,
                )
                return None
            if payload is None:
                self._remember_not_found(self._not_found_until, content_id)
                self._record("not_found")
                return None
            try:
                features = ContentFeatures.parse_obj(payload)
            except Exception as exc:
                # A row that cannot be parsed will not parse on the next miss
                # either; remember it instead of re-reading it per request.
                self._remember_not_found(self._not_found_until, content_id)
                self._record("invalid")
                logger.error(
                    "content_feature_rehydrate_invalid_artifact: content_id=%s error=%s",
                    content_id,
                    exc,
                )
                return None
            await self._feature_store.store_content_features(content_id, features)
            self._record("rehydrated")
            return features

    @staticmethod
    def _recently_not_found(until: "OrderedDict[str, float]", key: str) -> bool:
        expires_at = until.get(key)
        if expires_at is None:
            return False
        if expires_at > time.monotonic():
            return True
        until.pop(key, None)
        return False

    def _remember_not_found(self, until: "OrderedDict[str, float]", key: str) -> None:
        if self._negative_ttl_seconds <= 0 or self._max_negative_entries <= 0:
            return
        until[key] = time.monotonic() + self._negative_ttl_seconds
        until.move_to_end(key)
        while len(until) > self._max_negative_entries:
            until.popitem(last=False)

    @staticmethod
    def _forget_inflight(
        inflight: Dict[str, asyncio.Task], key: str, task: asyncio.Task
    ) -> None:
        if inflight.get(key) is task:
            inflight.pop(key, None)

    def _record(self, outcome: str) -> None:
        recorder = getattr(self._observability, "record_content_feature_rehydration", None)
        if recorder is not None:
            recorder(outcome)

    def _record_multimodal(self, outcome: str) -> None:
        recorder = getattr(
            self._observability, "record_content_multimodal_context_rebuild", None
        )
        if recorder is not None:
            recorder(outcome)
