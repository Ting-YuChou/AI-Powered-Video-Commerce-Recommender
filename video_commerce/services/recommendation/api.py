"""
Dedicated recommendation-serving API.
"""

from __future__ import annotations

import asyncio
import logging
import math
import os
import random
import time
import traceback
import uuid
from collections import ChainMap
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Set, Tuple

import httpx
from fastapi import Body, HTTPException, Request, Response
import orjson
import torch

from video_commerce.common.cache_codec import json_dumps, json_loads
from video_commerce.common.config import Config
from video_commerce.common.feature_history_contracts import (
    RANKING_LTR_FEATURE_DEFINITION_VERSION,
    payload_sha256,
)
from video_commerce.data_plane.content_feature_rehydrator import (
    ContentFeatureRehydrator,
)
from video_commerce.data_plane.feature_store import FeatureStore
from video_commerce.data_plane.kafka_client import (
    KafkaProducerSupervisor,
    KafkaPublishError,
    close_kafka,
)
from video_commerce.ml.content_artifacts import content_artifact_reference
from video_commerce.ml.content_multimodal_cache import (
    cache_content_multimodal_context,
    is_current_multimodal_context,
)
from video_commerce.ml.model_artifacts import ModelArtifactManager
from video_commerce.ml.temporal_multimodal import pack_content_features
from video_commerce.common.models import (
    CandidateProduct,
    ContentFeatures,
    ProductRecommendation,
    RecommendationRequest,
    UserFeatures,
)
from video_commerce.data_plane.object_storage import ObjectStorage
from video_commerce.ranking_runtime.ranking_batcher import (
    RankingBatcher,
    RankingOverloadedError,
    RankingQueueFullError,
    RankingQueueTimeoutError,
)
from video_commerce.ranking_runtime.ranking_auth import RankingRuntimeAuthSettings
from video_commerce.ranking_runtime.ranking_coordinator_client import (
    RankingCoordinatorClientPool,
    RankingCoordinatorError,
)
from video_commerce.ml.ranking import RankingModel, RankingModelNotReadyError
from video_commerce.ml.ranking_score import SCORE_POLICY_VERSION
from video_commerce.ml.candidate_fusion import retrieval_lineage_snapshot
from video_commerce.ml.ranking_history import (
    RANKING_HISTORY_CONTEXT_KEY,
    build_ranking_history_context,
    history_context_profile,
    ranking_history_config_from_settings,
)
from video_commerce.ml.din import DIN_SEQUENCE_CONTEXT_KEY, build_din_freshness_token
from video_commerce.ml.recommender import RecommendationEngine
from video_commerce.common.service_common import (
    build_health_response,
    build_liveness_payload,
    build_metrics_response,
    build_readiness_response,
    component_health,
    configure_service_logging,
    create_service_app,
    internal_service_auth_response,
    RoundRobinAsyncClientPool,
)
from video_commerce.ml.slate_diversity import select_mmr_recommendations
from video_commerce.data_plane.system_store import (
    OutboxWriteRolledBack,
    SystemStore,
)
from video_commerce.services.recommendation.impression_outbox import (
    EXPIRED as IMPRESSION_OUTBOX_EXPIRED,
    ImpressionOutboxBatcher,
    LateImpressionRetirer,
)
from video_commerce.ml.vector_search import VectorSearchEngine
from video_commerce.common.telemetry import inject_http_headers

logger = logging.getLogger(__name__)

app = create_service_app(
    title="Recommendation Service",
    description="Dedicated online recommendation serving service",
    service_name="recommendation-service",
)

feature_store: Optional[FeatureStore] = None
vector_search: Optional[VectorSearchEngine] = None
recommendation_engine: Optional[RecommendationEngine] = None
ranking_model: Optional[RankingModel] = None
ranking_batcher: Optional[RankingBatcher] = None
ranking_client_pool: Optional[RoundRobinAsyncClientPool] = None
ranking_coordinator_client_pool: Optional[RankingCoordinatorClientPool] = None
kafka_manager = None
kafka_supervisor: Optional[KafkaProducerSupervisor] = None
system_store: Optional[SystemStore] = None
serving_artifact_sync_task: Optional[asyncio.Task] = None
known_user_snapshot_refresh_task: Optional[asyncio.Task] = None
content_feature_snapshot_refresh_task: Optional[asyncio.Task] = None
content_feature_rehydrator: Optional[ContentFeatureRehydrator] = None
object_storage: Optional[ObjectStorage] = None
artifact_manager: Optional[ModelArtifactManager] = None
best_effort_task_queue = None
recommendation_outbox_task: Optional[asyncio.Task] = None
# Active ranking release read from the DB pointer when ranking runs remotely
# (coordinator/ranking-service). During a rolling activation the pointer can
# lead what every runner has actually loaded; lineage follows the pointer.
_remote_ranking_release: Optional[Dict[str, Any]] = None
_impression_outbox_batcher: Optional[ImpressionOutboxBatcher] = None
_late_impression_retirer: Optional[LateImpressionRetirer] = None
_recommendation_outbox_wakeup: Optional[asyncio.Event] = None
_background_tasks: Set[asyncio.Task] = set()
_RECOMMENDATION_OUTBOX_IDLE_SLEEP_MIN_SECONDS = 0.25
_RECOMMENDATION_OUTBOX_IDLE_SLEEP_MAX_SECONDS = 2.0
_RECOMMENDATION_OUTBOX_STATS_INTERVAL_SECONDS = 10.0
_RECOMMENDATION_OUTBOX_PRUNE_INTERVAL_SECONDS = 3600.0
_READINESS_CHECK_TIMEOUT_SECONDS = 1.0
# Dropped first when feature_context exceeds its byte budget: the bulky,
# reconstructable ranker inputs. Remaining keys are then bounded per value.
_FEATURE_CONTEXT_TRUNCATION_ORDER = (
    RANKING_HISTORY_CONTEXT_KEY,
    DIN_SEQUENCE_CONTEXT_KEY,
    "_realtime_window_features",
)
_recommendation_singleflight: Dict[str, asyncio.Future] = {}
_recommendation_singleflight_lock = asyncio.Lock()
_serving_version_context_cache: Optional[Dict[str, Any]] = None
_serving_version_context_paths: Optional[
    Tuple[Optional[str], Optional[str], Optional[str], Optional[str]]
] = None
_IMPRESSION_CONTEXT_KEYS = {
    "session_id",
    "surface",
    "device",
    "time_of_day",
    "location",
    "priority",
    "demo_mode",
    "content_id",
    "category",
    "request_category",
    "recommendation_count",
}


class _BestEffortTaskQueue:
    def __init__(self, runtime) -> None:
        cache_config = runtime.config.cache_config
        self.runtime = runtime
        self.queue: asyncio.Queue[Optional[Tuple[str, Any, float]]] = asyncio.Queue(
            maxsize=max(
                1, int(getattr(cache_config, "background_task_queue_size", 8192))
            )
        )
        self.worker_count = max(
            1, int(getattr(cache_config, "background_task_worker_count", 4))
        )
        self._workers: List[asyncio.Task] = []
        self._closing = False
        self._last_warning_at: Dict[Tuple[str, str], float] = {}

    async def start(self) -> None:
        if self._workers:
            return
        self._workers = [
            asyncio.create_task(
                self._run_worker(worker_id),
                name=f"recommendation-best-effort-{worker_id}",
            )
            for worker_id in range(self.worker_count)
        ]
        self._record_depth()

    async def close(self) -> None:
        self._closing = True
        for worker in self._workers:
            worker.cancel()
        if self._workers:
            await asyncio.gather(*self._workers, return_exceptions=True)
        self._workers = []
        while not self.queue.empty():
            try:
                item = self.queue.get_nowait()
            except asyncio.QueueEmpty:
                break
            if item is not None:
                _close_awaitable(item[1])
            self.queue.task_done()
        self._record_depth()

    def enqueue(self, task_name: str, awaitable, timeout_seconds: float) -> bool:
        if self._closing:
            _close_awaitable(awaitable)
            self._record(task_name, "dropped_closing")
            return False
        try:
            self.queue.put_nowait((task_name, awaitable, timeout_seconds))
        except asyncio.QueueFull:
            _close_awaitable(awaitable)
            self._record(task_name, "dropped_queue_full")
            self._log_warning(task_name, "queue_full", "best_effort_queue_full")
            return False
        self._record(task_name, "enqueued")
        self._record_depth()
        return True

    async def _run_worker(self, worker_id: int) -> None:
        while True:
            item = await self.queue.get()
            self._record_depth()
            if item is None:
                self.queue.task_done()
                break
            task_name, awaitable, timeout_seconds = item
            try:
                await asyncio.wait_for(awaitable, timeout=timeout_seconds)
                self._record(task_name, "success")
            except asyncio.TimeoutError:
                self._record(task_name, "timeout")
                self._log_warning(task_name, "timeout", f"{task_name}_timed_out")
            except asyncio.CancelledError:
                _close_awaitable(awaitable)
                raise
            except Exception as exc:
                self._record(task_name, "error")
                self._log_warning(task_name, "error", f"{task_name}_failed: {exc}")
            finally:
                self.queue.task_done()
                self._record_depth()

    def _record(self, task_name: str, status: str) -> None:
        observability = getattr(self.runtime, "observability", None)
        if observability and hasattr(observability, "record_best_effort_task"):
            observability.record_best_effort_task(task_name, status)

    def _record_depth(self) -> None:
        observability = getattr(self.runtime, "observability", None)
        if observability and hasattr(observability, "set_best_effort_queue_depth"):
            observability.set_best_effort_queue_depth(self.queue.qsize())

    def _log_warning(self, task_name: str, reason: str, message: str) -> None:
        key = (task_name, reason)
        now = time.monotonic()
        last = self._last_warning_at.get(key, 0.0)
        if now - last < 30.0:
            return
        self._last_warning_at[key] = now
        logger.warning(message)


def _close_awaitable(awaitable) -> None:
    close = getattr(awaitable, "close", None)
    if callable(close):
        close()


@app.middleware("http")
async def internal_auth(request: Request, call_next):
    denied = internal_service_auth_response(request, app.state.runtime)
    if denied is not None:
        return denied
    return await call_next(request)


def _build_candidate_cache_context(
    payload: RecommendationRequest, k_per_source: int
) -> dict:
    """Build a coarse retrieval context so candidate cache can be reused."""
    context = payload.context or {}
    return {
        "content_id": payload.content_id,
        "device": context.get("device"),
        "page": context.get("page"),
        "category": context.get("product_category") or context.get("category"),
        "k_per_source": k_per_source,
    }


def _build_recommendation_cache_context(
    payload: RecommendationRequest,
    *,
    current_time: Optional[float] = None,
    recommendation_config: Optional[Any] = None,
) -> dict:
    """Build an exact-enough cache context from fields used by serving logic."""
    context = payload.context or {}
    current_time = current_time or time.time()
    return {
        **_build_candidate_cache_context(payload, min(payload.k * 10, 500)),
        "k": payload.k,
        "device": context.get("device"),
        "session_position": context.get("session_position", 1),
        "time_on_page": context.get("time_on_page", 0),
        "ranking_time_hour": int(current_time // 3600),
        "slate_diversity": _build_slate_diversity_cache_context(recommendation_config),
    }


def _build_slate_diversity_cache_context(
    recommendation_config: Optional[Any],
) -> Dict[str, Any]:
    if not _is_mmr_slate_diversity_enabled(recommendation_config):
        return {"enabled": False}
    return {
        "enabled": True,
        "method": "mmr",
        "lambda": round(float(getattr(recommendation_config, "mmr_lambda", 0.8)), 6),
        "pool_multiplier": int(
            getattr(recommendation_config, "mmr_rerank_pool_multiplier", 5)
        ),
        "min_pool_size": int(
            getattr(recommendation_config, "mmr_min_rerank_pool_size", 50)
        ),
        "max_pool_size": int(
            getattr(recommendation_config, "mmr_max_rerank_pool_size", 100)
        ),
    }


def _is_mmr_slate_diversity_enabled(recommendation_config: Optional[Any]) -> bool:
    if recommendation_config is None:
        return False
    method = str(
        getattr(recommendation_config, "slate_diversity_method", "mmr") or ""
    ).lower()
    return (
        bool(getattr(recommendation_config, "enable_slate_diversity", False))
        and method == "mmr"
    )


def _is_realtime_window_features_enabled(runtime: Any) -> bool:
    config = getattr(runtime, "config", None)
    ranking_config = getattr(config, "ranking_config", None)
    return bool(getattr(ranking_config, "realtime_window_features_enabled", False))


def _is_ranking_history_embeddings_enabled(runtime: Any) -> bool:
    config = getattr(runtime, "config", None)
    ranking_config = getattr(config, "ranking_config", None)
    return bool(getattr(ranking_config, "history_embeddings_enabled", False))


def _ranking_history_item_embedding_map() -> Mapping[str, Any]:
    if recommendation_engine is None:
        return {}
    cf_engine = getattr(recommendation_engine, "cf_engine", None)
    if cf_engine is None:
        return {}
    trained_embeddings = getattr(cf_engine, "trained_item_embeddings", None)
    synthetic_embeddings = getattr(cf_engine, "synthetic_item_embeddings", None)
    maps = [
        item_map
        for item_map in (synthetic_embeddings, trained_embeddings)
        if isinstance(item_map, Mapping)
    ]
    if not maps:
        return {}
    return ChainMap(*maps)


def _ranking_history_serving_context(runtime: Any) -> Dict[str, Any]:
    ranking_config = getattr(getattr(runtime, "config", None), "ranking_config", None)
    if ranking_config is None or not getattr(
        ranking_config,
        "history_embeddings_enabled",
        False,
    ):
        return {"enabled": False}
    return {
        "enabled": True,
        "click_last_n": int(getattr(ranking_config, "history_click_last_n", 20)),
        "cart_last_n": int(getattr(ranking_config, "history_cart_last_n", 20)),
        "purchase_last_n": int(getattr(ranking_config, "history_purchase_last_n", 20)),
        "embedding_dim": int(getattr(ranking_config, "history_embedding_dim", 128)),
        "click_scale": round(
            float(getattr(ranking_config, "history_click_scale", 1.0)), 6
        ),
        "cart_scale": round(
            float(getattr(ranking_config, "history_cart_scale", 1.25)), 6
        ),
        "purchase_scale": round(
            float(getattr(ranking_config, "history_purchase_scale", 1.75)),
            6,
        ),
    }


def _should_initialize_local_ranker(runtime) -> bool:
    topology = runtime.config.service_topology_config
    has_remote_ranker = bool(ranking_coordinator_client_pool or ranking_client_pool)
    return not has_remote_ranker or bool(topology.ranking_service_fallback_enabled)


def _calculate_mmr_rerank_pool_size(
    *,
    requested_k: int,
    candidate_count: int,
    recommendation_config: Any,
) -> int:
    multiplier = max(
        1, int(getattr(recommendation_config, "mmr_rerank_pool_multiplier", 5))
    )
    min_pool_size = max(
        1, int(getattr(recommendation_config, "mmr_min_rerank_pool_size", 50))
    )
    max_pool_size = max(
        min_pool_size,
        int(getattr(recommendation_config, "mmr_max_rerank_pool_size", 100)),
    )
    desired_pool_size = max(requested_k * multiplier, min_pool_size)
    return min(desired_pool_size, max_pool_size, candidate_count)


def _is_din_enabled(runtime: Any) -> bool:
    config = getattr(runtime, "config", None)
    ranking_config = getattr(config, "ranking_config", None)
    return bool(getattr(ranking_config, "din_enabled", False))


def _user_feature_cache_token(user_features: UserFeatures) -> Dict[str, Any]:
    """Return the personalization inputs that make a cached result fresh enough."""
    has_personalization_signal = (
        user_features.total_interactions > 0
        or bool(user_features.preferred_categories)
        or user_features.click_through_rate > 0
        or user_features.conversion_rate > 0
    )
    return {
        "total_interactions": int(user_features.total_interactions),
        "avg_session_length": round(float(user_features.avg_session_length), 3),
        "preferred_categories": list(user_features.preferred_categories),
        "price_sensitivity": round(float(user_features.price_sensitivity), 6),
        "click_through_rate": round(float(user_features.click_through_rate), 6),
        "conversion_rate": round(float(user_features.conversion_rate), 6),
        "last_active": int(user_features.last_active)
        if has_personalization_signal
        else 0,
    }


def _default_user_sequence_token() -> Dict[str, Any]:
    return {
        "length": 0,
        "latest_event_id": None,
        "latest_occurred_at": 0,
        "latest_product_id": None,
        "latest_action": None,
    }


def _build_cache_freshness_context(
    serving_versions: Dict[str, Any],
    user_feature_token: Dict[str, Any],
    user_sequence_token: Optional[Dict[str, Any]],
    *,
    content_feature_token: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    return {
        "serving_versions": serving_versions,
        "user_feature_token": user_feature_token,
        "user_sequence_token": user_sequence_token or _default_user_sequence_token(),
        "content_feature_token": content_feature_token
        or _content_feature_cache_token(
            None,
            None,
            None,
        ),
    }


def _content_feature_cache_token(
    content_id: Optional[str],
    content_features: Optional[Any],
    content_processed_at: Optional[float],
) -> Dict[str, Any]:
    if not content_id:
        return {
            "content_id": None,
            "content_features_present": False,
            "content_features_created_at": 0,
            "content_status_updated_at": 0,
        }
    return {
        "content_id": content_id,
        "content_features_present": content_features is not None,
        "content_features_created_at": round(
            float(getattr(content_features, "created_at", 0.0) or 0.0),
            6,
        ),
        "content_status_updated_at": round(float(content_processed_at or 0.0), 6),
    }


def _serving_version_context(runtime) -> Dict[str, Any]:
    global _serving_version_context_cache, _serving_version_context_paths

    paths = _serving_version_paths(runtime)
    if (
        _serving_version_context_cache is None
        or _serving_version_context_paths != paths
    ):
        _refresh_serving_version_context(runtime)
    return _serving_version_context_cache or {}


def _refresh_serving_version_context(runtime) -> Dict[str, Any]:
    global _serving_version_context_cache, _serving_version_context_paths

    _serving_version_context_paths = _serving_version_paths(runtime)
    _serving_version_context_cache = _build_serving_version_context_uncached(runtime)
    return _serving_version_context_cache


def _ranking_release_lineage(serving_versions: Dict[str, Any]) -> Dict[str, Any]:
    lineage = {
        "model_release_id": serving_versions.get("model_release_id"),
        "ranking_feature_contract_version": serving_versions.get(
            "ranking_feature_contract"
        ),
        "active_generation": serving_versions.get("active_generation"),
        "quality_gate_policy_version": serving_versions.get(
            "quality_gate_policy_version"
        ),
        "two_tower_release_id": serving_versions.get("two_tower_release_id"),
        "two_tower_active_generation": serving_versions.get(
            "two_tower_active_generation"
        ),
        "retrieval_quality_gate_policy_version": serving_versions.get(
            "retrieval_quality_gate_policy_version"
        ),
    }
    return {key: value for key, value in lineage.items() if value is not None}


def _serving_version_paths(
    runtime,
) -> Tuple[
    Optional[str],
    Optional[str],
    Optional[str],
    Optional[str],
    Optional[str],
    Optional[str],
    Optional[str],
]:
    cluster_metadata_path, cluster_centroids_path = _content_cluster_artifact_paths(
        runtime
    )
    return (
        runtime.config.model_config.ranking_model_path,
        runtime.config.vector_config.index_path,
        runtime.config.recommendation_config.sasrec_checkpoint_path,
        runtime.config.recommendation_config.sasrec_vocab_path,
        getattr(runtime.config.recommendation_config, "swing_itemcf_index_path", None),
        cluster_metadata_path,
        cluster_centroids_path,
    )


def _build_serving_version_context_uncached(runtime) -> Dict[str, Any]:
    ranking_path = runtime.config.model_config.ranking_model_path
    vector_path = runtime.config.vector_config.index_path
    swing_itemcf_index_path = getattr(
        runtime.config.recommendation_config,
        "swing_itemcf_index_path",
        None,
    )
    sasrec_checkpoint_path = runtime.config.recommendation_config.sasrec_checkpoint_path
    sasrec_vocab_path = runtime.config.recommendation_config.sasrec_vocab_path
    cluster_metadata_path, cluster_centroids_path = _content_cluster_artifact_paths(
        runtime
    )
    ranking_release = _serving_ranking_release()
    return {
        "ranking_model": ranking_release.get("model_version"),
        "ranking_feature_contract": (
            getattr(
                getattr(ranking_model, "config", None), "feature_contract_version", None
            )
            or getattr(
                getattr(runtime.config, "ranking_config", None),
                "feature_contract_version",
                RANKING_LTR_FEATURE_DEFINITION_VERSION,
            )
        ),
        "candidate_fusion_mode": getattr(
            getattr(runtime.config, "recommendation_config", None),
            "candidate_fusion_mode",
            "legacy",
        ),
        "candidate_rrf_k": getattr(
            getattr(runtime.config, "recommendation_config", None),
            "candidate_rrf_k",
            60,
        ),
        "model_release_id": ranking_release.get("model_release_id"),
        "active_generation": ranking_release.get("active_generation"),
        "quality_gate_policy_version": ranking_release.get(
            "quality_gate_policy_version"
        ),
        "ranking_checkpoint_mtime": _safe_file_mtime(ranking_path),
        "two_tower_model": (
            recommendation_engine.loaded_two_tower_version
            if recommendation_engine
            else None
        ),
        "two_tower_release_id": (
            getattr(recommendation_engine, "loaded_two_tower_release_id", None)
            if recommendation_engine
            else None
        ),
        "two_tower_active_generation": (
            getattr(recommendation_engine, "loaded_two_tower_generation", None)
            if recommendation_engine
            else None
        ),
        "retrieval_quality_gate_policy_version": (
            getattr(recommendation_engine, "loaded_two_tower_gate_policy", None)
            if recommendation_engine
            else None
        ),
        "cf_model": (
            recommendation_engine.cf_engine.model_version
            if recommendation_engine
            else None
        ),
        "cf_cold_start_overlay": (
            getattr(recommendation_engine.cf_engine, "cold_start_overlay_version", None)
            if recommendation_engine
            else None
        ),
        "cf_new_item_pool": (
            getattr(recommendation_engine.cf_engine, "new_item_pool_version", None)
            if recommendation_engine
            else None
        ),
        "sasrec_model": (
            getattr(recommendation_engine, "loaded_sasrec_version", None)
            if recommendation_engine
            else None
        ),
        "sasrec_checkpoint_mtime": _safe_file_mtime(sasrec_checkpoint_path),
        "sasrec_vocab_mtime": _safe_file_mtime(sasrec_vocab_path),
        "swing_itemcf_model": (
            getattr(recommendation_engine, "loaded_swing_itemcf_version", None)
            if recommendation_engine
            else None
        ),
        "swing_itemcf_index_mtime": _safe_file_mtime(swing_itemcf_index_path),
        "content_cluster_model": (
            getattr(recommendation_engine, "loaded_content_cluster_version", None)
            if recommendation_engine
            else None
        ),
        "content_cluster_metadata_mtime": (
            _safe_file_mtime(cluster_metadata_path) if cluster_metadata_path else None
        ),
        "content_cluster_centroids_mtime": (
            _safe_file_mtime(cluster_centroids_path) if cluster_centroids_path else None
        ),
        "content_cluster": _content_cluster_serving_version_context(),
        "vector_index_mtime": _safe_file_mtime(vector_path),
        "catalog": _catalog_serving_version_context(),
        "ranking_history_embeddings": _ranking_history_serving_context(runtime),
    }


def _serving_ranking_release() -> Dict[str, Any]:
    """Identity of the ranker serving this process: local model or DB pointer."""
    if ranking_model is not None:
        metadata = getattr(ranking_model, "artifact_metadata", {}) or {}
        return {
            "model_version": ranking_model.model_version,
            "model_release_id": metadata.get("model_release_id"),
            "active_generation": metadata.get("active_generation"),
            "quality_gate_policy_version": metadata.get("quality_gate_policy_version"),
        }
    return dict(_remote_ranking_release or {})


def _uses_remote_ranking_release() -> bool:
    return ranking_model is None and bool(
        ranking_coordinator_client_pool or ranking_client_pool
    )


async def _refresh_remote_ranking_release(runtime) -> bool:
    """Read the active ranking release pointer; return True when it changed.

    Remote runners activate the same pointer on their own poll, so the pointer
    can lead the generation a runner has loaded for up to one runner poll
    interval. On a DB error the last known release is kept.
    """
    global _remote_ranking_release
    if system_store is None or not _uses_remote_ranking_release():
        return False
    active = await system_store.get_active_model_checkpoint(
        ModelArtifactManager.RANKING_MODEL_NAME,
        environment=runtime.config.model_release_config.environment,
    )
    release: Optional[Dict[str, Any]] = None
    if active:
        payload = active.get("payload") or {}
        release = {
            "model_version": active.get("model_version"),
            "model_release_id": payload.get("model_release_id")
            or active.get("release_id"),
            "active_generation": payload.get("active_generation")
            if payload.get("active_generation") is not None
            else active.get("generation"),
            "quality_gate_policy_version": payload.get("quality_gate_policy_version"),
        }
    changed = release != _remote_ranking_release
    _remote_ranking_release = release
    return changed


def _content_cluster_artifact_paths(runtime) -> Tuple[Optional[str], Optional[str]]:
    recommendation_config = runtime.config.recommendation_config
    metadata_path = getattr(
        recommendation_config,
        "content_cluster_metadata_path",
        None,
    )
    centroids_path = getattr(
        recommendation_config,
        "content_cluster_centroids_path",
        None,
    )
    if metadata_path and centroids_path:
        return metadata_path, centroids_path
    cf_index_path = getattr(recommendation_config, "cf_index_path", None)
    if not cf_index_path:
        return metadata_path, centroids_path
    base_dir = Path(cf_index_path).parent
    return (
        metadata_path or str(base_dir / "content_clusters.metadata.json"),
        centroids_path or str(base_dir / "content_clusters.centroids.npz"),
    )


def _content_cluster_serving_version_context() -> Dict[str, Any]:
    if vector_search is None:
        return {
            "cluster_model_version": None,
            "num_clusters": 0,
            "assignment_count": 0,
            "product_count": 0,
            "created_at": 0,
        }
    if hasattr(vector_search, "get_content_cluster_version_context"):
        return vector_search.get_content_cluster_version_context()
    return {
        "cluster_model_version": getattr(
            vector_search, "content_cluster_model_version", None
        ),
        "num_clusters": 0,
        "assignment_count": len(
            getattr(vector_search, "content_cluster_assignments", {}) or {}
        ),
        "product_count": 0,
        "created_at": 0,
    }


def _candidate_generation_interaction_hint(
    engine: Any,
    user_features: UserFeatures,
    user_sequence_token: Dict[str, Any],
) -> Optional[List[Dict[str, Any]]]:
    if int((user_sequence_token or {}).get("length", 0) or 0) != 0:
        return None

    config = getattr(engine, "config", None)
    sasrec_requires_interactions = bool(
        getattr(config, "enable_sasrec", False)
        and getattr(getattr(engine, "sasrec_engine", None), "is_trained", False)
    )
    swing_requires_interactions = bool(
        getattr(config, "enable_swing_itemcf", False)
        and getattr(getattr(engine, "swing_itemcf_engine", None), "is_trained", False)
    )
    if sasrec_requires_interactions or swing_requires_interactions:
        return None

    if int(getattr(user_features, "total_interactions", 0) or 0) <= 0:
        return []
    return None


def _catalog_serving_version_context() -> Dict[str, Any]:
    if vector_search is None:
        return {"catalog_version": None, "last_updated": None, "product_count": 0}
    if hasattr(vector_search, "get_catalog_version_context"):
        return vector_search.get_catalog_version_context()
    return {
        "catalog_version": int(getattr(vector_search, "last_updated", 0) or 0),
        "last_updated": int(getattr(vector_search, "last_updated", 0) or 0),
        "product_count": len(getattr(vector_search, "product_metadata", {}) or {}),
    }


def _safe_file_mtime(path: Optional[str]) -> Optional[int]:
    if not path:
        return None
    try:
        return int(Path(path).stat().st_mtime)
    except OSError:
        return None


async def _join_or_create_recommendation_singleflight(
    key: str,
) -> Tuple[asyncio.Future, bool]:
    loop = asyncio.get_running_loop()
    async with _recommendation_singleflight_lock:
        existing = _recommendation_singleflight.get(key)
        if existing is not None:
            return existing, False
        future = loop.create_future()
        _recommendation_singleflight[key] = future
        return future, True


async def _resolve_recommendation_singleflight(
    key: Optional[str],
    future: Optional[asyncio.Future],
    *,
    result: Optional[Dict[str, Any]] = None,
    exception: Optional[BaseException] = None,
) -> None:
    if key is None or future is None:
        return
    async with _recommendation_singleflight_lock:
        if _recommendation_singleflight.get(key) is future:
            _recommendation_singleflight.pop(key, None)
    if future.done():
        return
    if exception is not None:
        future.set_exception(exception)
        future.add_done_callback(_consume_singleflight_exception)
    else:
        future.set_result(result or {})


def _build_singleflight_result(
    recommendations: List[Any],
    *,
    total_candidates: int,
    content_processed: bool,
    fallback: bool = False,
    fallback_reason: Optional[str] = None,
) -> Dict[str, Any]:
    return {
        "recommendations": recommendations,
        "total_candidates": total_candidates,
        "content_processed": content_processed,
        "fallback": fallback,
        "fallback_reason": fallback_reason,
    }


def _consume_singleflight_exception(future: asyncio.Future) -> None:
    try:
        future.exception()
    except (asyncio.CancelledError, asyncio.InvalidStateError):
        pass


def _is_recommendable_product(metadata: Optional[Dict[str, Any]]) -> bool:
    if not metadata:
        return True
    return not (
        metadata.get("active") is False
        or metadata.get("in_stock") is False
        or metadata.get("deleted") is True
        or metadata.get("is_deleted") is True
    )


def _filter_recommendable_candidates(
    candidates: List[Any],
    metadata_map: Dict[str, Dict[str, Any]],
) -> List[Any]:
    return [
        candidate
        for candidate in candidates
        if _is_recommendable_product(metadata_map.get(candidate.product_id))
    ]


def _count_candidate_source_tokens(candidates: List[Any]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for candidate in candidates:
        for source in str(getattr(candidate, "source", None) or "unknown").split("+"):
            source = source or "unknown"
            counts[source] = counts.get(source, 0) + 1
    return counts


def _count_ranked_source_tokens(
    recommendations: List[Any],
    candidate_source_by_product: Dict[str, str],
) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for recommendation in recommendations:
        product_id = (
            recommendation.get("product_id")
            if isinstance(recommendation, dict)
            else getattr(recommendation, "product_id", None)
        )
        source_value = candidate_source_by_product.get(product_id, "unknown")
        for source in str(source_value or "unknown").split("+"):
            source = source or "unknown"
            counts[source] = counts.get(source, 0) + 1
    return counts


def _recommendation_field(item: Any, key: str, default: Any = None) -> Any:
    if isinstance(item, dict):
        return item.get(key, default)
    return getattr(item, key, default)


def _bounded_impression_context_value(value: Any) -> Any:
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value[:512] if isinstance(value, str) else value
    if isinstance(value, list):
        bounded = []
        for item in value[:20]:
            if isinstance(item, (str, int, float, bool)) or item is None:
                bounded.append(item[:512] if isinstance(item, str) else item)
        return bounded
    return None


def _build_impression_context_snapshot(
    context: Optional[Dict[str, Any]],
    *,
    content_id: Optional[str],
) -> Dict[str, Any]:
    source = context or {}
    snapshot: Dict[str, Any] = {}
    for key in _IMPRESSION_CONTEXT_KEYS:
        if key not in source:
            continue
        bounded = _bounded_impression_context_value(source.get(key))
        if bounded is not None:
            snapshot[key] = bounded
    if content_id is not None:
        snapshot["content_id"] = content_id
    return snapshot


def _candidate_score_snapshot(candidate: Optional[CandidateProduct]) -> Dict[str, Any]:
    if candidate is None:
        return {}
    return {
        "collaborative_score": candidate.collaborative_score,
        "content_similarity_score": candidate.content_similarity_score,
        "popularity_score": candidate.popularity_score,
        "combined_score": candidate.combined_score,
        **retrieval_lineage_snapshot(candidate),
    }


def _build_displayed_item_snapshots(
    recommendations: List[Any],
    *,
    candidate_by_product: Dict[str, CandidateProduct],
    product_metadata_map: Dict[str, Dict[str, Any]],
    max_items: int,
    user_id: Optional[str] = None,
    user_features: Optional[UserFeatures] = None,
    observation_context: Optional[Dict[str, Any]] = None,
    as_of_ts: Optional[float] = None,
    feature_definition_version: str = RANKING_LTR_FEATURE_DEFINITION_VERSION,
) -> List[Dict[str, Any]]:
    """Build bounded top-k item snapshots for impression-backed LTR."""
    if max_items <= 0:
        return []

    displayed_items: List[Dict[str, Any]] = []
    for position, recommendation in enumerate(recommendations[:max_items], start=1):
        product_id = _recommendation_field(recommendation, "product_id")
        if not product_id:
            continue
        product_id = str(product_id)
        candidate = candidate_by_product.get(product_id)
        metadata = product_metadata_map.get(product_id, {})
        source = (
            getattr(candidate, "source", None)
            or _recommendation_field(recommendation, "source")
            or _recommendation_field(recommendation, "candidate_source")
        )
        scores = _candidate_score_snapshot(candidate)
        cached_scores = _recommendation_field(recommendation, "candidate_scores", {})
        if isinstance(cached_scores, dict):
            scores.update({key: value for key, value in cached_scores.items()})
        scores.update(
            {
                "ranking_score": _recommendation_field(
                    recommendation,
                    "ranking_score",
                    scores.get("combined_score"),
                ),
                "serving_score": _recommendation_field(
                    recommendation,
                    "ranking_score",
                    scores.get("combined_score"),
                ),
                "raw_ranking_score": _recommendation_field(
                    recommendation,
                    "raw_ranking_score",
                    scores.get("combined_score"),
                ),
                "ctcvr": _recommendation_field(recommendation, "ctcvr", None),
                "predicted_value": _recommendation_field(
                    recommendation, "predicted_value", None
                ),
                "score_policy_version": _recommendation_field(
                    recommendation,
                    "score_policy_version",
                    SCORE_POLICY_VERSION,
                ),
                "confidence_score": _recommendation_field(
                    recommendation,
                    "confidence_score",
                    None,
                ),
            }
        )
        feature_snapshot = {
            **dict(metadata),
            "price": _recommendation_field(
                recommendation,
                "price",
                metadata.get("price"),
            ),
            "category": _recommendation_field(
                recommendation,
                "category",
                metadata.get("category"),
            ),
            "brand": _recommendation_field(
                recommendation,
                "brand",
                metadata.get("brand"),
            ),
            "candidate_source": source,
        }
        item_snapshot = {
            "product_id": product_id,
            "position": position,
            "candidate_source": source,
            "source": source,
            "collaborative_score": scores.get("collaborative_score"),
            "content_similarity_score": scores.get("content_similarity_score"),
            "popularity_score": scores.get("popularity_score"),
            "combined_score": scores.get("combined_score"),
            "ranking_score": scores.get("ranking_score"),
            "serving_score": scores.get("serving_score"),
            "raw_ranking_score": scores.get("raw_ranking_score"),
            "ctcvr": scores.get("ctcvr"),
            "predicted_value": scores.get("predicted_value"),
            "score_policy_version": scores.get("score_policy_version"),
            "confidence_score": scores.get("confidence_score"),
            "price": _recommendation_field(
                recommendation,
                "price",
                metadata.get("price"),
            ),
            "category": _recommendation_field(
                recommendation,
                "category",
                metadata.get("category"),
            ),
            "brand": _recommendation_field(
                recommendation,
                "brand",
                metadata.get("brand"),
            ),
            "feature_snapshot": feature_snapshot,
            "item_snapshot_complete": bool(metadata),
            "scores": scores,
        }
        if as_of_ts is not None and user_id and user_features is not None:
            user_feature_snapshot = _recommendation_item_payload(user_features)
            bundle = {
                "as_of_ts": float(as_of_ts),
                "candidate_features": scores,
                "context": dict(observation_context or {}),
                "feature_definition_version": feature_definition_version,
                "product_id": product_id,
                "product_metadata": feature_snapshot,
                "user_features": user_feature_snapshot,
                "user_id": user_id,
            }
            item_snapshot.update(
                {
                    "as_of_ts": float(as_of_ts),
                    "feature_definition_version": feature_definition_version,
                    "feature_bundle_hash": payload_sha256(bundle),
                }
            )
        displayed_items.append(item_snapshot)
    return displayed_items


def _ranker_scores_by_product(recommendations: List[Any]) -> Dict[str, float]:
    """Index finite raw ranker scores already returned for the rerank pool."""
    scores: Dict[str, float] = {}
    for recommendation in recommendations:
        product_id = _recommendation_field(recommendation, "product_id")
        raw_score = _recommendation_field(recommendation, "raw_ranking_score", None)
        if not product_id or raw_score is None or isinstance(raw_score, bool):
            continue
        try:
            value = float(raw_score)
        except (TypeError, ValueError):
            continue
        if math.isfinite(value):
            scores[str(product_id)] = value
    return scores


def _build_rejected_candidate_snapshots(
    candidates: List[CandidateProduct],
    recommendations: List[Any],
    *,
    product_metadata_map: Dict[str, Dict[str, Any]],
    max_items: int,
    ranker_scores_by_product: Optional[Dict[str, float]] = None,
) -> List[Dict[str, Any]]:
    """Build bounded ranker-rejected snapshots for weak retrieval negatives.

    ``ranker_scores_by_product`` holds raw scores the ranker already returned
    for the rerank pool (e.g. MMR candidates that missed the final slate).
    Those snapshots carry ``raw_ranking_score`` and ``ranker_scored=True``;
    candidates the ranker did not return are marked ``ranker_scored=False``.
    """
    if max_items <= 0:
        return []

    returned_product_ids = {
        str(product_id)
        for product_id in (
            _recommendation_field(recommendation, "product_id")
            for recommendation in recommendations
        )
        if product_id
    }
    rejected_items: List[Dict[str, Any]] = []
    for position, candidate in enumerate(candidates, start=1):
        if len(rejected_items) >= max_items:
            break
        product_id = str(candidate.product_id or "")
        if not product_id or product_id in returned_product_ids:
            continue
        metadata = product_metadata_map.get(product_id, {})
        scores = _candidate_score_snapshot(candidate)
        ranker_score = (ranker_scores_by_product or {}).get(product_id)
        scores["ranker_scored"] = ranker_score is not None
        if ranker_score is not None:
            scores["raw_ranking_score"] = ranker_score
        rejected_items.append(
            {
                "product_id": product_id,
                "position": position,
                "candidate_source": candidate.source,
                "source": candidate.source,
                "feature_snapshot": {
                    "price": metadata.get("price"),
                    "category": metadata.get("category"),
                    "brand": metadata.get("brand"),
                    "candidate_source": candidate.source,
                },
                "scores": scores,
            }
        )
    return rejected_items


def _attach_displayed_item_snapshot_metadata(
    recommendation_payloads: List[Dict[str, Any]],
    displayed_items: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    snapshots_by_product = {
        item.get("product_id"): item
        for item in displayed_items
        if item.get("product_id")
    }
    enriched_payloads: List[Dict[str, Any]] = []
    for payload in recommendation_payloads:
        enriched = dict(payload)
        snapshot = snapshots_by_product.get(enriched.get("product_id"))
        if snapshot:
            source = snapshot.get("source") or snapshot.get("candidate_source")
            if source is not None:
                enriched.setdefault("source", source)
                enriched.setdefault("candidate_source", source)
            enriched.setdefault("candidate_scores", snapshot.get("scores") or {})
        enriched_payloads.append(enriched)
    return enriched_payloads


def _recommendation_product_ids(recommendations: List[Any]) -> List[str]:
    product_ids = []
    for item in recommendations:
        product_id = _recommendation_field(item, "product_id")
        if product_id:
            product_ids.append(str(product_id))
    return product_ids


@app.on_event("startup")
async def startup_event():
    global feature_store, vector_search, recommendation_engine, ranking_model, ranking_batcher, ranking_client_pool, ranking_coordinator_client_pool, kafka_manager
    global system_store
    global serving_artifact_sync_task, known_user_snapshot_refresh_task
    global content_feature_snapshot_refresh_task, content_feature_rehydrator
    global object_storage, artifact_manager
    global best_effort_task_queue, recommendation_outbox_task
    global _serving_version_context_cache, _serving_version_context_paths
    global _remote_ranking_release, _impression_outbox_batcher
    global _late_impression_retirer
    global _recommendation_outbox_wakeup, kafka_supervisor

    runtime = app.state.runtime
    _serving_version_context_cache = None
    _serving_version_context_paths = None
    _remote_ranking_release = None
    runtime.config = Config()
    _impression_outbox_batcher = _build_impression_outbox_batcher(
        runtime.config.recommendation_config, runtime.config.database_config
    )
    _late_impression_retirer = None
    _recommendation_outbox_wakeup = asyncio.Event()
    configure_service_logging(runtime)
    best_effort_task_queue = _BestEffortTaskQueue(runtime)
    await best_effort_task_queue.start()
    _configure_torch_runtime(runtime)
    ranking_urls = RoundRobinAsyncClientPool.parse_urls(
        runtime.config.service_topology_config.ranking_service_urls,
        fallback=runtime.config.service_topology_config.ranking_service_url or None,
    )
    if (
        runtime.config.service_topology_config.ranking_single_coordinator_enabled
        and len(ranking_urls) > 1
    ):
        logger.info(
            "ranking_single_coordinator_enabled",
            extra={
                "configured_urls": len(ranking_urls),
                "selected_url": ranking_urls[0],
            },
        )
        ranking_urls = ranking_urls[:1]
    if ranking_urls:
        topology = runtime.config.service_topology_config
        ranking_client_pool = RoundRobinAsyncClientPool(
            ranking_urls,
            timeout=httpx.Timeout(
                connect=topology.proxy_connect_timeout_seconds,
                read=topology.proxy_read_timeout_seconds,
                write=topology.proxy_write_timeout_seconds,
                pool=topology.proxy_pool_timeout_seconds,
            ),
            limits=httpx.Limits(
                max_connections=topology.proxy_max_connections,
                max_keepalive_connections=topology.proxy_max_keepalive_connections,
                keepalive_expiry=topology.proxy_keepalive_expiry_seconds,
            ),
        )
    topology = runtime.config.service_topology_config
    if (
        topology.ranking_coordinator_direct_enabled
        and topology.ranking_coordinator_host
    ):
        ranking_coordinator_client_pool = RankingCoordinatorClientPool(
            topology.ranking_coordinator_host,
            topology.ranking_coordinator_port,
            pool_size=topology.ranking_coordinator_client_pool_size,
            connect_timeout_seconds=topology.ranking_coordinator_connect_timeout_seconds,
            request_timeout_seconds=topology.ranking_coordinator_request_timeout_seconds,
            auth_settings=RankingRuntimeAuthSettings.from_config(runtime.config),
        )

    feature_store = FeatureStore(
        runtime.config.redis_config,
        runtime.config.cache_config,
        observability=runtime.observability,
    )
    feature_store.configure_known_user_snapshot(
        enabled=runtime.config.recommendation_config.known_user_snapshot_enabled,
        max_users=runtime.config.recommendation_config.known_user_snapshot_max_users,
    )
    feature_store.configure_content_feature_snapshot(
        enabled=runtime.config.recommendation_config.content_features_snapshot_enabled,
        max_items=runtime.config.recommendation_config.content_features_snapshot_max_items,
    )
    await feature_store.initialize()
    if runtime.config.recommendation_config.known_user_snapshot_enabled:
        await feature_store.refresh_known_user_snapshot()
        known_user_snapshot_refresh_task = asyncio.create_task(
            _periodic_known_user_snapshot_refresh(runtime),
            name="known-user-snapshot-refresh",
        )
    if runtime.config.recommendation_config.content_features_snapshot_enabled:
        await feature_store.refresh_content_feature_snapshot()
        content_feature_snapshot_refresh_task = asyncio.create_task(
            _periodic_content_feature_snapshot_refresh(runtime),
            name="content-feature-snapshot-refresh",
        )

    if runtime.config.database_config.enable:
        system_store = SystemStore(
            runtime.config.database_config,
            observability=runtime.observability,
        )
        await system_store.initialize()
        await _warm_impression_outbox_pool(runtime)
    content_feature_rehydrator = _build_content_feature_rehydrator(
        runtime, system_store
    )

    if (
        os.getenv("ENVIRONMENT", "").lower() == "production"
        and runtime.config.recommendation_config.candidate_fusion_mode == "rrf"
    ):
        from video_commerce.ml.phase_c_evidence import active_rrf_release_valid

        active = (
            await system_store.get_active_model_checkpoint(
                ModelArtifactManager.RANKING_MODEL_NAME,
                environment=runtime.config.model_release_config.environment,
            )
            if system_store is not None
            else None
        )
        if not active_rrf_release_valid(active):
            raise RuntimeError(
                "production RRF requires a promoted Phase C ranking quality gate (v2+) release with matching fusion policy"
            )

    object_storage = ObjectStorage(runtime.config.object_storage_config)
    await object_storage.initialize()
    artifact_manager = ModelArtifactManager(
        system_store=system_store,
        object_storage=object_storage,
        model_config=runtime.config.model_config,
        recommendation_config=runtime.config.recommendation_config,
        observability=runtime.observability,
    )

    vector_search = VectorSearchEngine(runtime.config.vector_config)
    visual_index_manifest = str(
        runtime.config.model_config.retrieval_visual_product_index_manifest_path or ""
    ).strip()
    if visual_index_manifest and artifact_manager is not None:
        await artifact_manager.sync_latest_visual_product_index(
            expected_clip_model_id=runtime.config.model_config.clip_model,
            expected_clip_revision=runtime.config.model_config.clip_revision,
        )
    if visual_index_manifest:
        vector_search.activate_visual_product_index(
            visual_index_manifest,
            expected_clip_model_id=runtime.config.model_config.clip_model,
            expected_clip_revision=runtime.config.model_config.clip_revision,
        )
    else:
        await vector_search.load_index()
    if (
        runtime.config.recommendation_config.retrieval_visual_attention_enabled
        and vector_search.visual_product_index_version
        != runtime.config.recommendation_config.retrieval_visual_product_index_version
    ):
        raise RuntimeError(
            "visual attention recall cannot activate against an incompatible "
            "product CLIP index"
        )
    feature_store.prime_product_metadata_memory_cache(vector_search.product_metadata)
    if runtime.config.recommendation_config.preload_product_metadata_on_startup:
        await feature_store.store_product_metadata_batch(vector_search.product_metadata)
    recommendation_engine = RecommendationEngine(
        feature_store,
        vector_search,
        runtime.config.recommendation_config,
        artifact_manager=artifact_manager,
        training_sequence_lookback_days=(
            runtime.config.database_config.training_sequence_lookback_days
        ),
    )
    await recommendation_engine.load_serving_state()

    if _should_initialize_local_ranker(runtime):
        ranking_model = RankingModel(
            getattr(runtime.config, "ranking_config", None),
            observability=runtime.observability,
        )
        ranking_checkpoint = None
        if artifact_manager:
            ranking_checkpoint = await artifact_manager.sync_selected_ranking_checkpoint(
                gate_mode=runtime.config.model_release_config.gate_mode,
                environment=runtime.config.model_release_config.environment,
                expected_feature_schema_version=ranking_model.feature_schema_version,
            )
        if ranking_checkpoint:
            ranking_model = await artifact_manager.prepare_ranking_replacement(
                ranking_model,
                ranking_checkpoint,
                environment=runtime.config.model_release_config.environment,
            )
            await artifact_manager.record_generation_activation(
                ranking_checkpoint,
                environment=runtime.config.model_release_config.environment,
                state="ready",
            )
        else:
            await ranking_model.load_model(
                runtime.config.model_config.ranking_model_path
            )
        ranking_model.enable_profiling_logs = (
            runtime.config.monitoring_config.enable_profiling_logs
        )
        ranking_model.profiling_log_min_duration_ms = (
            runtime.config.monitoring_config.profiling_log_min_duration_ms
        )
    else:
        ranking_model = None
    try:
        await _refresh_remote_ranking_release(runtime)
    except Exception as exc:
        logger.warning("remote_ranking_release_lookup_failed: %s", exc)
    _refresh_serving_version_context(runtime)
    if ranking_model is not None and (
        not ranking_client_pool
        or runtime.config.service_topology_config.ranking_service_fallback_enabled
    ):
        ranking_batcher = RankingBatcher(
            ranking_model,
            getattr(runtime.config, "ranking_config", None),
            observability=runtime.observability,
        )
        await ranking_batcher.start()
    if runtime.config.ranking_config.checkpoint_sync_interval_seconds > 0:
        # Retrieval artifacts and the remote ranking release must hot-swap in
        # every topology, not only when a local ranker is loaded.
        serving_artifact_sync_task = asyncio.create_task(
            _periodic_serving_artifact_sync(runtime),
            name="serving-artifact-sync",
        )

    if runtime.config.kafka_config.enable:
        # Kafka being down at boot no longer disables impressions until a
        # restart: the supervisor keeps retrying and the outbox dispatcher
        # starts from on_connected. Until then responses carry no
        # impression_id (impression_tracking: unavailable).
        kafka_supervisor = KafkaProducerSupervisor(
            runtime.config.kafka_config,
            service_name=runtime.service_name,
            observability=runtime.observability,
            on_connected=_on_kafka_connected,
        )
        await kafka_supervisor.start()

    logger.info(
        "recommendation_service_worker_started",
        extra={
            "service": runtime.service_name,
            "process_id": os.getpid(),
            "configured_workers": runtime.config.service_topology_config.recommendation_workers,
            "torch_num_threads": torch.get_num_threads(),
            "torch_num_interop_threads": torch.get_num_interop_threads(),
        },
    )


_IMPRESSION_OUTBOX_WARMUP_TIMEOUT_SECONDS = 5.0


async def _warm_impression_outbox_pool(runtime) -> None:
    """Prime the DB connections the served-impression write will use.

    Without this the first impression after a deploy pays for connection
    setup and statement prepare inside its own budget and can come back
    impression_tracking "unavailable". Best effort: bounded, logged, and
    never fails startup or readiness.
    """
    if system_store is None:
        return
    connections = max(1, int(runtime.config.database_config.pool_size))
    started_at = time.perf_counter()
    try:
        primed = await asyncio.wait_for(
            system_store.warm_hot_path_pool(connections),
            timeout=_IMPRESSION_OUTBOX_WARMUP_TIMEOUT_SECONDS,
        )
    except Exception as exc:
        logger.warning(
            "recommendation_impression_outbox_warmup_failed",
            extra={
                "connections": connections,
                "elapsed_ms": round((time.perf_counter() - started_at) * 1000, 1),
                "error": repr(exc),
            },
        )
        return
    logger.info(
        "recommendation_impression_outbox_warmup_complete",
        extra={
            "connections": primed,
            "elapsed_ms": round((time.perf_counter() - started_at) * 1000, 1),
        },
    )


def _on_kafka_connected(manager) -> None:
    """Publish the manager and start the outbox dispatcher (once) on connect."""
    global kafka_manager, recommendation_outbox_task
    kafka_manager = manager
    if system_store is None:
        return
    if recommendation_outbox_task is None or recommendation_outbox_task.done():
        recommendation_outbox_task = asyncio.create_task(
            _run_recommendation_outbox_dispatcher(),
            name="recommendation-event-outbox",
        )


@app.on_event("shutdown")
async def shutdown_event():
    global serving_artifact_sync_task, known_user_snapshot_refresh_task
    global content_feature_snapshot_refresh_task, content_feature_rehydrator
    global best_effort_task_queue, ranking_coordinator_client_pool
    global recommendation_outbox_task, kafka_supervisor, kafka_manager
    global _late_impression_retirer

    # The closed batcher stays in place so late requests skip tracking
    # instead of building a new one.
    if _impression_outbox_batcher is not None:
        await _impression_outbox_batcher.close()
    if _late_impression_retirer is not None:
        await _late_impression_retirer.close()
        _late_impression_retirer = None

    if recommendation_outbox_task:
        recommendation_outbox_task.cancel()
        try:
            await recommendation_outbox_task
        except asyncio.CancelledError:
            pass
        recommendation_outbox_task = None

    if serving_artifact_sync_task:
        serving_artifact_sync_task.cancel()
        try:
            await serving_artifact_sync_task
        except asyncio.CancelledError:
            pass
        serving_artifact_sync_task = None
    if known_user_snapshot_refresh_task:
        known_user_snapshot_refresh_task.cancel()
        try:
            await known_user_snapshot_refresh_task
        except asyncio.CancelledError:
            pass
        known_user_snapshot_refresh_task = None
    if content_feature_snapshot_refresh_task:
        content_feature_snapshot_refresh_task.cancel()
        try:
            await content_feature_snapshot_refresh_task
        except asyncio.CancelledError:
            pass
        content_feature_snapshot_refresh_task = None
    if content_feature_rehydrator:
        await content_feature_rehydrator.close()
        content_feature_rehydrator = None
    if best_effort_task_queue:
        await best_effort_task_queue.close()
        best_effort_task_queue = None
    if ranking_batcher:
        await ranking_batcher.close()
    if ranking_coordinator_client_pool:
        await ranking_coordinator_client_pool.aclose()
        ranking_coordinator_client_pool = None
    if ranking_client_pool:
        await ranking_client_pool.aclose()
    if recommendation_engine:
        recommendation_engine.close()
    if feature_store:
        await feature_store.close()
    if system_store:
        await system_store.close()
    if kafka_supervisor:
        await kafka_supervisor.stop()
        kafka_supervisor = None
    elif kafka_manager:
        await close_kafka()
    kafka_manager = None


@app.get("/")
async def root():
    return {
        "service": "recommendation-service",
        "version": "1.0.0",
        "health": "/health",
        "livez": "/livez",
        "readyz": "/readyz",
    }


@app.get("/livez")
async def livez():
    return build_liveness_payload(app.state.runtime)


async def _bounded_readiness_check(awaitable) -> Dict[str, Any]:
    """Keep one slow dependency from pushing the probe past its timeout."""
    started_at = time.perf_counter()
    try:
        return await asyncio.wait_for(
            awaitable, timeout=_READINESS_CHECK_TIMEOUT_SECONDS
        )
    except asyncio.TimeoutError:
        return {
            "status": "unhealthy",
            "response_time_ms": round((time.perf_counter() - started_at) * 1000, 2),
            "error": "readiness check timed out",
        }


async def _database_readiness() -> Dict[str, Any]:
    if not system_store:
        return {"status": "healthy", "response_time_ms": 0.0}
    database_status = await system_store.health_check()
    return {
        "status": database_status.status,
        "response_time_ms": database_status.response_time_ms,
        "error": database_status.error,
    }


async def _kafka_readiness(runtime) -> Dict[str, Any]:
    if kafka_manager:
        kafka_status = await kafka_manager.health_check()
        producer_health = kafka_status.get("producer", {})
        return {
            "status": producer_health.get("status", "healthy"),
            "response_time_ms": 0.0,
            "error": None
            if producer_health.get("connected")
            else "Kafka producer unavailable",
        }
    if runtime.config.kafka_config.enable:
        return {"status": "degraded", "error": "Kafka producer unavailable"}
    return {"status": "healthy", "response_time_ms": 0.0}


async def _healthy_check() -> Dict[str, Any]:
    return {"status": "healthy", "response_time_ms": 0.0}


@app.get("/readyz")
async def readyz():
    runtime = app.state.runtime
    redis_health, database_health, kafka_health, ranking_service_health = (
        await asyncio.gather(
            _bounded_readiness_check(feature_store.health_check()),
            _bounded_readiness_check(_database_readiness()),
            _bounded_readiness_check(_kafka_readiness(runtime)),
            _bounded_readiness_check(
                _probe_ranking_service_ready(runtime)
                if ranking_client_pool
                else _healthy_check()
            ),
        )
    )
    critical = {"redis", "vector_search"}
    if ranking_model is not None:
        # A loaded local ranker must actually work; an untrained one reports
        # degraded and still passes.
        critical.add("ranking_model")
        ranking_health = ranking_model.health_check()
    else:
        ranking_health = {"status": "healthy", "mode": "remote"}

    # Critical checks pass when healthy or degraded; everything else (remote
    # ranking, Kafka, Postgres only degrade a response) is reported but never
    # pulls every pod out of the Service at once.
    return build_readiness_response(
        runtime,
        {
            "redis": redis_health,
            "vector_search": vector_search.health_check(),
            "database": database_health,
            "ranking_model": ranking_health,
            "ranking_service": ranking_service_health,
            "kafka": kafka_health,
        },
        critical=critical,
        redact_errors=True,
    )


@app.post("/api/recommendations")
async def get_recommendations(
    http_request: Request,
    response: Response,
    payload: RecommendationRequest = Body(...),
):
    start_time = time.time()
    started_at = time.perf_counter()
    runtime = app.state.runtime
    service_topology_config = getattr(
        runtime.config,
        "service_topology_config",
        None,
    )
    max_inflight = int(
        getattr(service_topology_config, "max_inflight_recommendations", 0) or 0
    )
    if max_inflight > 0 and runtime.active_requests >= max_inflight:
        raise HTTPException(status_code=503, detail="Recommendation service overloaded")
    profile = {
        "process_id": getattr(http_request.state, "worker_process_id", os.getpid()),
        "worker_active_requests_at_entry": getattr(
            http_request.state,
            "worker_active_requests_at_entry",
            runtime.active_requests,
        ),
        "worker_handled_requests": getattr(
            http_request.state,
            "worker_handled_requests",
            runtime.handled_requests,
        ),
        "worker_max_active_requests_seen": runtime.max_active_requests,
        "torch_num_threads": torch.get_num_threads(),
        "torch_num_interop_threads": torch.get_num_interop_threads(),
        "handler_queue_ms": round(
            (started_at - getattr(http_request.state, "request_started_at", started_at))
            * 1000,
            2,
        ),
        "cache_lookup_ms": 0.0,
        "candidate_cache_lookup_ms": 0.0,
        "content_features_ms": 0.0,
        "content_status_ms": 0.0,
        "user_features_ms": 0.0,
        "user_sequence_token_ms": 0.0,
        "candidate_generation_ms": 0.0,
        "candidate_cache_write_ms": 0.0,
        "metadata_lookup_ms": 0.0,
        "ranking_ms": 0.0,
        "history_embeddings_ms": 0.0,
        "history_embeddings_status": (
            "enabled" if _is_ranking_history_embeddings_enabled(runtime) else "disabled"
        ),
        "slate_diversity_enabled": _is_mmr_slate_diversity_enabled(
            runtime.config.recommendation_config
        ),
        "slate_diversity_method": getattr(
            runtime.config.recommendation_config,
            "slate_diversity_method",
            "mmr",
        ),
        "slate_diversity_ms": 0.0,
        "slate_diversity_pool_size": 0,
        "slate_diversity_selected_count": 0,
        "cache_write_ms": 0.0,
        "analytics_log_ms": 0.0,
        "kafka_schedule_ms": 0.0,
        "total_ms": 0.0,
        "candidate_count": 0,
        "ranked_count": 0,
        "candidate_source_counts": {},
        "candidate_source_counts_before_filter": {},
        "ranked_source_counts": {},
        "ranked_sasrec_count": 0,
        "cache_hit": False,
        "candidate_cache_hit": False,
        "metadata_cache_miss_count": 0,
        "filtered_unavailable_candidates": 0,
        "singleflight_joined": False,
        "singleflight_wait_ms": 0.0,
        "serving_path": "live_candidates_then_rank",
    }
    singleflight_key: Optional[str] = None
    singleflight_future: Optional[asyncio.Future] = None
    owns_singleflight = False

    try:
        content_features = None
        content_processed_at = None
        content_features_task = None
        content_processed_at_task = None
        if payload.content_id:
            content_features_task = asyncio.create_task(
                _timed_awaitable(
                    _bounded_hot_path_read(
                        runtime,
                        "content_features",
                        _read_content_features(payload.content_id),
                        None,
                    )
                ),
                name="recommendation-content-features",
            )
            content_processed_at_task = asyncio.create_task(
                _timed_awaitable(
                    _bounded_hot_path_read(
                        runtime,
                        "content_processed_at",
                        feature_store.get_content_processed_time(payload.content_id),
                        None,
                    )
                ),
                name="recommendation-content-processed-at",
            )

        din_sequences = None
        din_history_failed = False
        stage_started = time.perf_counter()
        user_features, user_sequence_token = await _bounded_hot_path_read(
            runtime,
            "user_serving_context",
            feature_store.get_user_serving_context(
                payload.user_id,
                sequence_limit=200,
                cache_default=False,
            ),
            (
                _default_user_features(payload.user_id),
                _default_user_sequence_token(),
            ),
        )
        profile["user_features_ms"] = round(
            (time.perf_counter() - stage_started) * 1000, 2
        )
        profile["user_sequence_token_ms"] = 0.0
        if _is_din_enabled(runtime):
            try:
                din_sequences = await _read_din_sequences_strict(
                    runtime, payload.user_id, start_time
                )
            except Exception as exc:
                din_history_failed = True
                logger.error("din_history_unavailable_combined_score_fallback: %s", exc)

        if content_features_task:
            (
                content_features,
                profile["content_features_ms"],
            ) = await content_features_task
        if content_processed_at_task:
            (
                content_processed_at,
                profile["content_status_ms"],
            ) = await content_processed_at_task
        content_cache_writes_allowed = (
            payload.content_id is None or content_features is not None
        ) and not din_history_failed
        serving_versions = _serving_version_context(runtime)
        user_feature_token = _user_feature_cache_token(user_features)
        freshness_context = _build_cache_freshness_context(
            serving_versions,
            user_feature_token,
            user_sequence_token,
            content_feature_token=_content_feature_cache_token(
                payload.content_id,
                content_features,
                content_processed_at,
            ),
        )
        if din_sequences is not None:
            freshness_context["din_sequence_token"] = build_din_freshness_token(
                din_sequences
            )
        cache_key = feature_store.generate_context_hash(
            {
                **_build_recommendation_cache_context(
                    payload,
                    current_time=start_time,
                    recommendation_config=runtime.config.recommendation_config,
                ),
                **freshness_context,
            }
        )
        cached, profile["cache_lookup_ms"] = await _read_recommendation_cache(
            runtime,
            payload.user_id,
            cache_key,
            skip=din_history_failed,
        )
        if cached:
            profile["cache_hit"] = True
            profile["serving_path"] = "recommendation_cache"
            profile["ranked_count"] = len(cached)
            profile["total_ms"] = round((time.perf_counter() - started_at) * 1000, 2)
            cache_impression_id = None
            cached_displayed_items: List[Dict[str, Any]] = []
            if runtime.config.recommendation_config.impression_logging_enabled:
                cache_impression_id = uuid.uuid4().hex
                cached_displayed_items = _build_displayed_item_snapshots(
                    cached,
                    candidate_by_product={},
                    product_metadata_map={},
                    max_items=int(
                        runtime.config.recommendation_config.impression_max_items
                    ),
                    user_id=payload.user_id,
                    user_features=user_features,
                    observation_context=dict(payload.context or {}),
                    as_of_ts=start_time,
                    feature_definition_version=RANKING_LTR_FEATURE_DEFINITION_VERSION,
                )
            client_connected = not await _is_request_disconnected(http_request)
            if kafka_manager and client_connected:
                cache_tracking_durable = await _stage_served_impression_event(
                    user_id=payload.user_id,
                    recommendations=_recommendation_product_ids(cached),
                    response_time_ms=int((time.time() - start_time) * 1000),
                    request_id=getattr(http_request.state, "request_id", None),
                    metadata={
                        **(
                            {"impression_id": cache_impression_id}
                            if cache_impression_id
                            else {}
                        ),
                        "request_id": getattr(http_request.state, "request_id", None),
                        "session_id": (payload.context or {}).get("session_id"),
                        "content_id": payload.content_id,
                        "model_version": "v1.0.0",
                        "ranking_model_version": serving_versions.get("ranking_model"),
                        **_ranking_release_lineage(serving_versions),
                        "as_of_ts": start_time,
                        "feature_definition_version": RANKING_LTR_FEATURE_DEFINITION_VERSION,
                        "user_feature_snapshot": _recommendation_item_payload(
                            user_features
                        ),
                        "feature_context": dict(payload.context or {}),
                        "context": _build_impression_context_snapshot(
                            payload.context,
                            content_id=payload.content_id,
                        ),
                        "candidate_count": len(cached),
                        "candidate_source_counts": {},
                        "ranked_source_counts": {},
                        "item_snapshot_scope": "returned_top_k",
                        "displayed_items": cached_displayed_items,
                    },
                )
                if not cache_tracking_durable:
                    cache_impression_id = None
            else:
                cache_impression_id = None
            _attach_profile_headers(response, profile)
            _log_recommendation_profile(runtime, payload, profile)
            return _recommendation_json_response(
                _recommendation_payload(
                    user_id=payload.user_id,
                    recommendations=cached,
                    metadata={
                        "total_candidates": len(cached),
                        "response_time_ms": int((time.time() - start_time) * 1000),
                        "model_version": "v1.0.0",
                        "cache_hit": True,
                        **(
                            {"impression_id": cache_impression_id}
                            if cache_impression_id
                            else {}
                        ),
                        "impression_tracking": (
                            "durable" if cache_impression_id else "unavailable"
                        ),
                        **_ranking_release_lineage(serving_versions),
                        "score_policy_version": SCORE_POLICY_VERSION,
                        "cache_freshness": "model_user_sequence_and_catalog_versioned",
                        "content_processed": payload.content_id is not None,
                        **(
                            {"profile": profile}
                            if runtime.config.monitoring_config.enable_profiling_logs
                            else {}
                        ),
                    },
                ),
                profile,
            )

        singleflight_key = f"{payload.user_id}:{cache_key}"
        (
            singleflight_future,
            owns_singleflight,
        ) = await _join_or_create_recommendation_singleflight(singleflight_key)
        if not owns_singleflight:
            stage_started = time.perf_counter()
            shared_result = await asyncio.shield(singleflight_future)
            profile["singleflight_joined"] = True
            profile["singleflight_wait_ms"] = round(
                (time.perf_counter() - stage_started) * 1000,
                2,
            )
            profile["serving_path"] = "singleflight_joined"
            profile["ranked_count"] = len(shared_result.get("recommendations", []))
            profile["candidate_count"] = shared_result.get("total_candidates", 0)
            profile["total_ms"] = round((time.perf_counter() - started_at) * 1000, 2)
            shared_recommendations = shared_result.get("recommendations", [])
            join_impression_id = None
            join_displayed_items: List[Dict[str, Any]] = []
            if runtime.config.recommendation_config.impression_logging_enabled:
                join_impression_id = uuid.uuid4().hex
                join_displayed_items = _build_displayed_item_snapshots(
                    shared_recommendations,
                    candidate_by_product={},
                    product_metadata_map={},
                    max_items=int(
                        runtime.config.recommendation_config.impression_max_items
                    ),
                    user_id=payload.user_id,
                    user_features=user_features,
                    observation_context=dict(payload.context or {}),
                    as_of_ts=start_time,
                    feature_definition_version=RANKING_LTR_FEATURE_DEFINITION_VERSION,
                )
            if kafka_manager and not await _is_request_disconnected(http_request):
                join_tracking_durable = await _stage_served_impression_event(
                    user_id=payload.user_id,
                    recommendations=_recommendation_product_ids(shared_recommendations),
                    response_time_ms=int((time.time() - start_time) * 1000),
                    request_id=getattr(http_request.state, "request_id", None),
                    metadata={
                        **(
                            {"impression_id": join_impression_id}
                            if join_impression_id
                            else {}
                        ),
                        "request_id": getattr(http_request.state, "request_id", None),
                        "session_id": (payload.context or {}).get("session_id"),
                        "content_id": payload.content_id,
                        "model_version": "v1.0.0",
                        "ranking_model_version": serving_versions.get("ranking_model"),
                        **_ranking_release_lineage(serving_versions),
                        "as_of_ts": start_time,
                        "feature_definition_version": RANKING_LTR_FEATURE_DEFINITION_VERSION,
                        "user_feature_snapshot": _recommendation_item_payload(
                            user_features
                        ),
                        "feature_context": dict(payload.context or {}),
                        "context": _build_impression_context_snapshot(
                            payload.context,
                            content_id=payload.content_id,
                        ),
                        "candidate_count": shared_result.get(
                            "total_candidates",
                            len(shared_recommendations),
                        ),
                        "candidate_source_counts": {},
                        "ranked_source_counts": {},
                        "item_snapshot_scope": "returned_top_k",
                        "displayed_items": join_displayed_items,
                    },
                )
                if not join_tracking_durable:
                    join_impression_id = None
            else:
                join_impression_id = None
            _attach_profile_headers(response, profile)
            _log_recommendation_profile(runtime, payload, profile)
            return _recommendation_json_response(
                _recommendation_payload(
                    user_id=payload.user_id,
                    recommendations=shared_recommendations,
                    metadata={
                        "total_candidates": shared_result.get("total_candidates", 0),
                        "response_time_ms": int((time.time() - start_time) * 1000),
                        "model_version": "v1.0.0",
                        "cache_hit": False,
                        "cache_freshness": "model_user_sequence_and_catalog_versioned",
                        "singleflight_joined": True,
                        **(
                            {"impression_id": join_impression_id}
                            if join_impression_id
                            else {}
                        ),
                        "impression_tracking": (
                            "durable" if join_impression_id else "unavailable"
                        ),
                        **_ranking_release_lineage(serving_versions),
                        "score_policy_version": SCORE_POLICY_VERSION,
                        "content_processed": shared_result.get(
                            "content_processed",
                            payload.content_id is not None,
                        ),
                        **({"fallback": True} if shared_result.get("fallback") else {}),
                        **(
                            {"fallback_reason": shared_result["fallback_reason"]}
                            if shared_result.get("fallback_reason")
                            else {}
                        ),
                        **(
                            {"profile": profile}
                            if runtime.config.monitoring_config.enable_profiling_logs
                            else {}
                        ),
                    },
                ),
                profile,
            )

        k_per_source = min(payload.k * 10, 500)
        candidate_cache_key = feature_store.generate_context_hash(
            {
                **_build_candidate_cache_context(payload, k_per_source),
                **freshness_context,
            }
        )
        candidate_cache_task = asyncio.create_task(
            _timed_awaitable(
                _bounded_hot_path_read(
                    runtime,
                    "candidate_cache",
                    feature_store.get_cached_candidate_products(
                        payload.user_id,
                        candidate_cache_key,
                    ),
                    None,
                )
            ),
            name="recommendation-candidate-cache",
        )

        (
            candidates,
            profile["candidate_cache_lookup_ms"],
        ) = await _await_candidate_cache_race(runtime, candidate_cache_task)
        candidate_profile = {
            "path": "candidate_cache",
            "candidate_count": len(candidates or []),
        }
        if candidates is not None:
            profile["candidate_cache_hit"] = True
            profile["serving_path"] = "candidate_cache_then_rank"
        else:
            stage_started = time.perf_counter()
            (
                candidates,
                candidate_profile,
            ) = await recommendation_engine.generate_candidates(
                user_id=payload.user_id,
                content_features=content_features,
                context=payload.context,
                k_per_source=k_per_source,
                include_profile=True,
                user_features=user_features,
                user_interactions=_candidate_generation_interaction_hint(
                    recommendation_engine,
                    user_features,
                    user_sequence_token,
                ),
            )
            profile["candidate_generation_ms"] = round(
                (time.perf_counter() - stage_started) * 1000, 2
            )
            stage_started = time.perf_counter()
            if content_cache_writes_allowed and not await _is_request_disconnected(
                http_request
            ):
                _schedule_best_effort_task(
                    "cache_candidate_products",
                    feature_store.cache_candidate_products(
                        payload.user_id,
                        candidate_cache_key,
                        candidates,
                        user_features=user_features,
                    ),
                    timeout_seconds=runtime.config.cache_config.background_write_timeout_ms
                    / 1000.0,
                )
            profile["candidate_cache_write_ms"] = round(
                (time.perf_counter() - stage_started) * 1000, 2
            )
        profile["candidate_count"] = len(candidates)
        profile["candidate_profile"] = candidate_profile

        if not candidates:
            profile["total_ms"] = round((time.perf_counter() - started_at) * 1000, 2)
            _attach_profile_headers(response, profile)
            _log_recommendation_profile(runtime, payload, profile)
            await _resolve_recommendation_singleflight(
                singleflight_key,
                singleflight_future if owns_singleflight else None,
                result=_build_singleflight_result(
                    [],
                    total_candidates=0,
                    content_processed=payload.content_id is not None,
                    fallback=True,
                    fallback_reason="no_candidates",
                ),
            )
            return _recommendation_json_response(
                _recommendation_payload(
                    user_id=payload.user_id,
                    recommendations=[],
                    metadata={
                        "total_candidates": 0,
                        "response_time_ms": int((time.time() - start_time) * 1000),
                        "fallback_reason": "no_candidates",
                        "cache_hit": False,
                        **(
                            {"profile": profile}
                            if runtime.config.monitoring_config.enable_profiling_logs
                            else {}
                        ),
                    },
                ),
                profile,
            )

        stage_started = time.perf_counter()
        product_ids = [candidate.product_id for candidate in candidates]
        product_metadata_map = await _bounded_hot_path_read(
            runtime,
            "product_metadata_batch",
            feature_store.get_product_metadata_batch(product_ids),
            {},
        )
        missing_product_ids = [
            product_id
            for product_id in product_ids
            if product_id not in product_metadata_map
        ]
        if missing_product_ids:
            fetched_metadata = await vector_search.get_product_metadata_batch(
                missing_product_ids
            )
            if fetched_metadata:
                feature_store.prime_product_metadata_memory_cache(fetched_metadata)
                _schedule_best_effort_task(
                    "store_product_metadata_batch",
                    feature_store.store_product_metadata_batch(fetched_metadata),
                    timeout_seconds=runtime.config.cache_config.background_write_timeout_ms
                    / 1000.0,
                )
                product_metadata_map.update(fetched_metadata)
            profile["metadata_cache_miss_count"] = len(missing_product_ids) - len(
                fetched_metadata
            )
        profile["metadata_lookup_ms"] = round(
            (time.perf_counter() - stage_started) * 1000, 2
        )
        ranked_candidate_count = len(candidates)
        profile[
            "candidate_source_counts_before_filter"
        ] = _count_candidate_source_tokens(candidates)
        candidates = _filter_recommendable_candidates(candidates, product_metadata_map)
        candidate_source_by_product = {
            candidate.product_id: candidate.source for candidate in candidates
        }
        candidate_by_product = {
            candidate.product_id: candidate for candidate in candidates
        }
        profile["candidate_source_counts"] = _count_candidate_source_tokens(candidates)
        profile["candidate_count_before_eligibility_filter"] = ranked_candidate_count
        profile["candidate_count"] = len(candidates)
        profile["filtered_unavailable_candidates"] = ranked_candidate_count - len(
            candidates
        )

        if not candidates:
            profile["total_ms"] = round((time.perf_counter() - started_at) * 1000, 2)
            _attach_profile_headers(response, profile)
            _log_recommendation_profile(runtime, payload, profile)
            await _resolve_recommendation_singleflight(
                singleflight_key,
                singleflight_future if owns_singleflight else None,
                result=_build_singleflight_result(
                    [],
                    total_candidates=ranked_candidate_count,
                    content_processed=payload.content_id is not None,
                    fallback=True,
                    fallback_reason="no_eligible_candidates",
                ),
            )
            return _recommendation_json_response(
                _recommendation_payload(
                    user_id=payload.user_id,
                    recommendations=[],
                    metadata={
                        "total_candidates": ranked_candidate_count,
                        "response_time_ms": int((time.time() - start_time) * 1000),
                        "fallback_reason": "no_eligible_candidates",
                        "cache_hit": False,
                        **(
                            {"profile": profile}
                            if runtime.config.monitoring_config.enable_profiling_logs
                            else {}
                        ),
                    },
                ),
                profile,
            )

        slate_diversity_enabled = _is_mmr_slate_diversity_enabled(
            runtime.config.recommendation_config
        )
        ranker_k = payload.k
        if slate_diversity_enabled:
            ranker_k = _calculate_mmr_rerank_pool_size(
                requested_k=payload.k,
                candidate_count=len(candidates),
                recommendation_config=runtime.config.recommendation_config,
            )

        if await _is_request_disconnected(http_request):
            raise HTTPException(status_code=499, detail="Client disconnected")

        ranking_context = {
            **dict(payload.context or {}),
            "_feature_as_of_ts": start_time,
        }
        artifact_reference = (
            content_artifact_reference(content_features)
            if content_features is not None
            else None
        )
        if artifact_reference is not None:
            ranking_context["content_feature_ref"] = artifact_reference
        if din_sequences is not None:
            ranking_context[DIN_SEQUENCE_CONTEXT_KEY] = din_sequences.to_dict()
        if _is_realtime_window_features_enabled(runtime):
            stage_started = time.perf_counter()
            ranking_context = await _attach_realtime_window_features(
                ranking_context,
                payload.user_id,
                candidates,
                product_metadata_map,
            )
            profile["realtime_window_features_ms"] = round(
                (time.perf_counter() - stage_started) * 1000,
                2,
            )
        if _is_ranking_history_embeddings_enabled(runtime):
            stage_started = time.perf_counter()
            ranking_context, history_profile = await _attach_ranking_history_embeddings(
                runtime,
                ranking_context,
                payload.user_id,
                candidates,
                serving_versions,
            )
            profile["history_embeddings_ms"] = round(
                (time.perf_counter() - stage_started) * 1000,
                2,
            )
            profile.update(history_profile)

        stage_started = time.perf_counter()
        ranked_recommendations, ranking_profile = await _rank_candidates_with_din_guard(
            din_history_failed=din_history_failed,
            candidates=candidates,
            user_features=user_features,
            context=ranking_context,
            product_metadata_map=product_metadata_map,
            k=ranker_k,
            http_request=http_request,
            content_features=content_features,
        )
        profile["ranking_ms"] = round((time.perf_counter() - stage_started) * 1000, 2)
        profile["ranking_profile"] = ranking_profile
        profile["slate_diversity_pool_size"] = len(ranked_recommendations)
        # Captured before MMR trims the pool so rejected snapshots can reuse
        # scores the ranker already produced (no extra ranking call).
        ranker_pool_scores = (
            _ranker_scores_by_product(ranked_recommendations)
            if runtime.config.recommendation_config.impression_logging_enabled
            else {}
        )

        if slate_diversity_enabled:
            stage_started = time.perf_counter()
            ranked_recommendations = select_mmr_recommendations(
                ranked_recommendations,
                k=payload.k,
                embedding_lookup=vector_search.get_product_embedding,
                lambda_weight=runtime.config.recommendation_config.mmr_lambda,
            )
            profile["slate_diversity_ms"] = round(
                (time.perf_counter() - stage_started) * 1000,
                2,
            )
        profile["ranked_count"] = len(ranked_recommendations)
        profile["slate_diversity_selected_count"] = len(ranked_recommendations)
        ranked_source_counts = _count_ranked_source_tokens(
            ranked_recommendations,
            candidate_source_by_product,
        )
        profile["ranked_source_counts"] = ranked_source_counts
        profile["ranked_sasrec_count"] = ranked_source_counts.get("sasrec", 0)
        response_time = time.time() - start_time
        ranked_recommendation_payloads = [
            recommendation.dict() for recommendation in ranked_recommendations
        ]
        impression_id = None
        displayed_items: List[Dict[str, Any]] = []
        rejected_candidate_items: List[Dict[str, Any]] = []
        if runtime.config.recommendation_config.impression_logging_enabled:
            impression_id = uuid.uuid4().hex
            displayed_items = _build_displayed_item_snapshots(
                ranked_recommendations,
                candidate_by_product=candidate_by_product,
                product_metadata_map=product_metadata_map,
                max_items=int(
                    runtime.config.recommendation_config.impression_max_items
                ),
                user_id=payload.user_id,
                user_features=user_features,
                observation_context=ranking_context,
                as_of_ts=start_time,
                feature_definition_version=RANKING_LTR_FEATURE_DEFINITION_VERSION,
            )
            ranked_recommendation_payloads = _attach_displayed_item_snapshot_metadata(
                ranked_recommendation_payloads,
                displayed_items,
            )
            rejected_candidate_items = _build_rejected_candidate_snapshots(
                candidates,
                ranked_recommendations,
                product_metadata_map=product_metadata_map,
                max_items=int(
                    runtime.config.recommendation_config.ranker_rejected_logging_max_items
                ),
                ranker_scores_by_product=ranker_pool_scores,
            )

        stage_started = time.perf_counter()
        client_connected = not await _is_request_disconnected(http_request)
        # A ranking without the multimodal context it should have had is not
        # cached: the next request may have the context.
        if (
            client_connected
            and content_cache_writes_allowed
            and not (ranking_profile or {}).get("temporal_multimodal_skipped")
        ):
            _schedule_best_effort_task(
                "cache_recommendations",
                feature_store.cache_recommendations(
                    payload.user_id,
                    cache_key,
                    ranked_recommendation_payloads,
                    user_features=user_features,
                ),
                timeout_seconds=runtime.config.cache_config.background_write_timeout_ms
                / 1000.0,
            )
        profile["cache_write_ms"] = round(
            (time.perf_counter() - stage_started) * 1000, 2
        )

        stage_started = time.perf_counter()
        if client_connected:
            _schedule_best_effort_task(
                "log_recommendation_request",
                feature_store.log_recommendation_request(
                    payload.user_id,
                    len(ranked_recommendations),
                    response_time,
                ),
                timeout_seconds=runtime.config.cache_config.background_write_timeout_ms
                / 1000.0,
            )
        profile["analytics_log_ms"] = round(
            (time.perf_counter() - stage_started) * 1000, 2
        )

        if kafka_manager and client_connected:
            stage_started = time.perf_counter()
            tracking_durable = await _stage_served_impression_event(
                user_id=payload.user_id,
                recommendations=[item.product_id for item in ranked_recommendations],
                response_time_ms=int(response_time * 1000),
                request_id=getattr(http_request.state, "request_id", None),
                metadata={
                    **({"impression_id": impression_id} if impression_id else {}),
                    "request_id": getattr(http_request.state, "request_id", None),
                    "session_id": (payload.context or {}).get("session_id"),
                    "content_id": payload.content_id,
                    "model_version": "v1.0.0",
                    "ranking_model_version": serving_versions.get("ranking_model"),
                    **_ranking_release_lineage(serving_versions),
                    "as_of_ts": start_time,
                    "feature_definition_version": RANKING_LTR_FEATURE_DEFINITION_VERSION,
                    "user_feature_snapshot": _recommendation_item_payload(
                        user_features
                    ),
                    "feature_context": ranking_context,
                    "context": _build_impression_context_snapshot(
                        payload.context,
                        content_id=payload.content_id,
                    ),
                    "candidate_count": len(candidates),
                    "candidate_source_counts": profile.get(
                        "candidate_source_counts", {}
                    ),
                    "ranked_source_counts": profile.get("ranked_source_counts", {}),
                    "item_snapshot_scope": "returned_top_k",
                    "displayed_items": displayed_items,
                    "rejected_candidate_items": rejected_candidate_items,
                },
            )
            if not tracking_durable:
                impression_id = None
            profile["kafka_schedule_ms"] = round(
                (time.perf_counter() - stage_started) * 1000, 2
            )
        else:
            impression_id = None

        profile["total_ms"] = round((time.perf_counter() - started_at) * 1000, 2)
        _attach_profile_headers(response, profile)
        _log_recommendation_profile(runtime, payload, profile)
        await _resolve_recommendation_singleflight(
            singleflight_key,
            singleflight_future if owns_singleflight else None,
            result=_build_singleflight_result(
                ranked_recommendation_payloads,
                total_candidates=len(candidates),
                content_processed=payload.content_id is not None,
            ),
        )

        return _recommendation_json_response(
            _recommendation_payload(
                user_id=payload.user_id,
                recommendations=ranked_recommendation_payloads,
                metadata={
                    "total_candidates": len(candidates),
                    "response_time_ms": int(response_time * 1000),
                    "model_version": "v1.0.0",
                    **({"impression_id": impression_id} if impression_id else {}),
                    "impression_tracking": (
                        "durable" if impression_id else "unavailable"
                    ),
                    **_ranking_release_lineage(serving_versions),
                    "score_policy_version": SCORE_POLICY_VERSION,
                    "cache_freshness": "model_user_sequence_and_catalog_versioned",
                    "cache_hit": False,
                    "content_processed": payload.content_id is not None,
                    **(
                        {"profile": profile}
                        if runtime.config.monitoring_config.enable_profiling_logs
                        else {}
                    ),
                },
            ),
            profile,
        )

    except asyncio.CancelledError as exc:
        await _resolve_recommendation_singleflight(
            singleflight_key,
            singleflight_future if owns_singleflight else None,
            exception=exc,
        )
        raise
    except HTTPException as exc:
        await _resolve_recommendation_singleflight(
            singleflight_key,
            singleflight_future if owns_singleflight else None,
            exception=exc,
        )
        profile["error"] = str(exc.detail)
        profile["total_ms"] = round((time.perf_counter() - started_at) * 1000, 2)
        _attach_profile_headers(response, profile)
        _log_recommendation_profile(runtime, payload, profile, level="error")
        raise
    except Exception as exc:
        logger.error(f"Recommendation request failed: {exc}")
        logger.error(traceback.format_exc())
        profile["error"] = str(exc)
        profile["total_ms"] = round((time.perf_counter() - started_at) * 1000, 2)
        _attach_profile_headers(response, profile)
        _log_recommendation_profile(runtime, payload, profile, level="error")
        try:
            trending_recommendations = (
                await recommendation_engine.get_trending_recommendations(payload.k)
            )
            trending_payloads = [
                _recommendation_item_payload(item) for item in trending_recommendations
            ]
            await _resolve_recommendation_singleflight(
                singleflight_key,
                singleflight_future if owns_singleflight else None,
                result=_build_singleflight_result(
                    trending_payloads,
                    total_candidates=len(trending_recommendations),
                    content_processed=payload.content_id is not None,
                    fallback=True,
                    fallback_reason="serving_error",
                ),
            )
            return _recommendation_json_response(
                _recommendation_payload(
                    user_id=payload.user_id,
                    recommendations=trending_payloads,
                    metadata={
                        "total_candidates": len(trending_recommendations),
                        "response_time_ms": int((time.time() - start_time) * 1000),
                        "fallback": True,
                        "fallback_reason": "serving_error",
                        **(
                            {"profile": profile}
                            if runtime.config.monitoring_config.enable_profiling_logs
                            else {}
                        ),
                    },
                ),
                profile,
            )
        except Exception as fallback_exc:
            await _resolve_recommendation_singleflight(
                singleflight_key,
                singleflight_future if owns_singleflight else None,
                exception=fallback_exc,
            )
            raise HTTPException(
                status_code=503,
                detail="Recommendation service unavailable",
            ) from fallback_exc


def _profile_headers(profile: dict) -> Dict[str, str]:
    return {
        "X-Service-Process-Pid": str(profile["process_id"]),
        "X-Worker-Active-Requests": str(profile["worker_active_requests_at_entry"]),
        "X-Worker-Handled-Requests": str(profile["worker_handled_requests"]),
        "X-Handler-Queue-Ms": str(profile["handler_queue_ms"]),
        "X-Recommendation-Total-Ms": str(profile["total_ms"]),
        "X-Torch-Num-Threads": str(profile["torch_num_threads"]),
        "X-Torch-Num-Interop-Threads": str(profile["torch_num_interop_threads"]),
    }


def _attach_profile_headers(response: Response, profile: dict) -> None:
    for name, value in _profile_headers(profile).items():
        response.headers[name] = value


def _recommendation_payload(
    *,
    user_id: str,
    recommendations: List[Any],
    metadata: Dict[str, Any],
) -> Dict[str, Any]:
    return {
        "user_id": user_id,
        "recommendations": [
            _recommendation_item_payload(item) for item in recommendations
        ],
        "metadata": metadata,
    }


def _recommendation_item_payload(item: Any) -> Dict[str, Any]:
    if isinstance(item, dict):
        return item
    # Pydantic serialization recursively converts nested models such as the
    # candidate's per-source retrieval signals; __dict__ is only shallow.
    if hasattr(item, "dict"):
        return item.dict()
    raw = getattr(item, "__dict__", None)
    if isinstance(raw, dict):
        return dict(raw)
    return dict(item)


def _normalize_json_object_keys(value: Any, *, path: str = "$") -> Any:
    """Convert nested mapping keys to JSON strings without hiding collisions."""
    if isinstance(value, Mapping):
        normalized: Dict[str, Any] = {}
        for raw_key, nested_value in value.items():
            # orjson only accepts exact str keys. Subclasses such as numpy.str_
            # or (str, Enum) pass isinstance() but are rejected, so take their
            # underlying str value; str() would give "Cls.MEMBER" for enums.
            if type(raw_key) is str:
                key = raw_key
            elif isinstance(raw_key, str):
                key = str.__str__(raw_key)
            else:
                key = str(raw_key)
            if key in normalized:
                raise ValueError(f"JSON object key collision at {path}.{key}")
            normalized[key] = _normalize_json_object_keys(
                nested_value,
                path=f"{path}.{key}",
            )
        return normalized
    if isinstance(value, (list, tuple)):
        return [
            _normalize_json_object_keys(item, path=f"{path}[{index}]")
            for index, item in enumerate(value)
        ]
    return value


def _recommendation_json_response(payload: Dict[str, Any], profile: dict) -> Response:
    return Response(
        content=json_dumps(payload),
        media_type="application/json",
        headers=_profile_headers(profile),
    )


async def _rank_candidates_with_din_guard(
    *,
    din_history_failed: bool,
    candidates: List[CandidateProduct],
    user_features: UserFeatures,
    context: Dict[str, Any],
    product_metadata_map: Dict[str, Dict[str, Any]],
    k: int,
    http_request: Request,
    content_features: Optional[ContentFeatures] = None,
) -> Tuple[List[ProductRecommendation], Dict[str, Any]]:
    if din_history_failed:
        recommendations = _combined_score_fallback_recommendations(
            candidates, product_metadata_map, k
        )
        return recommendations, {
            "path": "fallback_din_history_unavailable",
            "ranked_count": len(recommendations),
        }
    return await _rank_candidates_for_request(
        candidates=candidates,
        user_features=user_features,
        context=context,
        product_metadata_map=product_metadata_map,
        k=k,
        http_request=http_request,
        content_features=content_features,
    )


async def _rank_candidates_for_request(
    *,
    candidates: List[CandidateProduct],
    user_features: UserFeatures,
    context: Dict[str, Any],
    product_metadata_map: Dict[str, Dict[str, Any]],
    k: int,
    http_request: Request,
    content_features: Optional[ContentFeatures] = None,
) -> Tuple[List[ProductRecommendation], Dict[str, Any]]:
    """Rank with the trimodal context when enabled.

    The profile carries ``temporal_multimodal_skipped`` (the reason) when the
    content's context was unavailable, so the result is not cached.
    """
    runtime = app.state.runtime
    deadline_unix_seconds = _ranking_deadline_unix_seconds(runtime)
    serving_context = dict(context)
    skipped_reason = None
    if content_features is not None and getattr(
        runtime.config.ranking_config, "trimodal_enabled", False
    ):
        packed_context, skipped_reason = await _ranking_multimodal_context(
            runtime, content_features
        )
        if packed_context is not None:
            serving_context["temporal_multimodal"] = packed_context
            runtime.observability.record_trimodal_payload_bytes(
                len(json_dumps(packed_context))
            )
    recommendations, ranking_profile = await _rank_with_serving_context(
        candidates=candidates,
        user_features=user_features,
        serving_context=serving_context,
        product_metadata_map=product_metadata_map,
        k=k,
        http_request=http_request,
        deadline_unix_seconds=deadline_unix_seconds,
    )
    if skipped_reason is not None:
        ranking_profile = {
            **dict(ranking_profile or {}),
            "temporal_multimodal_skipped": skipped_reason,
        }
    return recommendations, ranking_profile


async def _rank_with_serving_context(
    *,
    candidates: List[CandidateProduct],
    user_features: UserFeatures,
    serving_context: Dict[str, Any],
    product_metadata_map: Dict[str, Dict[str, Any]],
    k: int,
    http_request: Request,
    deadline_unix_seconds: Optional[float],
) -> Tuple[List[ProductRecommendation], Dict[str, Any]]:
    runtime = app.state.runtime
    if ranking_coordinator_client_pool:
        try:
            return await _rank_candidates_coordinator(
                candidates=candidates,
                user_features=user_features,
                context=serving_context,
                product_metadata_map=product_metadata_map,
                k=k,
                http_request=http_request,
                deadline_unix_seconds=deadline_unix_seconds,
            )
        except (RankingCoordinatorError, ValueError, HTTPException) as exc:
            if (
                not runtime.config.service_topology_config.ranking_service_fallback_enabled
                or ranking_batcher is None
            ):
                if isinstance(exc, HTTPException):
                    raise
                raise HTTPException(
                    status_code=503,
                    detail="Ranking service unavailable",
                ) from exc
            logger.warning(
                "coordinator_ranking_failed_local_same_model_fallback: %s",
                exc,
            )

    if ranking_client_pool:
        try:
            return await _rank_candidates_remote(
                candidates=candidates,
                user_features=user_features,
                context=serving_context,
                product_metadata_map=product_metadata_map,
                k=k,
                http_request=http_request,
                deadline_unix_seconds=deadline_unix_seconds,
            )
        except (httpx.HTTPError, ValueError, HTTPException) as exc:
            if (
                not runtime.config.service_topology_config.ranking_service_fallback_enabled
                or ranking_batcher is None
            ):
                if isinstance(exc, HTTPException):
                    raise
                raise HTTPException(
                    status_code=503,
                    detail="Ranking service unavailable",
                ) from exc
            logger.warning("remote_ranking_failed_local_same_model_fallback: %s", exc)

    if ranking_batcher is None:
        raise HTTPException(status_code=503, detail="Ranking service unavailable")
    try:
        return await ranking_batcher.rank_candidates(
            candidates=candidates,
            user_features=user_features,
            context=serving_context,
            product_metadata_map=product_metadata_map,
            k=k,
            include_profile=True,
            deadline_unix_seconds=deadline_unix_seconds,
        )
    except RankingOverloadedError as exc:
        raise HTTPException(
            status_code=429,
            detail={"detail": "ranking_overloaded", "retry_after_seconds": 1},
            headers={"Retry-After": "1"},
        ) from exc
    except (RankingQueueFullError, RankingQueueTimeoutError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except RankingModelNotReadyError as exc:
        raise HTTPException(status_code=503, detail="ranking_model_not_ready") from exc


async def _attach_realtime_window_features(
    context: Dict[str, Any],
    user_id: str,
    candidates: List[CandidateProduct],
    product_metadata_map: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """Attach Flink realtime window features to the ranking context."""
    if feature_store is None:
        return context

    entities: Set[Tuple[str, str]] = {("user", user_id)}
    for candidate in candidates:
        product_id = getattr(candidate, "product_id", None)
        if product_id:
            entities.add(("product", str(product_id)))
            category = (product_metadata_map.get(str(product_id)) or {}).get("category")
            if category:
                entities.add(("category", str(category)))

    feature_map = await _bounded_hot_path_read(
        app.state.runtime,
        "realtime_window_features",
        feature_store.get_realtime_window_features_batch(entities),
        {},
    )
    if not feature_map:
        return context

    serialized = {
        entity_key: {window: features.dict() for window, features in windows.items()}
        for entity_key, windows in feature_map.items()
    }
    return {
        **(context or {}),
        "_realtime_window_features": serialized,
    }


async def _attach_ranking_history_embeddings(
    runtime: Any,
    context: Optional[Dict[str, Any]],
    user_id: str,
    candidates: List[CandidateProduct],
    serving_versions: Dict[str, Any],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Attach compact last-N history embedding context for the ranker."""
    base_context = dict(context or {})
    if feature_store is None:
        return base_context, {"history_embeddings_status": "feature_store_unavailable"}

    history_config = ranking_history_config_from_settings(runtime.config.ranking_config)
    sequence_limit = max(
        200,
        history_config.click_last_n
        + history_config.cart_last_n
        + history_config.purchase_last_n,
    )
    sequence = await _bounded_hot_path_read(
        runtime,
        "ranking_history_sequence",
        feature_store.get_user_sequence(user_id, limit=sequence_limit),
        [],
    )
    candidate_ids = [str(candidate.product_id) for candidate in candidates]
    history_context = build_ranking_history_context(
        sequence or [],
        _ranking_history_item_embedding_map(),
        config=history_config,
        candidate_product_ids=candidate_ids,
        current_time=time.time(),
        two_tower_model_version=serving_versions.get("two_tower_model"),
    )
    return {
        **base_context,
        RANKING_HISTORY_CONTEXT_KEY: history_context,
    }, {
        "history_embeddings_status": "attached",
        **history_context_profile(history_context),
    }


async def _rank_candidates_remote(
    *,
    candidates: List[CandidateProduct],
    user_features: UserFeatures,
    context: Dict[str, Any],
    product_metadata_map: Dict[str, Dict[str, Any]],
    k: int,
    http_request: Request,
    deadline_unix_seconds: float,
) -> Tuple[List[ProductRecommendation], Dict[str, Any]]:
    runtime = app.state.runtime
    headers = {"Content-Type": "application/json"}
    request_id_header = runtime.config.monitoring_config.request_id_header
    request_id = getattr(http_request.state, "request_id", None)
    if request_id:
        headers[request_id_header] = request_id
    internal_header = runtime.config.security_config.internal_service_header
    internal_key = runtime.config.security_config.internal_service_key
    if internal_key:
        headers[internal_header] = internal_key
    inject_http_headers(headers)

    runtime.observability.inc_upstream_inflight("ranking-service")
    try:
        upstream = await ranking_client_pool.post(
            "/internal/rank",
            content=_ranking_request_body(
                candidates=candidates,
                user_features=user_features,
                context=context,
                product_metadata_map=product_metadata_map,
                k=k,
                request_id=request_id,
                deadline_unix_seconds=deadline_unix_seconds,
            ),
            headers=headers,
        )
        runtime.observability.record_upstream_request(
            "ranking-service", upstream.status_code
        )
    except httpx.HTTPError:
        runtime.observability.record_upstream_request("ranking-service", "error")
        raise
    finally:
        runtime.observability.dec_upstream_inflight("ranking-service")

    if upstream.status_code >= 500:
        raise HTTPException(status_code=503, detail="Ranking service unavailable")
    if upstream.status_code == 429:
        try:
            detail = upstream.json()
        except Exception:
            detail = {"detail": "ranking_overloaded", "retry_after_seconds": 1}
        raise HTTPException(
            status_code=429,
            detail=detail,
            headers={"Retry-After": upstream.headers.get("retry-after", "1")},
        )
    if upstream.status_code >= 400:
        raise HTTPException(status_code=upstream.status_code, detail=upstream.text)

    payload = upstream.json()
    recommendations = [
        ProductRecommendation.construct(**item)
        for item in payload.get("recommendations", [])
    ]
    profile = payload.get("profile") or {}
    profile["path"] = f"remote_{profile.get('path', 'ranking')}"
    return recommendations, profile


async def _rank_candidates_coordinator(
    *,
    candidates: List[CandidateProduct],
    user_features: UserFeatures,
    context: Dict[str, Any],
    product_metadata_map: Dict[str, Dict[str, Any]],
    k: int,
    http_request: Request,
    deadline_unix_seconds: float,
) -> Tuple[List[ProductRecommendation], Dict[str, Any]]:
    runtime = app.state.runtime
    request_id = getattr(http_request.state, "request_id", None)
    body = _ranking_request_body(
        candidates=candidates,
        user_features=user_features,
        context=context,
        product_metadata_map=product_metadata_map,
        k=k,
        request_id=request_id,
        deadline_unix_seconds=deadline_unix_seconds,
    )
    runtime.observability.inc_upstream_inflight("ranking-coordinator")
    try:
        upstream = await ranking_coordinator_client_pool.rank(body)
        runtime.observability.record_upstream_request(
            "ranking-coordinator",
            upstream.status_code,
        )
    except RankingCoordinatorError:
        runtime.observability.record_upstream_request("ranking-coordinator", "error")
        raise
    finally:
        runtime.observability.dec_upstream_inflight("ranking-coordinator")

    if upstream.status_code >= 500:
        raise HTTPException(status_code=503, detail="Ranking service unavailable")
    if upstream.status_code == 429:
        try:
            detail = json_loads(upstream.body)
        except Exception:
            detail = {"detail": "ranking_overloaded", "retry_after_seconds": 1}
        raise HTTPException(
            status_code=429,
            detail=detail,
            headers={"Retry-After": "1"},
        )
    if upstream.status_code >= 400:
        raise HTTPException(
            status_code=upstream.status_code,
            detail=upstream.body.decode("utf-8", errors="replace"),
        )

    payload = json_loads(upstream.body)
    recommendations = [
        ProductRecommendation.construct(**item)
        for item in payload.get("recommendations", [])
    ]
    profile = payload.get("profile") or {}
    profile["path"] = f"coordinator_{profile.get('path', 'ranking')}"
    return recommendations, profile


def _ranking_request_body(
    *,
    candidates: List[CandidateProduct],
    user_features: UserFeatures,
    context: Dict[str, Any],
    product_metadata_map: Dict[str, Dict[str, Any]],
    k: int,
    request_id: Optional[str],
    deadline_unix_seconds: Optional[float] = None,
) -> bytes:
    context = dict(context)
    multimodal_context = context.pop("temporal_multimodal", None)
    payload = {
        "payload_version": 4 if multimodal_context else 1,
        "request_id": request_id,
        "candidates": [
            _recommendation_item_payload(candidate) for candidate in candidates
        ],
        "user_features": _recommendation_item_payload(user_features),
        "context": context,
        "product_metadata_map": product_metadata_map,
        "k": k,
    }
    if multimodal_context:
        payload["multimodal_context"] = multimodal_context
    if deadline_unix_seconds is not None:
        payload["deadline_unix_seconds"] = float(deadline_unix_seconds)
    return json_dumps(_normalize_json_object_keys(payload))


def _ranking_deadline_unix_seconds(runtime) -> float:
    topology = getattr(
        getattr(runtime, "config", None), "service_topology_config", None
    )
    request_timeout = getattr(
        topology,
        "ranking_coordinator_request_timeout_seconds",
        1.0,
    )
    return time.time() + max(0.05, float(request_timeout) - 0.1)


async def _probe_ranking_service_ready(runtime) -> Dict[str, Any]:
    headers = {}
    internal_header = runtime.config.security_config.internal_service_header
    internal_key = runtime.config.security_config.internal_service_key
    if internal_key:
        headers[internal_header] = internal_key
    inject_http_headers(headers)
    started_at = time.perf_counter()
    try:
        upstream = await ranking_client_pool.get("/readyz", headers=headers)
        if upstream.status_code != 200:
            return {
                "status": "unhealthy",
                "response_time_ms": round((time.perf_counter() - started_at) * 1000, 2),
                "error": f"ranking-service returned {upstream.status_code}",
            }
        return {
            "status": "healthy",
            "response_time_ms": round((time.perf_counter() - started_at) * 1000, 2),
            "error": None,
        }
    except Exception as exc:
        return {
            "status": "unhealthy",
            "response_time_ms": round((time.perf_counter() - started_at) * 1000, 2),
            "error": str(exc),
        }


async def _timed_awaitable(awaitable):
    started_at = time.perf_counter()
    result = await awaitable
    return result, round((time.perf_counter() - started_at) * 1000, 2)


async def _await_candidate_cache_race(
    runtime,
    candidate_cache_task: asyncio.Task,
) -> Tuple[Optional[List[CandidateProduct]], float]:
    timeout_seconds = (
        getattr(runtime.config.cache_config, "candidate_cache_race_timeout_ms", 5.0)
        / 1000.0
    )
    started_at = time.perf_counter()
    if timeout_seconds <= 0:
        return await candidate_cache_task
    try:
        return await asyncio.wait_for(candidate_cache_task, timeout=timeout_seconds)
    except asyncio.TimeoutError:
        _cancel_optional_task(candidate_cache_task)
        return None, round((time.perf_counter() - started_at) * 1000, 2)


async def _read_recommendation_cache(
    runtime, user_id: str, cache_key: str, *, skip: bool
):
    if skip:
        return None, 0.0
    task = asyncio.create_task(
        _timed_awaitable(
            _bounded_hot_path_read(
                runtime,
                "cached_recommendations",
                feature_store.get_cached_recommendations(user_id, cache_key),
                None,
            )
        ),
        name="recommendation-cache",
    )
    return await _await_recommendation_cache_race(runtime, task)


async def _await_recommendation_cache_race(
    runtime,
    recommendation_cache_task: asyncio.Task,
) -> Tuple[Optional[List[Dict[str, Any]]], float]:
    timeout_seconds = (
        getattr(
            runtime.config.cache_config, "recommendation_cache_race_timeout_ms", 5.0
        )
        / 1000.0
    )
    started_at = time.perf_counter()
    if timeout_seconds <= 0:
        return await recommendation_cache_task
    try:
        return await asyncio.wait_for(
            recommendation_cache_task, timeout=timeout_seconds
        )
    except asyncio.TimeoutError:
        _cancel_optional_task(recommendation_cache_task)
        return None, round((time.perf_counter() - started_at) * 1000, 2)


def _cancel_optional_task(task: Optional[asyncio.Task]) -> None:
    if task is not None and not task.done():
        task.cancel()


async def _is_request_disconnected(http_request: Request) -> bool:
    is_disconnected = getattr(http_request, "is_disconnected", None)
    if is_disconnected is None:
        return False
    return await is_disconnected()


async def _bounded_hot_path_read(runtime, operation_name: str, awaitable, fallback):
    timeout_seconds = runtime.config.cache_config.hot_path_read_timeout_ms / 1000.0
    if timeout_seconds <= 0:
        return await awaitable
    try:
        return await asyncio.wait_for(awaitable, timeout=timeout_seconds)
    except asyncio.TimeoutError:
        logger.warning("%s_hot_path_read_timed_out", operation_name)
        return fallback
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        logger.warning("%s_hot_path_read_failed: %s", operation_name, exc)
        return fallback


async def _read_content_features(content_id: str) -> Optional[ContentFeatures]:
    """Redis projection first; on a miss, the durable artifact via the rehydrator.

    Run under ``_bounded_hot_path_read``: when its timeout cancels this read, the
    shielded rehydration keeps running and repairs Redis for the next request.
    """
    features = await feature_store.get_content_features(content_id)
    if features is not None or content_feature_rehydrator is None:
        return features
    return await content_feature_rehydrator.load(content_id)


_HOT_PATH_READ_FAILED = object()


async def _ranking_multimodal_context(
    runtime, features: ContentFeatures
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """The packed multimodal context trimodal ranking sends, or why it has none.

    Full features are packed here. A serving view leaves the embeddings in
    its artifact, so its context comes from ``cfmm:``. Only a real miss (or
    an entry in another wire format) is rebuilt, by the rehydrator from the
    artifact, under the hot-path timeout; the rebuild keeps running past it
    for the next request. A read that timed out or failed is not a miss:
    rebuilding then would load the artifact on every request while Redis is
    slow. Without a context the request is ranked without one and counted.
    """
    if not features.heavy_fields_externalized:
        return pack_content_features(features), None
    if features.artifact_sha256 and feature_store is not None:
        cached = await _bounded_hot_path_read(
            runtime,
            "content_multimodal_context",
            feature_store.get_content_multimodal_context(
                features.content_id, features.artifact_sha256
            ),
            _HOT_PATH_READ_FAILED,
        )
        if cached is _HOT_PATH_READ_FAILED:
            return None, _record_trimodal_context_skipped(
                runtime, "multimodal_context_read_failed"
            )
        if is_current_multimodal_context(cached):
            return cached, None
        if content_feature_rehydrator is not None:
            rebuilt = await _bounded_hot_path_read(
                runtime,
                "content_multimodal_context_rebuild",
                content_feature_rehydrator.load_multimodal_context(features),
                None,
            )
            if rebuilt is not None:
                return rebuilt, None
    return None, _record_trimodal_context_skipped(
        runtime, "multimodal_context_missing"
    )


def _record_trimodal_context_skipped(runtime, reason: str) -> str:
    runtime.observability.record_trimodal_context_skipped(reason)
    return reason


def _build_content_feature_rehydrator(
    runtime, system_store: Optional[SystemStore]
) -> Optional[ContentFeatureRehydrator]:
    """Repairs online content projections after they expire.

    Content features are reloaded from Postgres when rehydration is on.
    Serving views' cfmm contexts are rebuilt from their artifacts whenever
    trimodal ranking is on, independently of that setting.
    """
    recommendation_config = runtime.config.recommendation_config
    rehydrate_features = bool(
        system_store is not None
        and recommendation_config.content_features_rehydrate_enabled
    )
    rebuild_contexts = bool(
        getattr(runtime.config.ranking_config, "trimodal_enabled", False)
    )
    if not rehydrate_features and not rebuild_contexts:
        return None
    return ContentFeatureRehydrator(
        feature_store=feature_store,
        system_store=system_store if rehydrate_features else None,
        max_concurrency=recommendation_config.content_features_rehydrate_max_concurrency,
        negative_ttl_seconds=(
            recommendation_config.content_features_rehydrate_negative_ttl_seconds
        ),
        observability=runtime.observability,
        multimodal_context_loader=(
            _rebuild_content_multimodal_context if rebuild_contexts else None
        ),
    )


async def _rebuild_content_multimodal_context(
    features: ContentFeatures,
) -> Optional[Dict[str, Any]]:
    """Rehydrator loader: a serving view's context from its artifact, cached."""
    if object_storage is None or feature_store is None:
        raise RuntimeError("object storage is not initialized")
    return await cache_content_multimodal_context(
        feature_store, features, object_storage=object_storage
    )


async def _read_din_sequences_strict(runtime, user_id: str, as_of_ts: float):
    timeout_seconds = runtime.config.cache_config.hot_path_read_timeout_ms / 1000.0
    awaitable = feature_store.get_din_behavior_sequences(
        user_id,
        as_of_ts=as_of_ts,
        last_n=runtime.config.ranking_config.din_sequence_last_n,
    )
    if timeout_seconds <= 0:
        return await awaitable
    return await asyncio.wait_for(awaitable, timeout=timeout_seconds)


def _combined_score_fallback_recommendations(
    candidates: List[CandidateProduct],
    product_metadata_map: Dict[str, Dict[str, Any]],
    k: int,
) -> List[ProductRecommendation]:
    ranked = sorted(
        candidates,
        key=lambda candidate: float(candidate.combined_score or 0.0),
        reverse=True,
    )[:k]
    recommendations = []
    for candidate in ranked:
        metadata = product_metadata_map.get(candidate.product_id) or {}
        combined_score = float(candidate.combined_score or 0.0)
        recommendations.append(
            ProductRecommendation(
                product_id=candidate.product_id,
                title=str(metadata.get("title") or f"Product {candidate.product_id}"),
                description=metadata.get("description"),
                price=float(metadata.get("price") or 0.0),
                currency=str(metadata.get("currency") or "USD"),
                image_url=metadata.get("image_url"),
                category=metadata.get("category"),
                brand=metadata.get("brand"),
                rating=metadata.get("rating"),
                confidence_score=max(0.0, min(1.0, combined_score)),
                ranking_score=combined_score,
                reason="DIN history unavailable; combined-score fallback",
                source=candidate.source,
                candidate_source=candidate.source,
                candidate_scores={"combined_score": combined_score},
            )
        )
    return recommendations


def _default_user_features(user_id: str) -> UserFeatures:
    return UserFeatures(
        user_id=user_id,
        total_interactions=0,
        avg_session_length=0.0,
        preferred_categories=[],
        price_sensitivity=0.5,
        click_through_rate=0.0,
        conversion_rate=0.0,
        last_active=time.time(),
        demographics={},
    )


def _serialized_size(value: Any) -> int:
    return len(
        orjson.dumps(
            value,
            default=str,
            option=orjson.OPT_SERIALIZE_NUMPY | orjson.OPT_NON_STR_KEYS,
        )
    )


def _bound_feature_context(
    context: Optional[Mapping[str, Any]], max_bytes: int
) -> Tuple[Dict[str, Any], List[str]]:
    """Fit the impression feature_context into ``max_bytes`` serialized bytes.

    Returns the bounded context and the keys that were dropped or reduced. The
    large reconstructable ranker inputs go first; if that is not enough every
    remaining value is cut with the impression-context bounds, and as a last
    resort only the scalar impression context keys survive.
    """
    bounded = dict(context or {})
    if _serialized_size(bounded) <= max_bytes:
        return bounded, []
    truncated: List[str] = []
    for key in _FEATURE_CONTEXT_TRUNCATION_ORDER:
        if key in bounded:
            bounded.pop(key)
            truncated.append(key)
            if _serialized_size(bounded) <= max_bytes:
                return bounded, truncated
    reduced: Dict[str, Any] = {}
    for key, value in bounded.items():
        bounded_value = _bounded_impression_context_value(value)
        if bounded_value is None and value is not None:
            truncated.append(str(key))
            continue
        if bounded_value != value:
            truncated.append(str(key))
        reduced[str(key)[:256]] = bounded_value
    if _serialized_size(reduced) <= max_bytes:
        return reduced, truncated
    snapshot = {
        key: value for key, value in reduced.items() if key in _IMPRESSION_CONTEXT_KEYS
    }
    truncated.extend(key for key in reduced if key not in snapshot)
    return snapshot, truncated


def _bounded_impression_metadata(metadata: Dict[str, Any]) -> Dict[str, Any]:
    if "feature_context" not in metadata:
        return metadata
    recommendation_config = getattr(
        getattr(app.state.runtime, "config", None), "recommendation_config", None
    )
    max_bytes = int(
        getattr(recommendation_config, "feature_context_max_bytes", 262144) or 262144
    )
    bounded, truncated = _bound_feature_context(metadata.get("feature_context"), max_bytes)
    if not truncated:
        return metadata
    return {
        **metadata,
        "feature_context": bounded,
        "feature_context_truncated": True,
        "feature_context_truncated_keys": sorted(set(truncated)),
    }


def _impression_outbox_timeout_seconds() -> float:
    recommendation_config = getattr(
        getattr(app.state.runtime, "config", None), "recommendation_config", None
    )
    timeout_ms = getattr(recommendation_config, "impression_outbox_timeout_ms", 100)
    return max(0.001, float(timeout_ms or 100) / 1000.0)


def _track_background_task(task: asyncio.Task) -> None:
    _background_tasks.add(task)
    task.add_done_callback(_background_tasks.discard)


_RETIRE_RETRY_DELAYS_SECONDS = (0.2, 0.5, 1.0)
# A late COMMIT stays unclaimable for the serving budget plus this margin. The
# retirer retries until the margin less _RETIRE_SAFETY_SECONDS has passed, so
# its attempts (each bounded by the hot-path statement timeout) normally finish
# before any replica's dispatcher may claim the row.
_IMPRESSION_PUBLISH_HOLD_MARGIN_SECONDS = 2.5
_RETIRE_SAFETY_SECONDS = 0.5


def _on_retire_result(entry, status: Optional[str]) -> None:
    observability = app.state.runtime.observability
    if status == "retired":
        observability.record_recommendation_outbox_terminal("not_exposed")
    elif status == "already_dispatched":
        # A dispatcher claimed or published it before the retire landed; the
        # event may reach Kafka with an impression_id no client holds (no view
        # can reference it).
        observability.record_recommendation_impression(
            "served", "not_exposed_published"
        )
        logger.warning(
            "recommendation_impression_late_insert_already_dispatched",
            extra={"impression_id": entry.impression_id},
        )
    elif status is None:
        # Every attempt failed within the hold. If the row did commit, it is
        # published once the hold expires (served-funnel counts only).
        observability.record_recommendation_impression("served", "retire_failed")
        logger.warning(
            "recommendation_impression_retire_failed",
            extra={"impression_id": entry.impression_id},
        )


def _on_retire_error(batch, attempt: int, exc: BaseException) -> None:
    logger.warning(
        "recommendation_impression_retire_attempt_failed",
        extra={"rows": len(batch), "attempt": attempt, "error": str(exc)},
    )


async def _retire_unexposed_impressions(event_ids: List[str]) -> Dict[str, str]:
    store = system_store
    if store is None:
        raise RuntimeError("system store is not initialized")
    return await store.mark_recommendation_outbox_not_exposed_many(event_ids)


def _late_impression_retirer_or_default() -> LateImpressionRetirer:
    global _late_impression_retirer
    if _late_impression_retirer is None:
        _late_impression_retirer = LateImpressionRetirer(
            _retire_unexposed_impressions,
            on_result=_on_retire_result,
            on_error=_on_retire_error,
            retry_delays_seconds=_RETIRE_RETRY_DELAYS_SECONDS,
        )
    return _late_impression_retirer


def _retire_if_inserted_late(
    event_id: str, impression_id: str, commit_deadline: float, task: asyncio.Future
) -> None:
    """Done-callback for an outbox write whose result the client never saw.

    Queues a retire for an insert that committed after the budget, and for a
    failure raised by COMMIT itself (for example a dropped connection), which
    can still have committed the row. The process's retirer handles all of
    them with one UPDATE at a time.
    """
    if task.cancelled() or system_store is None:
        return
    exc = task.exception()
    if isinstance(exc, (OutboxWriteRolledBack, ValueError)):
        # Failed before COMMIT was sent (pool timeout, statement timeout,
        # missed deadline), or the row was rejected (malformed, event_id
        # collision): this write committed nothing, so there is nothing to
        # retire.
        return
    if exc is None and task.result() != "inserted":
        return
    _late_impression_retirer_or_default().submit(
        event_id,
        impression_id,
        retire_by=commit_deadline
        + _IMPRESSION_PUBLISH_HOLD_MARGIN_SECONDS
        - _RETIRE_SAFETY_SECONDS,
    )


def _effective_impression_outbox_inflight(
    recommendation_config, database_config
) -> int:
    """Cap concurrent outbox writes below the pool so the dispatcher and the
    retirer keep a connection."""
    configured = max(
        1, int(getattr(recommendation_config, "impression_outbox_max_inflight", 2))
    )
    pool_size = getattr(database_config, "pool_size", None)
    if pool_size is None:
        return configured
    capacity = int(pool_size) + int(getattr(database_config, "max_overflow", 0) or 0)
    effective = max(1, min(configured, capacity - 1))
    if effective != configured:
        logger.warning(
            "recommendation_impression_outbox_inflight_clamped",
            extra={
                "configured": configured,
                "effective": effective,
                "pool_capacity": capacity,
            },
        )
    return effective


def _build_impression_outbox_batcher(
    recommendation_config, database_config=None
) -> ImpressionOutboxBatcher:
    timeout_ms = getattr(recommendation_config, "impression_outbox_timeout_ms", 100)
    max_inflight = _effective_impression_outbox_inflight(
        recommendation_config, database_config
    )
    max_batch_size = int(
        getattr(recommendation_config, "impression_outbox_max_batch_size", 16)
    )
    return ImpressionOutboxBatcher(
        _write_impression_outbox_batch,
        max_inflight=max_inflight,
        max_batch_size=max_batch_size,
        # Rows only wait for a free write; a burst larger than this would
        # mostly miss the budget anyway.
        max_pending=max_inflight * max_batch_size,
        publish_hold_seconds=max(0.001, float(timeout_ms or 100) / 1000.0)
        + _IMPRESSION_PUBLISH_HOLD_MARGIN_SECONDS,
    )


def _impression_outbox_batcher_or_default() -> ImpressionOutboxBatcher:
    """The process batcher; built on first use outside the service lifespan.

    After shutdown the closed batcher stays in place and refuses new rows.
    """
    global _impression_outbox_batcher
    if _impression_outbox_batcher is None:
        runtime_config = getattr(app.state.runtime, "config", None)
        _impression_outbox_batcher = _build_impression_outbox_batcher(
            getattr(runtime_config, "recommendation_config", None),
            getattr(runtime_config, "database_config", None),
        )
    return _impression_outbox_batcher


async def _write_impression_outbox_batch(
    entries: List[tuple], publish_hold_seconds: float
) -> List[Any]:
    store = system_store
    if store is None:
        raise OutboxWriteRolledBack("system store is not initialized")
    return await store.enqueue_recommendation_events(
        entries, publish_hold_seconds=publish_hold_seconds
    )


def _record_untracked_impression(observability, status: str, reason: str) -> None:
    observability.record_recommendation_impression("served", status)
    observability.record_recommendation_impression_untracked(reason)


async def _stage_served_impression_event(
    *,
    user_id: str,
    recommendations: List[str],
    response_time_ms: int,
    request_id: Optional[str],
    metadata: Dict[str, Any],
) -> bool:
    """Persist a stable served-impression event before exposing its ID.

    The row joins the process's impression outbox batcher, which commits
    concurrent impressions together in one transaction. The wait is bounded
    by RECOMMENDATION_IMPRESSION_OUTBOX_TIMEOUT_MS; on expiry the slate is
    still returned, just without an impression_id (outcome ``timeout``). A
    full batcher queue, or a predicted write wait longer than the budget,
    skips the impression immediately (``unavailable``) instead of queueing. While serving, the write is never cancelled (only a bounded
    shutdown cancels it), so asyncpg never returns a connection
    mid-transaction. A row whose deadline passed before COMMIT is rolled back
    or deleted inside the transaction. If the COMMIT itself lands late, or
    fails in a way that may have committed, the row is queued for a batched
    ``not_exposed`` retire. Rows are staged unclaimable for the budget plus a
    margin and the retire is retried within that window, so it normally wins
    the race against dispatchers; impression events therefore reach Kafka
    about three seconds after serving. If every retire attempt in the window
    fails (``retire_failed``), a committed row is published anyway.
    """
    if kafka_manager is None or system_store is None:
        return False
    impression_id = str(metadata.get("impression_id") or "").strip()
    if not impression_id:
        return False
    observability = app.state.runtime.observability
    event_id = uuid.uuid5(
        uuid.NAMESPACE_URL, f"video-commerce:recommendation-served:{impression_id}"
    ).hex
    event = kafka_manager.build_recommendation_event(
        user_id=user_id,
        recommendations=recommendations,
        response_time_ms=response_time_ms,
        metadata=_bounded_impression_metadata(metadata),
        request_id=request_id,
        event_id=event_id,
    )
    timeout_seconds = _impression_outbox_timeout_seconds()
    commit_deadline = time.monotonic() + timeout_seconds
    batcher = _impression_outbox_batcher_or_default()
    observability.update_recommendation_impression_outbox_write_age(
        batcher.oldest_write_age_seconds()
    )
    write = batcher.submit(event, commit_deadline)
    if isinstance(write, str):
        # Refused without queueing: closed at shutdown, queue full, or the
        # predicted write wait already exceeds the budget (admission). The
        # response goes out now instead of waiting out the budget.
        _record_untracked_impression(observability, "unavailable", write)
        return False
    try:
        outcome = await asyncio.wait_for(asyncio.shield(write), timeout=timeout_seconds)
    except asyncio.TimeoutError:
        write.add_done_callback(
            lambda task: _retire_if_inserted_late(
                event_id, impression_id, commit_deadline, task
            )
        )
        _record_untracked_impression(observability, "timeout", "timeout")
        logger.warning(
            "recommendation_impression_outbox_timeout",
            extra={"impression_id": impression_id},
        )
        return False
    except asyncio.CancelledError:
        write.add_done_callback(
            lambda task: _retire_if_inserted_late(
                event_id, impression_id, commit_deadline, task
            )
        )
        raise
    except Exception as exc:
        _retire_if_inserted_late(event_id, impression_id, commit_deadline, write)
        if isinstance(exc, OutboxWriteRolledBack) and exc.reason == "deadline":
            _record_untracked_impression(observability, "timeout", "timeout")
        else:
            _record_untracked_impression(
                observability,
                "unavailable",
                exc.reason if isinstance(exc, OutboxWriteRolledBack) else "error",
            )
            logger.warning(
                "recommendation_impression_outbox_failed",
                extra={"impression_id": impression_id, "error": str(exc)},
            )
        return False
    if outcome == IMPRESSION_OUTBOX_EXPIRED:
        _record_untracked_impression(observability, "timeout", "timeout")
        return False
    observability.record_recommendation_impression("served", outcome)
    if outcome == "inserted" and _recommendation_outbox_wakeup is not None:
        _recommendation_outbox_wakeup.set()
    return outcome in {"inserted", "duplicate"}


async def _wait_for_recommendation_outbox_work(timeout_seconds: float) -> bool:
    """Sleep until the timeout or a local insert; return True when woken."""
    wakeup = _recommendation_outbox_wakeup
    if wakeup is None:
        await asyncio.sleep(timeout_seconds)
        return False
    try:
        await asyncio.wait_for(wakeup.wait(), timeout=timeout_seconds)
        woken = True
    except asyncio.TimeoutError:
        woken = False
    wakeup.clear()
    return woken


async def _run_recommendation_outbox_dispatcher() -> None:
    worker_id = f"recommendation-{os.getpid()}-{uuid.uuid4().hex[:8]}"
    observability = app.state.runtime.observability
    max_attempts = int(
        getattr(
            getattr(app.state.runtime.config, "recommendation_config", None),
            "outbox_max_attempts",
            20,
        )
    )
    retention_days = int(
        getattr(
            getattr(app.state.runtime.config, "recommendation_config", None),
            "outbox_terminal_retention_days",
            7,
        )
    )
    idle_sleep = _RECOMMENDATION_OUTBOX_IDLE_SLEEP_MIN_SECONDS
    last_stats_at: Optional[float] = None
    last_pruned_at = time.monotonic()
    while True:
        try:
            if system_store is None or kafka_manager is None:
                await asyncio.sleep(1.0)
                continue
            now = time.monotonic()
            if (
                last_stats_at is None
                or now - last_stats_at >= _RECOMMENDATION_OUTBOX_STATS_INTERVAL_SECONDS
            ):
                last_stats_at = now
                outbox_stats = await system_store.get_recommendation_outbox_stats()
                observability.update_recommendation_outbox(**outbox_stats)
            if now - last_pruned_at >= _RECOMMENDATION_OUTBOX_PRUNE_INTERVAL_SECONDS:
                last_pruned_at = now
                await system_store.prune_terminal_recommendation_outbox(
                    retention_days=retention_days
                )
            events = await system_store.claim_recommendation_outbox(
                worker_id=worker_id, batch_size=50, lease_seconds=30
            )
            if not events:
                # A local insert restarts the short polls so its row (held for
                # the serving budget plus a 2.5 s margin) goes out within ~4 s;
                # otherwise back off so idle replicas do not poll Postgres
                # four times a second.
                if await _wait_for_recommendation_outbox_work(idle_sleep):
                    idle_sleep = _RECOMMENDATION_OUTBOX_IDLE_SLEEP_MIN_SECONDS
                else:
                    idle_sleep = min(
                        idle_sleep * 2, _RECOMMENDATION_OUTBOX_IDLE_SLEEP_MAX_SECONDS
                    )
                continue
            idle_sleep = _RECOMMENDATION_OUTBOX_IDLE_SLEEP_MIN_SECONDS
            for event in events:
                event_id = str(event.get("event_id") or "")
                try:
                    await kafka_manager.publish_recommendation_outbox_event(event)
                    await system_store.mark_recommendation_outbox_published(
                        event_id, worker_id=worker_id
                    )
                    observability.record_recommendation_impression(
                        "served", "published"
                    )
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    classified = isinstance(exc, KafkaPublishError)
                    terminal = await system_store.mark_recommendation_outbox_failed(
                        event_id,
                        str(exc),
                        worker_id=worker_id,
                        retryable=exc.retryable if classified else True,
                        terminal_reason=exc.reason if classified else None,
                        max_attempts=max_attempts,
                        counts_toward_max_attempts=not (
                            classified and exc.transient
                        ),
                    )
                    if terminal:
                        observability.record_recommendation_outbox_terminal(terminal)
                        logger.warning(
                            "recommendation_outbox_event_terminal",
                            extra={
                                "event_id": event_id,
                                "reason": terminal,
                                "error": str(exc)[:500],
                            },
                        )
                    else:
                        observability.record_recommendation_impression(
                            "served", "publish_retry"
                        )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("recommendation_outbox_dispatch_failed: %s", exc)
            await asyncio.sleep(1.0)


def _schedule_best_effort_task(
    task_name: str,
    awaitable,
    timeout_seconds: float = 0.25,
) -> None:
    if best_effort_task_queue is not None:
        best_effort_task_queue.enqueue(task_name, awaitable, timeout_seconds)
        return
    asyncio.create_task(
        _run_best_effort_task(task_name, awaitable, timeout_seconds),
        name=f"best-effort-{task_name}",
    )


async def _run_best_effort_task(
    task_name: str, awaitable, timeout_seconds: float
) -> None:
    try:
        await asyncio.wait_for(awaitable, timeout=timeout_seconds)
    except asyncio.TimeoutError:
        logger.warning("%s_timed_out", task_name)
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        logger.warning("%s_failed: %s", task_name, exc)


def _configure_torch_runtime(runtime) -> None:
    cpu_limit = _detect_cgroup_cpu_limit()
    configured_threads = runtime.config.model_config.torch_num_threads
    configured_interop_threads = runtime.config.model_config.torch_num_interop_threads

    intra_threads = configured_threads or cpu_limit
    if cpu_limit:
        intra_threads = min(intra_threads, cpu_limit)
    intra_threads = max(1, intra_threads)

    interop_threads = configured_interop_threads or cpu_limit
    interop_threads = max(1, min(interop_threads, intra_threads))

    torch.set_num_threads(intra_threads)
    try:
        torch.set_num_interop_threads(interop_threads)
    except RuntimeError as exc:
        logger.warning(
            "torch_interop_threads_not_updated",
            extra={
                "service": runtime.service_name,
                "process_id": os.getpid(),
                "exception_type": type(exc).__name__,
                "exception_repr": repr(exc),
            },
        )

    logger.info(
        "torch_runtime_configured",
        extra={
            "service": runtime.service_name,
            "process_id": os.getpid(),
            "cpu_limit": cpu_limit,
            "torch_num_threads": torch.get_num_threads(),
            "torch_num_interop_threads": torch.get_num_interop_threads(),
        },
    )


def _ranking_artifact_identity(metadata: Optional[Mapping[str, Any]]) -> Tuple:
    metadata = metadata or {}
    return (
        metadata.get("model_release_id"),
        metadata.get("active_generation"),
        metadata.get("bundle_digest"),
    )


async def _sync_local_ranking_checkpoint(runtime, last_identity: Tuple) -> Tuple:
    """Hot-swap the in-process ranker to the selected release; return its identity."""
    global ranking_model
    environment = runtime.config.model_release_config.environment
    latest_ranking = await artifact_manager.sync_selected_ranking_checkpoint(
        gate_mode=runtime.config.model_release_config.gate_mode,
        environment=environment,
        expected_feature_schema_version=ranking_model.feature_schema_version,
    )
    if latest_ranking is None:
        return last_identity
    selected_identity = _ranking_artifact_identity(latest_ranking.payload)
    if selected_identity != last_identity:
        replacement = await artifact_manager.prepare_ranking_replacement(
            ranking_model,
            latest_ranking,
            environment=environment,
        )
        if ranking_batcher is not None:
            ranking_batcher.replace_ranking_model(replacement)
        ranking_model = replacement
        # The swap succeeded; bookkeeping failures must not make the next
        # cycle reload and swap the same generation again.
        try:
            await artifact_manager.record_generation_activation(
                latest_ranking,
                environment=environment,
                state="ready",
            )
            await artifact_manager.cleanup_local_generations(
                latest_ranking,
                environment=environment,
                inflight_identities=(
                    ranking_batcher.inflight_generation_identities()
                    if ranking_batcher is not None
                    else set()
                ),
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("ranking_generation_bookkeeping_failed: %s", exc)
        return selected_identity
    await artifact_manager.record_generation_activation(
        latest_ranking,
        environment=environment,
        state="ready",
    )
    return selected_identity


async def _periodic_serving_artifact_sync(runtime) -> None:
    """Poll release pointers and hot-swap serving artifacts every interval.

    Each step is isolated so a failing ranking lookup cannot stall retrieval
    artifact swaps (or the reverse). The serving version context, and with it
    the recommendation cache key and impression lineage, is rebuilt every
    cycle, so a promotion is visible within one interval.
    """
    interval_seconds = max(
        1, int(runtime.config.ranking_config.checkpoint_sync_interval_seconds)
    )
    last_ranking_identity = _ranking_artifact_identity(
        getattr(ranking_model, "artifact_metadata", None) if ranking_model else None
    )
    while True:
        try:
            await asyncio.sleep(interval_seconds)
        except asyncio.CancelledError:
            break
        failed = False
        try:
            if ranking_model is not None and artifact_manager is not None:
                last_ranking_identity = await _sync_local_ranking_checkpoint(
                    runtime, last_ranking_identity
                )
            else:
                await _refresh_remote_ranking_release(runtime)
        except asyncio.CancelledError:
            break
        except Exception as exc:
            failed = True
            logger.error(f"Ranking release sync failed: {exc}")
        try:
            if recommendation_engine:
                await recommendation_engine.sync_serving_artifacts_if_updated()
        except asyncio.CancelledError:
            break
        except Exception as exc:
            failed = True
            logger.error(f"Serving artifact sync failed: {exc}")
        try:
            _refresh_serving_version_context(runtime)
        except Exception as exc:
            failed = True
            logger.error(f"Serving version context refresh failed: {exc}")
        if failed:
            try:
                await asyncio.sleep(min(interval_seconds, 60))
            except asyncio.CancelledError:
                break


async def _periodic_known_user_snapshot_refresh(runtime) -> None:
    interval_seconds = max(
        1.0,
        float(
            runtime.config.recommendation_config.known_user_snapshot_refresh_interval_seconds
        ),
    )
    while True:
        try:
            await asyncio.sleep(interval_seconds)
            if feature_store:
                await feature_store.refresh_known_user_snapshot()
        except asyncio.CancelledError:
            break
        except Exception as exc:
            logger.warning("known_user_snapshot_refresh_failed: %s", exc)
            await asyncio.sleep(min(interval_seconds, 60.0))


async def _periodic_content_feature_snapshot_refresh(runtime) -> None:
    interval_seconds = max(
        1.0,
        float(
            runtime.config.recommendation_config.content_features_snapshot_refresh_interval_seconds
        ),
    )
    while True:
        try:
            await asyncio.sleep(interval_seconds)
            if feature_store:
                await feature_store.refresh_content_feature_snapshot()
        except asyncio.CancelledError:
            break
        except Exception as exc:
            logger.warning("content_feature_snapshot_refresh_failed: %s", exc)
            await asyncio.sleep(min(interval_seconds, 60.0))


def _detect_cgroup_cpu_limit() -> int:
    cpu_max_path = "/sys/fs/cgroup/cpu.max"
    if os.path.exists(cpu_max_path):
        try:
            quota, period = (
                open(cpu_max_path, "r", encoding="utf-8").read().strip().split()
            )
            if quota != "max":
                return max(1, math.ceil(int(quota) / int(period)))
        except (OSError, ValueError, ZeroDivisionError):
            pass

    quota_path = "/sys/fs/cgroup/cpu/cpu.cfs_quota_us"
    period_path = "/sys/fs/cgroup/cpu/cpu.cfs_period_us"
    if os.path.exists(quota_path) and os.path.exists(period_path):
        try:
            quota = int(open(quota_path, "r", encoding="utf-8").read().strip())
            period = int(open(period_path, "r", encoding="utf-8").read().strip())
            if quota > 0 and period > 0:
                return max(1, math.ceil(quota / period))
        except (OSError, ValueError, ZeroDivisionError):
            pass

    return max(1, os.cpu_count() or 1)


def _log_recommendation_profile(
    runtime, request, profile: dict, level: str = "info"
) -> None:
    runtime.observability.record_recommendation(
        result="error" if profile.get("error") else "success",
        cache_hit=bool(profile.get("cache_hit")),
        serving_path=str(profile.get("serving_path", "unknown")),
        candidate_count=int(profile.get("candidate_count") or 0),
        ranked_count=int(profile.get("ranked_count") or 0),
    )
    if (
        level != "error"
        and not runtime.config.monitoring_config.enable_profiling_logs
        and profile["total_ms"]
        < runtime.config.monitoring_config.profiling_log_min_duration_ms
    ):
        return
    if level != "error":
        sample_rate = min(
            1.0,
            max(
                0.0,
                float(
                    getattr(
                        runtime.config.monitoring_config,
                        "profiling_log_sample_rate",
                        1.0,
                    )
                ),
            ),
        )
        if sample_rate <= 0.0 or random.random() >= sample_rate:
            return

    log_fn = logger.error if level == "error" else logger.info
    log_fn(
        "recommendation_request_profile",
        extra={
            "service": runtime.service_name,
            "user_id": request.user_id,
            "content_id": request.content_id,
            **profile,
        },
    )


@app.get("/health")
async def health_check():
    feature_store_health = await feature_store.health_check()
    recommendation_health = recommendation_engine.health_check()
    ranking_health = ranking_model.health_check()
    vector_health = vector_search.health_check()
    database_health = {"status": "healthy", "response_time_ms": 0.0}
    if system_store:
        database_status = await system_store.health_check()
        database_health = {
            "status": database_status.status,
            "response_time_ms": database_status.response_time_ms,
            "error": database_status.error,
        }
    kafka_health = {"status": "healthy", "response_time_ms": 0.0}
    if kafka_manager:
        kafka_status = await kafka_manager.health_check()
        producer_health = kafka_status.get("producer", {})
        kafka_health = {
            "status": producer_health.get("status", "healthy"),
            "response_time_ms": 0.0,
            "error": None
            if producer_health.get("connected")
            else "Kafka producer unavailable",
        }
    elif app.state.runtime.config.kafka_config.enable:
        kafka_health = {"status": "degraded", "error": "Kafka producer unavailable"}

    return build_health_response(
        {
            "feature_store": component_health(
                feature_store_health.get("status", "unhealthy"),
                feature_store_health.get("response_time_ms"),
                feature_store_health.get("error"),
            ),
            "recommendation_engine": component_health(
                recommendation_health.get("status", "unhealthy"),
                error_message=recommendation_health.get("error"),
            ),
            "ranking_model": component_health(
                ranking_health.get("status", "unhealthy"),
                error_message=ranking_health.get("error"),
            ),
            "database": component_health(
                database_health.get("status", "unhealthy"),
                database_health.get("response_time_ms"),
                database_health.get("error"),
            ),
            "vector_search": component_health(
                vector_health.get("status", "unhealthy"),
                error_message=vector_health.get("error"),
            ),
            "kafka": component_health(
                kafka_health.get("status", "healthy"),
                kafka_health.get("response_time_ms"),
                kafka_health.get("error"),
            ),
        },
        app.state.runtime.started_at,
    )


@app.get("/metrics")
async def metrics():
    return await build_metrics_response(
        app.state.runtime,
        feature_store=feature_store,
        kafka_manager=kafka_manager,
        system_store=system_store,
    )
