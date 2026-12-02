"""
AI-Powered Video Commerce Recommender - Configuration Management
================================================================

This module handles all configuration settings for the video commerce recommender system.
It supports environment variables, configuration files, and provides sensible defaults
for development and production environments.
"""

import os
import json
from typing import Dict, Any, Optional, List

try:
    from pydantic.v1 import BaseSettings, Field, root_validator, validator
except ImportError:
    from pydantic import BaseSettings, Field, root_validator, validator
from pathlib import Path
import logging
from urllib.parse import urlparse

from video_commerce.common.content_priority import (
    CONTENT_PRIORITIES,
    content_priority_rank,
)

logger = logging.getLogger(__name__)

# Largest object a single S3 CopyObject call can copy.
S3_MAX_COPY_OBJECT_BYTES = 5 * 1024**3
# deploy/object-storage/lifecycle.json expires <prefix>/incoming/ after 1 day.
DIRECT_UPLOAD_INCOMING_EXPIRY_SECONDS = 86400
# Shortest presigned-POST TTL. The gateway re-signs a replayed reservation only
# while a minute of it is left, so the TTL must leave room for retries.
DIRECT_UPLOAD_MIN_URL_TTL_SECONDS = 300


def _load_secret_file_env() -> None:
    """Resolve `*_FILE` environment variables into their target values."""
    for env_name, file_path in list(os.environ.items()):
        if not env_name.endswith("_FILE"):
            continue
        target_name = env_name[:-5]
        if os.getenv(target_name):
            continue
        if not file_path:
            continue
        with open(file_path, "r", encoding="utf-8") as secret_handle:
            os.environ[target_name] = secret_handle.read().strip()


class RedisConfig(BaseSettings):
    """Redis database configuration."""

    host: str = Field("localhost", description="Redis host address")
    port: int = Field(6379, description="Redis port")
    db: int = Field(0, description="Redis database number")
    password: Optional[str] = Field(None, description="Redis password")
    decode_responses: bool = Field(True, description="Decode Redis responses")
    max_connections: int = Field(100, description="Maximum Redis connections")
    socket_timeout: float = Field(30, description="Socket timeout in seconds")
    socket_connect_timeout: float = Field(30, description="Socket connect timeout")
    retry_on_timeout: bool = Field(True, description="Retry on timeout")
    cache_host: Optional[str] = Field(
        None,
        description="Optional separate Redis host for recommendation caches and serving pools",
    )
    cache_port: Optional[int] = Field(
        None, description="Optional separate cache Redis port"
    )
    cache_db: Optional[int] = Field(
        None, description="Optional separate cache Redis DB"
    )
    cache_password: Optional[str] = Field(
        None, description="Optional separate cache Redis password"
    )
    cache_max_connections: Optional[int] = Field(
        None,
        description="Optional separate cache Redis max connections",
    )
    cache_socket_timeout: Optional[float] = Field(
        None,
        description="Optional separate cache Redis socket timeout",
    )
    cache_socket_connect_timeout: Optional[float] = Field(
        None,
        description="Optional separate cache Redis connect timeout",
    )
    cache_retry_on_timeout: Optional[bool] = Field(
        None,
        description="Optional separate cache Redis retry-on-timeout setting",
    )

    class Config:
        env_prefix = "REDIS_"


class ModelConfig(BaseSettings):
    """Machine learning model configuration."""

    # CLIP model settings
    clip_model: str = Field(
        "openai/clip-vit-base-patch16", description="CLIP model identifier"
    )
    clip_revision: str = Field(
        "57c216476eefef5ab752ec549e440a49ae4ae5f3",
        description="Pinned Hugging Face revision for the frozen CLIP encoder",
    )
    content_pipeline_version: str = Field(
        "temporal-multimodal-v3",
        description="Operational idempotency version for content processing tasks",
    )
    content_artifact_format: str = Field(
        "json",
        description=(
            "Encoding of new content feature artifacts: json (v2/v3) or npz "
            "(v4). With npz, Postgres and Redis keep a serving view and the "
            "archive holds the frame and text embeddings. Requires "
            "OBJECT_STORAGE_BACKEND=s3; every content feature reader must "
            "read v4 first."
        ),
    )
    retrieval_visual_attention_shadow: bool = Field(
        True,
        env="RETRIEVAL_VISUAL_ATTENTION_SHADOW",
        description="Write attention-pooled v3 content features when a checkpoint exists",
    )
    retrieval_visual_attention_enabled: bool = Field(
        False,
        env="RETRIEVAL_VISUAL_ATTENTION_ENABLED",
        description="Enable visual retrieval attention artifact generation",
    )
    retrieval_visual_checkpoint_path: str = Field(
        "/tmp/models/visual_retrieval_attention.pt",
        env="RETRIEVAL_VISUAL_CHECKPOINT_PATH",
    )
    retrieval_visual_checkpoint_sha256: str = Field(
        "", env="RETRIEVAL_VISUAL_CHECKPOINT_SHA256"
    )
    retrieval_visual_model_version: str = Field(
        "", env="RETRIEVAL_VISUAL_MODEL_VERSION"
    )
    retrieval_visual_product_index_version: str = Field(
        "", env="RETRIEVAL_VISUAL_PRODUCT_INDEX_VERSION"
    )
    retrieval_visual_product_index_manifest_path: str = Field(
        "",
        env="RETRIEVAL_VISUAL_PRODUCT_INDEX_MANIFEST_PATH",
        description="Checksum manifest for the real product-image CLIP index",
    )
    retrieval_visual_training_epochs: int = Field(
        3, ge=1, env="RETRIEVAL_VISUAL_TRAINING_EPOCHS"
    )
    retrieval_visual_training_batch_size: int = Field(
        64, ge=2, env="RETRIEVAL_VISUAL_TRAINING_BATCH_SIZE"
    )
    retrieval_visual_training_learning_rate: float = Field(
        1e-4, gt=0.0, env="RETRIEVAL_VISUAL_TRAINING_LEARNING_RATE"
    )
    retrieval_visual_training_temperature: float = Field(
        0.07, gt=0.0, env="RETRIEVAL_VISUAL_TRAINING_TEMPERATURE"
    )
    retrieval_visual_training_min_samples: int = Field(
        100, ge=2, env="RETRIEVAL_VISUAL_TRAINING_MIN_SAMPLES"
    )
    retrieval_visual_training_validation_fraction: float = Field(
        0.2, gt=0.0, lt=1.0, env="RETRIEVAL_VISUAL_TRAINING_VALIDATION_FRACTION"
    )
    embedding_dim: int = Field(512, description="Embedding dimension")

    # Model paths
    ranking_model_path: Optional[str] = Field(
        None, description="Path to trained ranking model"
    )
    ranking_din_sidecar_path: str = Field(
        "/tmp/ranking_din_embeddings.npz",
        description="Ranking-owned frozen DIN item embedding sidecar",
    )
    cf_model_path: Optional[str] = Field(
        None, description="Path to collaborative filtering model"
    )

    # Processing settings
    cache_dir: str = Field("/tmp/models", description="Model cache directory")
    artifact_generation_root: str = Field(
        "",
        description=(
            "Immutable local model-generation root. Production serving must set "
            "this instead of replacing fixed artifact paths."
        ),
    )
    artifact_local_generations_to_keep: int = Field(3, ge=2)
    artifact_generation_min_age_hours: int = Field(24, ge=1)
    artifact_activation_poll_seconds: int = Field(30, ge=1)
    device: str = Field("auto", description="Compute device (cpu/cuda/auto)")
    batch_size: int = Field(32, description="Processing batch size")
    max_video_length: int = Field(300, description="Maximum video length in seconds")
    num_keyframes: int = Field(16, description="Maximum adaptive keyframes to extract")
    min_keyframes: int = Field(8, description="Minimum temporal frame budget")
    temporal_encoder_enabled: bool = Field(
        True, description="Persist frame sequences for learned temporal ranking"
    )
    ocr_backend: str = Field(
        "paddle",
        description="OCR region detector/recognizer backend: paddle or tesseract",
    )
    ocr_language: str = Field("en", description="OCR recognition language")
    ocr_detection_threshold: float = Field(0.3, ge=0.0, le=1.0)
    ocr_recognition_threshold: float = Field(0.5, ge=0.0, le=1.0)
    ocr_temporal_text_similarity: float = Field(0.8, ge=0.0, le=1.0)
    ocr_temporal_iou_threshold: float = Field(0.3, ge=0.0, le=1.0)
    ocr_temporal_max_missed_frames: int = Field(1, ge=0)
    ocr_temporal_max_gap_seconds: float = Field(5.0, gt=0.0)
    ffmpeg_frame_extraction_enabled: bool = Field(
        True,
        description="Use FFmpeg/ffprobe for video metadata and keyframe extraction",
    )
    ffmpeg_timeout_seconds: float = Field(
        30.0,
        description=(
            "Timeout for each FFmpeg/ffprobe command; commands that decode the "
            "whole video also get ffmpeg_timeout_per_media_second"
        ),
    )
    ffmpeg_timeout_per_media_second: float = Field(
        0.5,
        description=(
            "Extra timeout per second of video for commands that decode the "
            "whole (length-capped) video, such as scene detection"
        ),
    )
    ffmpeg_decode_threads: int = Field(
        1,
        description=(
            "FFmpeg decoder threads per command (0: one per visible core, which "
            "ignores container CPU quotas)"
        ),
    )
    keyframe_extraction_deadline_seconds: float = Field(
        150.0,
        description=(
            "Wall-clock budget for keyframe extraction including fallbacks; "
            "every FFmpeg command's timeout is capped by what remains"
        ),
    )
    ffmpeg_target_width: int = Field(
        640, description="Maximum frame width produced by FFmpeg extraction"
    )
    keyframe_sampling_strategy: str = Field(
        "scene_adaptive",
        description="Keyframe sampling strategy: scene_adaptive or uniform",
    )
    keyframe_scene_threshold: float = Field(
        0.35, description="FFmpeg scene-change threshold for adaptive keyframes"
    )
    keyframe_floor_seconds: float = Field(
        8.0,
        description="Maximum interval between adaptive keyframe candidates in seconds",
    )
    keyframe_min_scene_gap_seconds: float = Field(
        1.0,
        description="Minimum spacing between accepted scene-change candidates",
    )
    keyframe_dedupe_luma_diff_threshold: float = Field(
        4.0,
        description="Minimum mean luma difference for retaining adjacent keyframes",
    )
    keyframe_min_luma: float = Field(
        8.0, description="Minimum mean luma for retaining extracted keyframes"
    )
    keyframe_min_blur_laplacian_var: float = Field(
        10.0,
        description="Minimum Laplacian variance for retaining non-blurry keyframes",
    )
    speech_to_text_enabled: bool = Field(
        False,
        description="Transcribe uploaded video audio through the internal ASR service",
    )
    speech_to_text_base_url: str = Field(
        "http://asr-service:8010", description="Internal ASR service base URL"
    )
    speech_to_text_model: str = Field(
        "Qwen/Qwen3-ASR-0.6B", description="Speech-to-text model identifier"
    )
    speech_to_text_timeout_seconds: float = Field(
        120.0, description="HTTP timeout for a speech-to-text request"
    )
    speech_to_text_max_attempts: int = Field(
        2, description="Maximum internal ASR request attempts per video"
    )
    speech_to_text_max_transcript_chars: int = Field(
        4000, description="Maximum transcript characters retained in content features"
    )
    multilingual_text_model: str = Field(
        "intfloat/multilingual-e5-small",
        description="Frozen multilingual encoder for OCR, ASR, and candidate text",
    )
    multilingual_text_revision: str = Field(
        "614241f622f53c4eeff9890bdc4f31cfecc418b3",
        description="Pinned Hugging Face revision for multilingual text embeddings",
    )
    multilingual_text_embedding_dim: int = Field(
        384, description="Multilingual text embedding width"
    )
    max_ocr_temporal_tokens: int = Field(32, ge=1)
    max_asr_temporal_tokens: int = Field(64, ge=1)

    # Performance settings
    enable_quantization: bool = Field(False, description="Enable model quantization")
    enable_gpu: bool = Field(True, description="Enable GPU acceleration if available")
    max_concurrent_requests: int = Field(10, description="Max concurrent ML requests")
    torch_num_threads: int = Field(
        0,
        description="Torch intra-op CPU thread count; 0 auto-detects from cgroup quota",
    )
    torch_num_interop_threads: int = Field(
        1,
        description="Torch inter-op CPU thread count; 0 auto-detects from cgroup quota",
    )

    @root_validator(skip_on_failure=True)
    def validate_visual_retrieval_activation(cls, values):
        if not str(values.get("clip_revision") or "").strip():
            raise ValueError("clip_revision must be pinned")
        if values.get("retrieval_visual_attention_enabled"):
            checksum = str(
                values.get("retrieval_visual_checkpoint_sha256") or ""
            ).strip()
            if (
                len(checksum) != 64
                or not str(values.get("retrieval_visual_model_version") or "").strip()
                or not str(
                    values.get("retrieval_visual_product_index_version") or ""
                ).strip()
                or not str(
                    values.get("retrieval_visual_product_index_manifest_path") or ""
                ).strip()
            ):
                raise ValueError(
                    "visual retrieval activation requires checkpoint checksum, "
                    "model version, and product index manifest/version"
                )
        return values

    class Config:
        env_prefix = "MODEL_"


class VectorConfig(BaseSettings):
    """Vector search configuration."""

    index_path: str = Field(
        "/tmp/vector_index.faiss", description="FAISS index file path"
    )
    embedding_dim: int = Field(512, description="Vector embedding dimension")
    index_type: str = Field("HNSW", description="FAISS index type (HNSW/IVF)")
    model_version: str = Field(
        "clip-vit-base-patch16",
        description="Embedding model version recorded in vector manifests",
    )
    bootstrap_mode: str = Field(
        "empty",
        description="Index startup behavior: required, empty, or sample",
    )

    # HNSW parameters
    hnsw_m: int = Field(32, description="HNSW M parameter")
    hnsw_ef_construction: int = Field(200, description="HNSW efConstruction parameter")
    hnsw_ef_search: int = Field(50, description="HNSW efSearch parameter")

    # Search parameters
    search_k: int = Field(100, description="Number of candidates to retrieve")
    similarity_threshold: float = Field(0.1, description="Minimum similarity threshold")

    @validator("bootstrap_mode")
    def validate_bootstrap_mode(cls, value: str) -> str:
        normalized = str(value).strip().lower()
        if normalized not in {"required", "empty", "sample"}:
            raise ValueError("bootstrap_mode must be required, empty, or sample")
        if (
            normalized == "sample"
            and os.getenv("ENVIRONMENT", "").lower() == "production"
        ):
            raise ValueError("sample vector bootstrap is not allowed in production")
        return normalized

    class Config:
        env_prefix = "VECTOR_"


class RecommendationConfig(BaseSettings):
    """Recommendation engine configuration."""

    # Legacy collaborative filtering (kept for backward-compat env vars)
    cf_factors: int = Field(64, description="Collaborative filtering factors (legacy)")
    cf_regularization: float = Field(
        0.1, description="CF regularization parameter (legacy)"
    )
    cf_iterations: int = Field(50, description="CF training iterations (legacy)")

    # Candidate generation
    candidates_per_source: int = Field(
        100, description="Candidates per recommendation source"
    )
    max_total_candidates: int = Field(500, description="Maximum total candidates")
    candidate_fusion_mode: str = Field(
        "legacy",
        env="CANDIDATE_FUSION_MODE",
        description="Candidate fusion policy: legacy weighted scores or source-aware RRF",
    )
    candidate_rrf_k: int = Field(
        60,
        env="CANDIDATE_RRF_K",
        description="Rank constant used by reciprocal-rank candidate fusion",
    )
    candidate_source_registry_version: str = Field(
        "retrieval_sources_v1",
        env="CANDIDATE_SOURCE_REGISTRY_VERSION",
        description="Canonical source registry required by source-aware fusion",
    )
    cold_start_random_candidate_cap: int = Field(
        50,
        description="Maximum random fallback candidates when no stronger retrieval source is available",
    )
    serving_trending_pool_size: int = Field(
        300,
        description="Number of products to precompute in the global trending pool",
    )
    serving_category_pool_size: int = Field(
        150,
        description="Number of products to precompute per category pool",
    )
    enable_content_cluster_pools: bool = Field(
        False,
        description="Enable content-embedding cluster candidate pools",
    )
    content_cluster_count: int = Field(
        128,
        description="Number of product content clusters to build offline",
    )
    serving_cluster_pool_size: int = Field(
        150,
        description="Number of products to precompute per content cluster pool",
    )
    preferred_category_pool_count: int = Field(
        2,
        description="Maximum preferred categories to pull from serving pools per request",
    )
    preferred_cluster_pool_count: int = Field(
        2,
        description="Maximum content clusters to pull from serving pools per request",
    )
    max_live_cf_candidates: int = Field(
        40,
        description="Maximum collaborative candidates to fetch live per request",
    )
    max_live_sasrec_candidates: int = Field(
        40,
        description="Maximum SASRec sequential candidates to fetch live per request",
    )
    max_live_content_candidates: int = Field(
        20,
        description="Maximum content-similar candidates to fetch live per request",
    )
    retrieval_visual_attention_shadow: bool = Field(
        True,
        env="RETRIEVAL_VISUAL_ATTENTION_SHADOW",
        description="Compute and store attention-pooled visual queries without serving them",
    )
    retrieval_visual_attention_enabled: bool = Field(
        False,
        env="RETRIEVAL_VISUAL_ATTENTION_ENABLED",
        description="Allow lineage-matched attention-pooled visual queries in recall",
    )
    retrieval_visual_canary_percent: float = Field(
        0.0,
        env="RETRIEVAL_VISUAL_CANARY_PERCENT",
        description=(
            "Deterministic content-ID canary percentage; zero keeps all traffic "
            "on mean pooling and 100 enables all eligible content"
        ),
    )
    retrieval_visual_model_version: str = Field(
        "",
        env="RETRIEVAL_VISUAL_MODEL_VERSION",
        description="Visual retrieval checkpoint version accepted by serving",
    )
    retrieval_visual_product_index_version: str = Field(
        "",
        env="RETRIEVAL_VISUAL_PRODUCT_INDEX_VERSION",
        description="Product CLIP index version accepted by serving",
    )
    max_live_swing_itemcf_candidates: int = Field(
        40,
        description="Maximum Swing ItemCF candidates to fetch live per request",
    )
    speech_category_candidates_enabled: bool = Field(
        False,
        description="Use content categories inferred from transcribed speech in candidate pools",
    )
    max_pool_trending_candidates: int = Field(
        30,
        description="Maximum precomputed trending candidates to merge per request",
    )
    max_pool_category_candidates: int = Field(
        30,
        description="Maximum precomputed category-pool candidates to merge per request",
    )
    max_pool_cluster_candidates: int = Field(
        30,
        description="Maximum precomputed content-cluster candidates to merge per request",
    )
    max_random_candidates: int = Field(
        10,
        description="Maximum random fallback candidates to merge per request",
    )
    enable_cf_cold_start_bootstrap: bool = Field(
        False,
        description="Enable serving-only synthetic Two-Tower embeddings for new items",
    )
    cf_cold_start_method: str = Field(
        "hybrid_adapter_neighbors",
        description="Synthetic CF cold-start embedding method",
    )
    cf_cold_start_neighbors: int = Field(
        20,
        description="CLIP neighbors considered for synthetic CF embeddings",
    )
    cf_cold_start_min_valid_neighbors: int = Field(
        5,
        description="Minimum trained neighbors required for synthetic CF embeddings",
    )
    cf_cold_start_min_clip_similarity: float = Field(
        0.35,
        description="Minimum average CLIP similarity for synthetic CF embeddings",
    )
    cf_cold_start_softmax_temperature: float = Field(
        0.07,
        description="Softmax temperature for CLIP neighbor weights",
    )
    cf_cold_start_neighbor_weight: float = Field(
        0.65,
        description="Blend weight for neighbor CF prior over adapter prior",
    )
    cf_cold_start_max_items: int = Field(
        500,
        description="Maximum synthetic CF cold-start items in the serving overlay",
    )
    cf_cold_start_max_age_days: float = Field(
        30.0,
        description="Maximum product age for new-item synthetic CF eligibility",
    )
    cf_cold_start_max_interactions: int = Field(
        5,
        description="Maximum product interactions for synthetic CF eligibility",
    )
    max_new_item_candidates: int = Field(
        10,
        description="Maximum explicit new-item candidates to merge per request",
    )
    new_item_pool_refresh_interval_seconds: float = Field(
        300.0,
        description="How often serving workers refresh the precomputed new-item pool",
    )
    user_embedding_cache_size: int = Field(
        20000,
        description="Per-process LRU cache entries for Two-Tower user embeddings",
    )
    user_embedding_cache_time_bucket_seconds: float = Field(
        1.0,
        description="Time bucket used in Two-Tower user embedding cache keys",
    )
    retrieval_executor_workers: int = Field(
        2,
        description="Bounded per-process executor workers for hot-path retrieval CPU work",
    )
    interaction_history_timeout_ms: float = Field(
        50.0,
        description="Maximum time to spend reading recent user interactions on the serving path",
    )
    serving_recent_interaction_limit: int = Field(
        0,
        description=(
            "Recent interactions to read during online candidate serving; 0 avoids "
            "the hot-path read unless SASRec is enabled"
        ),
    )
    candidate_source_timeout_ms: float = Field(
        250.0,
        description="Maximum time to spend on one live candidate source on the serving path",
    )
    enable_swing_itemcf: bool = Field(
        False, description="Enable Swing ItemCF candidate source"
    )
    swing_itemcf_index_path: Optional[str] = Field(
        None, description="Swing ItemCF compressed JSON index path"
    )
    swing_itemcf_alpha: float = Field(
        5.0, description="Swing denominator smoothing alpha"
    )
    swing_itemcf_max_neighbors_per_item: int = Field(
        100, description="Maximum Swing neighbors stored per source item"
    )
    swing_itemcf_max_seed_items: int = Field(
        20, description="Maximum recent positive seed items used for Swing serving"
    )
    swing_itemcf_serving_interaction_limit: int = Field(
        200,
        description=(
            "Raw recent interactions to read for Swing serving before positive "
            "dedupe and seed capping"
        ),
    )
    swing_itemcf_training_max_users: int = Field(
        10000, description="Maximum users used for Swing offline training"
    )
    swing_itemcf_training_max_events_per_user: int = Field(
        100, description="Maximum positive events per user used for Swing training"
    )
    swing_itemcf_max_items_per_user: int = Field(
        100,
        description="Maximum deduplicated positive items per user in Swing training",
    )
    swing_itemcf_max_users_per_item: int = Field(
        500, description="Maximum users retained per item when building Swing pairs"
    )
    swing_itemcf_score_weight: float = Field(
        1.0, description="Score multiplier for Swing ItemCF candidates"
    )
    known_user_snapshot_enabled: bool = Field(
        True,
        description="Use an in-memory known-user snapshot to avoid Redis reads for definitely cold users",
    )
    known_user_snapshot_refresh_interval_seconds: float = Field(
        60.0,
        description="How often recommendation workers refresh the known-user snapshot from Redis",
    )
    known_user_snapshot_max_users: int = Field(
        200000,
        description="Maximum user ids to keep in the per-process known-user snapshot",
    )
    content_features_snapshot_enabled: bool = Field(
        True,
        description="Use an in-memory content-feature key snapshot to avoid Redis misses for unknown content IDs",
    )
    content_features_snapshot_refresh_interval_seconds: float = Field(
        60.0,
        description="How often recommendation workers refresh known content-feature keys from Redis",
    )
    content_features_snapshot_max_items: int = Field(
        100000,
        description="Maximum content feature entries to keep in the per-process snapshot",
    )
    content_features_rehydrate_enabled: bool = Field(
        True,
        description=(
            "On a Redis content-feature miss, load the durable Postgres artifact "
            "and re-project it into Redis (needs DATABASE_ENABLE)"
        ),
    )
    content_features_rehydrate_max_concurrency: int = Field(
        4,
        ge=1,
        description="Concurrent Postgres reads per process for content-feature rehydration",
    )
    content_features_rehydrate_negative_ttl_seconds: float = Field(
        60.0,
        ge=0.0,
        description=(
            "How long a content ID without a durable artifact is remembered "
            "before Postgres is asked again"
        ),
    )
    preload_product_metadata_on_startup: bool = Field(
        False,
        description="Preload product metadata into Redis during recommendation service startup",
    )
    publish_catalog_snapshot_on_startup: bool = Field(
        False,
        description="Publish product catalog snapshots to Postgres during recommendation service startup",
    )
    impression_logging_enabled: bool = Field(
        True,
        description="Emit best-effort recommendation impression/slate events for LTR training",
    )
    impression_max_items: int = Field(
        100,
        description="Maximum displayed top-k items to include in one impression event",
    )
    impression_outbox_timeout_ms: int = Field(
        100,
        ge=1,
        description=(
            "Hot-path budget for durably staging one served impression; on expiry "
            "the response omits impression_id and the outcome is recorded as timeout"
        ),
    )
    impression_outbox_max_inflight: int = Field(
        2,
        ge=1,
        description=(
            "Per-process cap on concurrent served-impression outbox write "
            "transactions (pooled connections). Impressions that arrive while "
            "they are busy join the next batch. Clamped at startup to "
            "DATABASE_POOL_SIZE + DATABASE_MAX_OVERFLOW - 1 (at least 1) so the "
            "outbox dispatcher and retirer keep a connection"
        ),
    )
    impression_outbox_max_batch_size: int = Field(
        16,
        ge=1,
        description=(
            "Maximum served impressions committed in one outbox transaction; "
            "at most max_inflight * max_batch_size wait before new ones are "
            "skipped"
        ),
    )
    outbox_terminal_retention_days: int = Field(
        7,
        ge=1,
        description="Days terminal outbox rows are kept for investigation",
    )
    feature_context_max_bytes: int = Field(
        262144,
        ge=1024,
        description=(
            "Serialized size cap for the impression feature_context; history "
            "embeddings and DIN sequences are dropped first when exceeded"
        ),
    )
    outbox_max_attempts: int = Field(
        20,
        ge=1,
        description=(
            "Publish attempts before a recommendation or catalog outbox row is "
            "marked terminal instead of retried"
        ),
    )

    # Ranking weights
    cf_weight: float = Field(0.4, description="Collaborative filtering weight")
    content_weight: float = Field(0.3, description="Content similarity weight")
    popularity_weight: float = Field(0.3, description="Popularity weight")

    # Trending algorithm
    trending_decay_factor: float = Field(
        0.95, description="Time decay factor for trending"
    )
    trending_window_hours: int = Field(24, description="Trending calculation window")

    # Diversity settings
    enable_diversity: bool = Field(True, description="Enable recommendation diversity")
    diversity_factor: float = Field(0.1, description="Diversity vs relevance trade-off")
    max_items_per_category: int = Field(
        3, description="Max recommendations per category"
    )
    enable_slate_diversity: bool = Field(
        False,
        description="Enable post-ranker slate diversity reranking",
    )
    slate_diversity_method: str = Field(
        "mmr",
        description="Post-ranker slate diversity method",
    )
    mmr_lambda: float = Field(
        0.8,
        description="MMR relevance weight; lower values increase diversity pressure",
    )
    mmr_rerank_pool_multiplier: int = Field(
        5,
        description="Ranker pool multiplier used before MMR selection",
    )
    mmr_min_rerank_pool_size: int = Field(
        50,
        description="Minimum ranker pool size before MMR selection",
    )
    mmr_max_rerank_pool_size: int = Field(
        100,
        description="Maximum ranker pool size before MMR selection",
    )

    # Two-Tower model settings
    tt_embedding_dim: int = Field(
        128, description="Two-Tower output embedding dimension"
    )
    tt_architecture: str = Field(
        "dcn",
        description="Two-Tower tower architecture: dcn or mlp",
    )
    tt_cross_layers: int = Field(3, description="Two-Tower DCN cross layer count")
    tt_user_hidden_dims: List[int] = Field(
        [256, 128], description="User tower hidden dimensions"
    )
    tt_item_hidden_dims: List[int] = Field(
        [256, 128], description="Item tower hidden dimensions"
    )
    tt_learning_rate: float = Field(0.001, description="Two-Tower learning rate")
    tt_batch_size: int = Field(1024, description="Two-Tower training batch size")
    tt_epochs: int = Field(20, description="Two-Tower training epochs")
    tt_temperature: float = Field(0.07, description="InfoNCE temperature parameter")
    retrieval_training_source: str = Field(
        "pit" if os.getenv("ENVIRONMENT", "").lower() == "production" else "legacy",
        env="RETRIEVAL_TRAINING_SOURCE",
        description="Two-Tower trainer source: legacy or immutable retrieval PIT",
    )
    retrieval_release_gate_mode: str = Field(
        "enforced"
        if os.getenv("ENVIRONMENT", "").lower() == "production"
        else "observe",
        env="RETRIEVAL_RELEASE_GATE_MODE",
        description="Two-Tower release selection mode: legacy, observe, or enforced",
    )
    retrieval_release_environment: str = Field(
        "production",
        env="RETRIEVAL_RELEASE_ENVIRONMENT",
        description="Release pointer environment used by Two-Tower serving",
    )
    retrieval_holdout_days: int = Field(7, ge=1, env="RETRIEVAL_HOLDOUT_DAYS")
    retrieval_eligibility_policy_version: str = Field(
        "retrieval_eligibility_v1", env="RETRIEVAL_ELIGIBILITY_POLICY_VERSION"
    )
    retrieval_label_policy_version: str = Field(
        "retrieval_label_v1", env="RETRIEVAL_LABEL_POLICY_VERSION"
    )
    retrieval_quality_gate_policy_version: str = Field(
        "retrieval_quality_gate_v1", env="RETRIEVAL_QUALITY_GATE_POLICY_VERSION"
    )
    retrieval_ranker_rejected_mode: str = Field(
        "weak",
        env="RETRIEVAL_RANKER_REJECTED_MODE",
        description="Ranker-rejected experiment mode: disabled, weak, or teacher_soft",
    )
    retrieval_teacher_soft_min_ranker_score_coverage: float = Field(
        0.9,
        ge=0.0,
        le=1.0,
        env="RETRIEVAL_TEACHER_SOFT_MIN_RANKER_SCORE_COVERAGE",
        description=(
            "Minimum share of ranker_rejected PIT rows with a real ranker_score "
            "before teacher_soft training is allowed"
        ),
    )
    retrieval_gate_min_queries: int = Field(1000, ge=1)
    retrieval_gate_min_users: int = Field(200, ge=1)
    retrieval_gate_min_relevant_labels: int = Field(100, ge=1)
    retrieval_gate_min_slice_queries: int = Field(200, ge=1)
    retrieval_gate_min_slice_users: int = Field(50, ge=1)
    retrieval_gate_min_slice_relevant_labels: int = Field(20, ge=1)
    retrieval_gate_bootstrap_samples: int = Field(2000, ge=1)
    retrieval_gate_random_seed: int = Field(42, ge=0)
    online_retraining_enabled: bool = Field(
        False if os.getenv("ENVIRONMENT", "").lower() == "production" else True,
        description="Allow legacy recommendation-process Two-Tower retraining",
    )
    retrieval_required: bool = Field(
        False,
        description="Fail readiness when an active compatible Two-Tower release is absent",
    )

    # Negative sampling settings
    tt_num_hard_negatives: int = Field(
        5, description="Hard negatives per positive sample"
    )
    tt_num_random_negatives: int = Field(
        10, description="Random negatives per positive sample"
    )
    tt_hard_negative_ratio_start: float = Field(
        0.1, description="Initial hard negative ratio (curriculum)"
    )
    tt_hard_negative_ratio_end: float = Field(
        0.5, description="Final hard negative ratio (curriculum)"
    )
    tt_hard_negative_ratio_cap: float = Field(
        0.2, description="Maximum explicit negative share mined from ANN hard negatives"
    )
    tt_impression_negative_ratio: float = Field(
        0.2, description="Explicit negative share sourced from no-click impressions"
    )
    tt_ranker_rejected_negative_ratio: float = Field(
        0.1,
        description="Explicit negative share sourced from ranker-rejected candidates",
    )
    tt_hard_negative_weight: float = Field(
        0.35, description="Loss denominator weight for ANN hard negatives"
    )
    tt_impression_negative_weight: float = Field(
        0.25, description="Loss denominator weight for no-click impression negatives"
    )
    tt_ranker_rejected_negative_weight: float = Field(
        0.15, description="Loss denominator weight for ranker-rejected weak negatives"
    )
    tt_random_negative_weight: float = Field(
        1.0, description="Loss denominator weight for random sampled negatives"
    )
    tt_enable_in_batch_negatives: bool = Field(
        True, description="Enable masked in-batch negatives during Two-Tower training"
    )
    tt_in_batch_loss_weight: float = Field(
        0.25, description="Loss weight for masked in-batch Two-Tower contrastive loss"
    )
    tt_logq_correction_enabled: bool = Field(
        False,
        description="Apply item-frequency logQ correction to negative sources with known sampling probability",
    )
    ranker_rejected_logging_max_items: int = Field(
        50,
        description="Maximum ranker-rejected candidates to include in impression metadata",
    )

    # CF FAISS index path
    cf_index_path: str = Field(
        "/tmp/cf_vector_index.faiss", description="CF FAISS index file path"
    )
    content_cluster_metadata_path: Optional[str] = Field(
        None, description="Content cluster metadata JSON local path"
    )
    content_cluster_centroids_path: Optional[str] = Field(
        None, description="Content cluster centroid NPZ local path"
    )

    # SASRec sequential retrieval
    enable_sasrec: bool = Field(
        False, description="Enable SASRec sequential candidate source"
    )
    sasrec_max_sequence_length: int = Field(
        50, description="Maximum positive user events for SASRec input"
    )
    sasrec_embedding_dim: int = Field(64, description="SASRec item embedding dimension")
    sasrec_num_heads: int = Field(2, description="SASRec transformer attention heads")
    sasrec_num_layers: int = Field(2, description="SASRec transformer encoder layers")
    sasrec_dropout: float = Field(0.2, description="SASRec transformer dropout")
    sasrec_batch_size: int = Field(256, description="SASRec training batch size")
    sasrec_epochs: int = Field(10, description="SASRec training epochs")
    sasrec_learning_rate: float = Field(
        0.001, description="SASRec training learning rate"
    )
    sasrec_min_sequence_length: int = Field(
        2, description="Minimum positive events required for SASRec training"
    )
    sasrec_score_weight: float = Field(
        1.0, description="SASRec score multiplier before candidate merge"
    )
    sasrec_checkpoint_path: Optional[str] = Field(
        None, description="SASRec checkpoint local path"
    )
    sasrec_vocab_path: Optional[str] = Field(
        None, description="SASRec vocabulary local path"
    )
    sasrec_metadata_path: Optional[str] = Field(
        None, description="SASRec metadata local path"
    )

    @validator("tt_architecture")
    def validate_tt_architecture(cls, value: str) -> str:
        normalized = (value or "").strip().lower()
        if normalized not in {"dcn", "mlp"}:
            raise ValueError("tt_architecture must be one of: dcn, mlp")
        return normalized

    @validator("retrieval_training_source")
    def validate_retrieval_training_source(cls, value: str) -> str:
        normalized = str(value or "").strip().lower()
        if normalized not in {"legacy", "pit"}:
            raise ValueError("retrieval_training_source must be legacy or pit")
        return normalized

    @validator("candidate_fusion_mode")
    def validate_candidate_fusion_mode(cls, value: str) -> str:
        normalized = str(value or "").strip().lower()
        if normalized not in {"legacy", "rrf"}:
            raise ValueError("candidate_fusion_mode must be legacy or rrf")
        return normalized

    @validator("candidate_source_registry_version")
    def validate_candidate_source_registry_version(cls, value: str) -> str:
        if value != "retrieval_sources_v1":
            raise ValueError("unsupported candidate source registry version")
        return value

    @validator("candidate_rrf_k")
    def validate_candidate_rrf_k(cls, value: int) -> int:
        if value < 1:
            raise ValueError("candidate_rrf_k must be positive")
        return value

    @validator("retrieval_release_gate_mode")
    def validate_retrieval_release_gate_mode(cls, value: str) -> str:
        normalized = str(value or "").strip().lower()
        if normalized not in {"legacy", "observe", "enforced"}:
            raise ValueError(
                "retrieval_release_gate_mode must be legacy, observe, or enforced"
            )
        return normalized

    @validator("retrieval_ranker_rejected_mode")
    def validate_retrieval_ranker_rejected_mode(cls, value: str) -> str:
        normalized = str(value or "").strip().lower()
        if normalized not in {"disabled", "weak", "teacher_soft"}:
            raise ValueError(
                "retrieval_ranker_rejected_mode must be disabled, weak, or teacher_soft"
            )
        return normalized

    @validator("tt_cross_layers")
    def validate_tt_cross_layers(cls, value: int) -> int:
        if value < 0:
            raise ValueError("tt_cross_layers must be >= 0")
        return value

    @validator("slate_diversity_method")
    def validate_slate_diversity_method(cls, value: str) -> str:
        normalized = (value or "").strip().lower()
        if normalized != "mmr":
            raise ValueError("slate_diversity_method must be: mmr")
        return normalized

    @validator("mmr_lambda")
    def validate_mmr_lambda(cls, value: float) -> float:
        if not 0.0 <= value <= 1.0:
            raise ValueError("mmr_lambda must be between 0 and 1")
        return value

    @validator("mmr_rerank_pool_multiplier")
    def validate_mmr_rerank_pool_multiplier(cls, value: int) -> int:
        if value < 1:
            raise ValueError("mmr_rerank_pool_multiplier must be >= 1")
        return value

    @validator("mmr_min_rerank_pool_size", "mmr_max_rerank_pool_size")
    def validate_mmr_rerank_pool_size(cls, value: int) -> int:
        if value < 1:
            raise ValueError("MMR rerank pool sizes must be >= 1")
        return value

    @validator("cf_cold_start_method")
    def validate_cf_cold_start_method(cls, value: str) -> str:
        normalized = (value or "").strip().lower()
        if normalized != "hybrid_adapter_neighbors":
            raise ValueError("cf_cold_start_method must be: hybrid_adapter_neighbors")
        return normalized

    @validator(
        "content_cluster_count",
        "serving_cluster_pool_size",
        "preferred_cluster_pool_count",
    )
    def validate_content_cluster_positive_ints(cls, value: int, field) -> int:
        if value <= 0:
            raise ValueError(f"{field.name} must be > 0")
        return value

    @validator(
        "cf_cold_start_neighbors",
        "cf_cold_start_min_valid_neighbors",
        "cf_cold_start_max_items",
        "cf_cold_start_max_interactions",
    )
    def validate_cf_cold_start_positive_ints(cls, value: int) -> int:
        if value < 0:
            raise ValueError("CF cold-start integer settings must be >= 0")
        return value

    @validator("max_new_item_candidates")
    def validate_max_new_item_candidates(cls, value: int) -> int:
        if value < 0:
            raise ValueError("max_new_item_candidates must be >= 0")
        return value

    @validator("max_pool_cluster_candidates")
    def validate_max_pool_cluster_candidates(cls, value: int) -> int:
        if value < 0:
            raise ValueError("max_pool_cluster_candidates must be >= 0")
        return value

    @validator("retrieval_visual_canary_percent")
    def validate_retrieval_visual_canary_percent(cls, value: float) -> float:
        if not 0.0 <= float(value) <= 100.0:
            raise ValueError(
                "retrieval_visual_canary_percent must be between 0 and 100"
            )
        return float(value)

    @root_validator(skip_on_failure=True)
    def validate_retrieval_visual_lineage(cls, values):
        if values.get("retrieval_visual_attention_enabled") and not all(
            (
                str(values.get("retrieval_visual_model_version") or "").strip(),
                str(values.get("retrieval_visual_product_index_version") or "").strip(),
            )
        ):
            raise ValueError(
                "visual attention recall requires model and product index versions"
            )
        return values

    @validator("serving_recent_interaction_limit")
    def validate_serving_recent_interaction_limit(cls, value: int) -> int:
        if value < 0:
            raise ValueError("serving_recent_interaction_limit must be >= 0")
        return value

    @validator(
        "max_live_swing_itemcf_candidates",
        "swing_itemcf_max_neighbors_per_item",
        "swing_itemcf_max_seed_items",
        "swing_itemcf_serving_interaction_limit",
        "swing_itemcf_training_max_users",
        "swing_itemcf_training_max_events_per_user",
        "swing_itemcf_max_items_per_user",
        "swing_itemcf_max_users_per_item",
    )
    def validate_swing_itemcf_positive_ints(cls, value: int, field) -> int:
        if value <= 0:
            raise ValueError(f"{field.name} must be > 0")
        return value

    @validator("swing_itemcf_alpha")
    def validate_swing_itemcf_alpha(cls, value: float) -> float:
        if value <= 0:
            raise ValueError("swing_itemcf_alpha must be > 0")
        return value

    @validator("swing_itemcf_score_weight")
    def validate_swing_itemcf_score_weight(cls, value: float) -> float:
        if value < 0:
            raise ValueError("swing_itemcf_score_weight must be >= 0")
        return value

    @validator("impression_max_items")
    def validate_impression_max_items(cls, value: int) -> int:
        if value < 0:
            raise ValueError("impression_max_items must be >= 0")
        return value

    @validator(
        "sasrec_max_sequence_length",
        "sasrec_embedding_dim",
        "sasrec_num_heads",
        "sasrec_num_layers",
        "sasrec_batch_size",
        "sasrec_epochs",
    )
    def validate_sasrec_positive_ints(cls, value: int, field) -> int:
        if value <= 0:
            raise ValueError(f"{field.name} must be > 0")
        return value

    @validator("sasrec_min_sequence_length")
    def validate_sasrec_min_sequence_length(cls, value: int) -> int:
        if value < 2:
            raise ValueError("sasrec_min_sequence_length must be >= 2")
        return value

    @validator("sasrec_learning_rate")
    def validate_sasrec_learning_rate(cls, value: float) -> float:
        if value <= 0:
            raise ValueError("sasrec_learning_rate must be > 0")
        return value

    @validator("sasrec_dropout")
    def validate_sasrec_dropout(cls, value: float) -> float:
        if not 0.0 <= value <= 1.0:
            raise ValueError("sasrec_dropout must be between 0 and 1")
        return value

    @validator("sasrec_score_weight")
    def validate_sasrec_score_weight(cls, value: float) -> float:
        if value < 0:
            raise ValueError("sasrec_score_weight must be >= 0")
        return value

    @root_validator(skip_on_failure=True)
    def validate_sasrec_attention_shape(cls, values):
        embedding_dim = int(values.get("sasrec_embedding_dim") or 0)
        num_heads = int(values.get("sasrec_num_heads") or 0)
        if num_heads > 0 and embedding_dim > 0 and embedding_dim % num_heads != 0:
            raise ValueError(
                "sasrec_embedding_dim must be divisible by sasrec_num_heads"
            )
        return values

    @validator("new_item_pool_refresh_interval_seconds")
    def validate_new_item_pool_refresh_interval_seconds(cls, value: float) -> float:
        if value < 0:
            raise ValueError("new_item_pool_refresh_interval_seconds must be >= 0")
        return value

    @validator("cf_cold_start_softmax_temperature", "cf_cold_start_max_age_days")
    def validate_cf_cold_start_positive_floats(cls, value: float) -> float:
        if value <= 0:
            raise ValueError("CF cold-start positive float settings must be > 0")
        return value

    @validator("cf_cold_start_min_clip_similarity", "cf_cold_start_neighbor_weight")
    def validate_cf_cold_start_unit_interval(cls, value: float) -> float:
        if not 0.0 <= value <= 1.0:
            raise ValueError("CF cold-start ratio settings must be between 0 and 1")
        return value

    class Config:
        env_prefix = "RECOMMENDATION_"


class RankingConfig(BaseSettings):
    """Ranking model configuration."""

    feature_contract_version: str = Field(
        "ranking_ltr_v1",
        description="Versioned ranking feature contract used by the active bundle",
    )
    categorical_vocab_min_frequency: int = Field(5, ge=1)

    model_type: str = Field("neural", description="Ranking model type")
    inference_backend: str = Field(
        "legacy",
        description="Ranking inference backend: legacy coordinator/runner or Triton",
    )
    required_model_version: str = Field(
        "",
        description="Exact business model version required by immutable Triton serving",
    )
    triton_grpc_url: str = Field(
        "ranking-triton:8001",
        description="Internal Triton gRPC endpoint",
    )
    triton_model_name: str = Field(
        "ranking_onnx",
        description="Triton model repository name",
    )
    triton_model_repository: str = Field(
        "/models",
        description="Local immutable Triton model repository root",
    )
    triton_request_timeout_ms: int = Field(
        500,
        description="Maximum Triton inference RPC duration in milliseconds",
    )
    triton_max_inflight: int = Field(
        64,
        description="Maximum Triton inference requests per ranking-service process",
    )
    triton_max_batch_size: int = Field(256, description="Triton dynamic max batch")
    triton_queue_delay_microseconds: int = Field(
        2000, description="Triton dynamic batch queue delay"
    )
    triton_queue_size: int = Field(128, description="Triton request queue capacity")
    triton_queue_timeout_microseconds: int = Field(
        75000, description="Triton queue timeout before rejection"
    )
    triton_instance_count: int = Field(1, description="Triton CPU model instances")
    triton_ort_intra_op_threads: int = Field(1, description="ORT intra-op threads")
    triton_ort_inter_op_threads: int = Field(1, description="ORT inter-op threads")
    onnx_export_enabled: bool = Field(
        False,
        description="Publish a parity-verified ONNX artifact after offline training",
    )
    architecture: str = Field(
        "dcn",
        description="Ranking model architecture: mlp, dcn, or dcn_v2_low_rank",
    )
    cross_layers: int = Field(3, description="Ranking DCN cross layer count")
    low_rank_dim: int = Field(8, description="Ranking DCN-v2 low-rank dimension")
    hidden_dims: List[int] = Field(
        [256, 128, 64], description="Neural network hidden dimensions"
    )
    dropout_rate: float = Field(0.2, description="Dropout rate")
    learning_rate: float = Field(0.001, description="Learning rate")
    trimodal_enabled: bool = Field(
        False,
        description="Enable ranking_v4 visual/OCR/ASR temporal model training and serving",
    )
    trimodal_shadow: bool = Field(
        True,
        description="Train ranking_v4 as a non-serving shadow artifact",
    )
    trimodal_modality_dropout: float = Field(
        0.1,
        description="Per-example OCR/ASR modality dropout probability",
    )
    enable_async_batching: bool = Field(
        True,
        description="Enable micro-batching queue for ranking inference",
    )
    runtime_auth_mode: str = Field(
        "permissive",
        description="Ranking TCP protocol connection auth: disabled, permissive (send auth, accept and count unauthenticated peers), or required",
    )
    allow_untrained_fallback: bool = Field(
        False,
        description="Allow deterministic candidate-score fallback when no trained ranking checkpoint is active; local/test only",
    )
    require_verified_artifact: bool = Field(
        True,
        description="Require checksum-verified artifact metadata before serving ranking traffic",
    )
    batch_max_requests: int = Field(
        64,
        description="Maximum number of ranking requests to combine into one micro-batch",
    )
    batch_target_requests: int = Field(
        32,
        description="Target number of ranking requests to accumulate before dispatching a micro-batch",
    )
    batch_wait_ms: float = Field(
        16.0,
        description="Maximum time to wait for more ranking requests before dispatching a batch",
    )
    batch_queue_size: int = Field(
        2048,
        description="Maximum queued ranking requests per worker",
    )
    batch_runner_count: int = Field(
        4,
        description="Number of concurrent micro-batch runners per recommendation worker",
    )
    coordinator_dispatch_concurrency: int = Field(
        16,
        description="Maximum concurrent remote ranking-runner batch dispatches from the coordinator",
    )
    runner_queue_size: int = Field(
        0,
        description="Maximum queued micro-batches accepted by each ranking-runner process; 0 disables hidden runner queueing",
    )
    runner_batch_concurrency: int = Field(
        1,
        description="Maximum concurrent micro-batches executed inside each ranking-runner process",
    )
    inference_executor_workers: int = Field(
        16,
        description="Dedicated per-process thread workers for ranking feature prep and inference; 0 uses asyncio's default executor",
    )
    inference_process_workers: int = Field(
        0,
        description="Dedicated model runner processes behind the single ranking coordinator queue; 0 uses in-process execution",
    )
    offload_inference_to_thread: bool = Field(
        True,
        description="Run ranking feature preparation and inference off the asyncio event loop",
    )
    product_feature_cache_size: int = Field(
        50000,
        description="Per-process cache size for static product ranking feature components",
    )
    realtime_window_features_enabled: bool = Field(
        False,
        description="Include Flink realtime window features in ranking feature vectors",
    )
    history_embeddings_enabled: bool = Field(
        False,
        description="Include separate click/cart/purchase last-N two-tower history embeddings in ranking features",
    )
    history_click_last_n: int = Field(
        20,
        description="Number of recent click item embeddings averaged for ranking history features",
    )
    history_cart_last_n: int = Field(
        20,
        description="Number of recent add-to-cart item embeddings averaged for ranking history features",
    )
    history_purchase_last_n: int = Field(
        20,
        description="Number of recent purchase item embeddings averaged for ranking history features",
    )
    history_embedding_dim: int = Field(
        128,
        description="Two-tower item embedding dimension used by ranking history features",
    )
    history_click_scale: float = Field(
        1.0,
        description="Scale applied to click last-N ranking history vectors",
    )
    history_cart_scale: float = Field(
        1.25,
        description="Scale applied to cart last-N ranking history vectors",
    )
    history_purchase_scale: float = Field(
        1.75,
        description="Scale applied to purchase last-N ranking history vectors",
    )
    din_enabled: bool = Field(
        False,
        description="Enable PIT-trained candidate-aware DIN ranking features",
    )
    din_sequence_last_n: int = Field(
        60,
        description="Fixed history length retained per DIN action",
    )
    din_sequence_lookback_days: int = Field(
        30,
        description="Point-in-time lookback window for DIN histories",
    )
    din_min_nonempty_ratio: float = Field(
        0.30,
        description="Minimum training-row ratio with a non-empty DIN history",
    )
    din_embedding_sidecar_path: str = Field(
        "/tmp/ranking_din_embeddings.npz",
        description="Local ranking-owned frozen DIN item embedding sidecar",
    )
    max_queue_wait_ms: float = Field(
        100.0,
        description="Maximum time a ranking request may wait in the queue before failing fast",
    )
    runner_payload_v2_enabled: bool = Field(
        True,
        description="Use compact batch-level metadata payloads for ranking-runner batches",
    )
    runner_payload_max_bytes: int = Field(
        32 * 1024 * 1024,
        description="Maximum encoded ranking-runner batch payload size before failing fast",
    )
    torch_compile_enabled: bool = Field(
        False,
        description="Enable torch.compile for ranking inference only",
    )
    torch_compile_backend: str = Field(
        "inductor",
        description="torch.compile backend for ranking inference",
    )
    torch_compile_mode: str = Field(
        "default",
        description="torch.compile mode for ranking inference",
    )
    torch_compile_dynamic: bool = Field(
        True,
        description="Enable dynamic shape support for compiled ranking inference",
    )

    # Multi-objective settings
    enable_multi_objective: bool = Field(
        True, description="Enable multi-objective optimization"
    )
    ctr_weight: float = Field(1.0, description="Click-through rate weight")
    cvr_weight: float = Field(2.0, description="Conversion rate weight")
    direct_cvr_weight: float = Field(
        1.0,
        description="Auxiliary clicked-row CVR loss weight for pCVR_given_click",
    )
    ctcvr_weight: float = Field(
        1.0,
        description="ESMM-style all-impression CTCVR loss weight",
    )
    ctcvr_pos_weight: Optional[float] = Field(
        None,
        description="Optional positive-class multiplier for sparse CTCVR labels",
    )
    gmv_weight: float = Field(3.0, description="GMV optimization weight")
    business_score_enabled: bool = Field(
        True,
        description=(
            "Rank with pCTR * pCVR_given_click * predicted business value instead "
            "of the free-form ranking tower score"
        ),
    )
    value_loss: str = Field(
        "huber",
        description="Loss for purchase-conditional value prediction: huber or mse",
    )
    value_clip_quantile: float = Field(
        0.99,
        description="Quantile used to winsorize purchase business-value labels",
    )
    value_min_bucket_purchases: int = Field(
        20,
        description=(
            "Minimum purchase labels required before category/price-bucket value "
            "normalization uses bucket-specific statistics"
        ),
    )
    value_price_buckets: List[float] = Field(
        [50.0, 200.0],
        description="Price thresholds used for business-value normalization buckets",
    )
    value_label_preference: List[str] = Field(
        ["margin", "profit", "gross_margin", "value", "gmv", "purchase_value", "price"],
        description="Ordered fields used to choose the purchase business-value label",
    )
    value_target_policy: str = Field(
        "gross_revenue_v1",
        description="Versioned business-value label contract",
    )
    value_currency: str = Field(
        "USD", description="Currency required by the ranking value target"
    )
    probability_calibration: str = Field(
        "none",
        description="Probability calibration policy: none or temperature_v1",
    )
    ltr_pairwise_enabled: bool = Field(
        False,
        description=(
            "Enable RankNet-style pairwise learning-to-rank loss during offline "
            "ranking training"
        ),
    )
    ltr_pairwise_weight: float = Field(
        0.1,
        description="Weight applied to pairwise LTR loss when enabled",
    )
    ltr_max_pairs_per_group: int = Field(
        2048,
        description=(
            "Maximum pairwise LTR pairs sampled from each request/session/"
            "user-time group"
        ),
    )
    ltr_min_relevance_gap: float = Field(
        0.5,
        description="Minimum relevance-label gap required to form a pairwise LTR pair",
    )
    ltr_listwise_enabled: bool = Field(
        True,
        description=(
            "Enable ListNet-style listwise learning-to-rank loss during offline "
            "ranking training"
        ),
    )
    ltr_listwise_weight: float = Field(
        0.1,
        description="Weight applied to listwise LTR loss when enabled",
    )
    ltr_listwise_min_group_size: int = Field(
        2,
        description="Minimum impression slate size required for listwise LTR loss",
    )

    # Training settings
    epochs: int = Field(100, description="Training epochs")
    batch_size: int = Field(1024, description="Training batch size")
    early_stopping_patience: int = Field(10, description="Early stopping patience")
    early_stopping_min_delta: float = Field(
        1e-4,
        ge=0.0,
        description="Minimum validation-loss improvement that resets patience",
    )
    training_min_epochs: int = Field(
        2,
        ge=1,
        description="Minimum epochs completed before early stopping is eligible",
    )
    trimodal_warmup_epochs: int = Field(
        1,
        ge=0,
        description="Epochs that train new trimodal layers with the base ranker frozen",
    )
    validation_fraction: float = Field(
        0.2,
        ge=0.0,
        lt=1.0,
        description="Newest impression fraction reserved for ranking validation",
    )
    calibration_fraction: float = Field(
        0.1,
        ge=0.0,
        lt=1.0,
        description=(
            "Newest pre-holdout impression fraction reserved exclusively for "
            "probability calibration"
        ),
    )
    training_seed: int = Field(
        42,
        ge=0,
        description="Deterministic ranking split and modality-dropout seed",
    )
    enable_periodic_training: bool = Field(
        False,
        description="Enable background retraining of the ranking model checkpoint",
    )
    training_min_samples: int = Field(
        100,
        description="Minimum interaction samples required before ranking retraining runs",
    )
    checkpoint_sync_interval_seconds: int = Field(
        60,
        description="How often recommendation workers check for a newer ranking checkpoint",
    )

    @validator("architecture")
    def validate_architecture(cls, value: str) -> str:
        normalized = (value or "").strip().lower()
        if normalized not in {"dcn", "dcn_v2_low_rank", "mlp"}:
            raise ValueError("architecture must be one of: dcn, dcn_v2_low_rank, mlp")
        return normalized

    @validator("value_loss")
    def validate_value_loss(cls, value: str) -> str:
        normalized = (value or "").strip().lower()
        if normalized not in {"huber", "mse"}:
            raise ValueError("value_loss must be one of: huber, mse")
        return normalized

    @validator("ctcvr_pos_weight", pre=True)
    def validate_ctcvr_pos_weight(cls, value: Optional[float]) -> Optional[float]:
        if value in (None, ""):
            return None
        parsed = float(value)
        if parsed <= 0:
            raise ValueError("ctcvr_pos_weight must be greater than 0 when set")
        return parsed

    @validator("value_clip_quantile")
    def validate_value_clip_quantile(cls, value: float) -> float:
        if not 0.0 < float(value) <= 1.0:
            raise ValueError("value_clip_quantile must be in (0, 1]")
        return float(value)

    @validator("trimodal_modality_dropout")
    def validate_trimodal_modality_dropout(cls, value: float) -> float:
        if not 0.0 <= float(value) < 1.0:
            raise ValueError("trimodal_modality_dropout must be in [0, 1)")
        return float(value)

    @validator("cross_layers")
    def validate_cross_layers(cls, value: int) -> int:
        if value < 0:
            raise ValueError("cross_layers must be >= 0")
        return value

    @validator("low_rank_dim")
    def validate_low_rank_dim(cls, value: int) -> int:
        if value < 1:
            raise ValueError("low_rank_dim must be >= 1")
        return value

    @validator("inference_backend")
    def validate_inference_backend(cls, value: str) -> str:
        normalized = str(value or "").strip().lower()
        if normalized not in {"legacy", "triton"}:
            raise ValueError("inference_backend must be legacy or triton")
        return normalized

    @validator(
        "triton_request_timeout_ms",
        "triton_max_inflight",
        "triton_max_batch_size",
        "triton_queue_size",
        "triton_queue_timeout_microseconds",
        "triton_instance_count",
        "triton_ort_intra_op_threads",
        "triton_ort_inter_op_threads",
    )
    def validate_positive_triton_settings(cls, value: int, field) -> int:
        if value < 1:
            raise ValueError(f"{field.name} must be >= 1")
        return value

    @validator("triton_queue_delay_microseconds")
    def validate_triton_queue_delay(cls, value: int) -> int:
        if value < 0:
            raise ValueError("triton_queue_delay_microseconds must be >= 0")
        return value

    @validator("ltr_pairwise_weight", "ltr_min_relevance_gap", "ltr_listwise_weight")
    def validate_ltr_non_negative_float(cls, value: float) -> float:
        if value < 0:
            raise ValueError("LTR float settings must be >= 0")
        return value

    @validator("ltr_max_pairs_per_group")
    def validate_ltr_max_pairs_per_group(cls, value: int) -> int:
        if value < 0:
            raise ValueError("ltr_max_pairs_per_group must be >= 0")
        return value

    @validator("ltr_listwise_min_group_size")
    def validate_ltr_listwise_min_group_size(cls, value: int) -> int:
        if value < 2:
            raise ValueError("ltr_listwise_min_group_size must be >= 2")
        return value

    @validator(
        "history_click_last_n",
        "history_cart_last_n",
        "history_purchase_last_n",
    )
    def validate_history_last_n(cls, value: int) -> int:
        if value < 0:
            raise ValueError("ranking history last-N settings must be >= 0")
        return value

    @validator("history_embedding_dim")
    def validate_history_embedding_dim(cls, value: int) -> int:
        if value < 1:
            raise ValueError("history_embedding_dim must be >= 1")
        return value

    @validator(
        "history_click_scale",
        "history_cart_scale",
        "history_purchase_scale",
    )
    def validate_history_scales(cls, value: float) -> float:
        if value < 0:
            raise ValueError("ranking history scales must be >= 0")
        return value

    @validator("din_sequence_last_n")
    def validate_din_sequence_last_n(cls, value: int) -> int:
        if value != 60:
            raise ValueError("din_sequence_last_n must be 60 for din_sequence_v1")
        return value

    @validator("din_sequence_lookback_days")
    def validate_din_sequence_lookback_days(cls, value: int) -> int:
        if value != 30:
            raise ValueError(
                "din_sequence_lookback_days must be 30 for din_sequence_v1"
            )
        return value

    @validator("din_min_nonempty_ratio")
    def validate_din_min_nonempty_ratio(cls, value: float) -> float:
        if not 0.0 <= value <= 1.0:
            raise ValueError("din_min_nonempty_ratio must be between 0 and 1")
        return value

    @validator("value_target_policy")
    def validate_value_target_policy(cls, value: str) -> str:
        normalized = str(value or "").strip().lower()
        if normalized not in {"legacy_preference", "gross_revenue_v1"}:
            raise ValueError(
                "value_target_policy must be legacy_preference or gross_revenue_v1"
            )
        return normalized

    @validator("value_currency")
    def validate_value_currency(cls, value: str) -> str:
        normalized = str(value or "").strip().upper()
        if len(normalized) != 3 or not normalized.isalpha():
            raise ValueError("value_currency must be a three-letter currency code")
        return normalized

    @validator("probability_calibration")
    def validate_probability_calibration(cls, value: str) -> str:
        normalized = str(value or "").strip().lower()
        if normalized not in {"none", "temperature_v1"}:
            raise ValueError("probability_calibration must be none or temperature_v1")
        return normalized

    @validator("feature_contract_version")
    def validate_feature_contract_version(cls, value: str) -> str:
        normalized = str(value or "").strip().lower()
        supported = {
            "ranking_ltr_v1",
            "ranking_ltr_v2_din",
            "ranking_ltr_v3_categorical_sources",
        }
        if normalized not in supported:
            raise ValueError("unsupported ranking feature contract version")
        return normalized

    @root_validator(skip_on_failure=True)
    def validate_din_replaces_averaged_history(cls, values):
        if (
            float(values.get("validation_fraction", 0.0))
            + float(values.get("calibration_fraction", 0.0))
            >= 1.0
        ):
            raise ValueError(
                "validation_fraction plus calibration_fraction must be below 1"
            )
        if values.get("feature_contract_version") == (
            "ranking_ltr_v3_categorical_sources"
        ) and (values.get("din_enabled") or values.get("trimodal_enabled")):
            raise ValueError(
                "ranking v3 categorical challenger cannot enable DIN or trimodal"
            )
        if values.get("din_enabled") and values.get("history_embeddings_enabled"):
            raise ValueError(
                "DIN replaces averaged ranking history embeddings; enable only one"
            )
        if values.get("trimodal_enabled"):
            epochs = int(values.get("epochs", 0))
            warmup_epochs = int(values.get("trimodal_warmup_epochs", 0))
            if epochs <= warmup_epochs:
                raise ValueError(
                    "trimodal training requires at least one joint fine-tuning "
                    "epoch after warm-up"
                )
            if int(values.get("training_min_epochs", 1)) > epochs:
                raise ValueError(
                    "training_min_epochs cannot exceed epochs for trimodal training"
                )
        return values

    @validator("runtime_auth_mode")
    def validate_runtime_auth_mode(cls, value: str) -> str:
        mode = (value or "").strip().lower()
        if mode not in {"disabled", "permissive", "required"}:
            raise ValueError(
                "RANKING_RUNTIME_AUTH_MODE must be disabled, permissive, or required"
            )
        return mode

    @validator("runner_payload_max_bytes")
    def validate_runner_payload_max_bytes(cls, value: int) -> int:
        if value < 1024:
            raise ValueError("runner_payload_max_bytes must be >= 1024")
        return value

    class Config:
        env_prefix = "RANKING_"


class APIConfig(BaseSettings):
    """API server configuration."""

    host: str = Field("0.0.0.0", description="API server host")
    port: int = Field(8000, description="API server port")
    debug: bool = Field(False, description="Debug mode")
    reload: bool = Field(False, description="Auto-reload on code changes")

    # Request limits. Uploads are bounded by DATA_MAX_FILE_SIZE instead.
    max_request_size: int = Field(
        1024 * 1024,
        ge=1024,
        description="Max non-upload request body in bytes, checked before parsing",
    )

    # CORS settings
    cors_origins: List[str] = Field(["*"], description="CORS allowed origins")
    cors_credentials: bool = Field(True, description="CORS allow credentials")

    # Security
    api_key: Optional[str] = Field(None, description="API key for authentication")
    rate_limit_requests: int = Field(
        120000,
        description="Rate limit per minute; default sized for 1000 QPS public-edge validation",
    )
    rate_limit_timeout_ms: int = Field(
        50,
        ge=1,
        description="Redis budget per rate-limit decision; slower calls fail open",
    )
    unauthenticated_rate_limit_requests: int = Field(
        600,
        ge=1,
        description="Failed-auth attempts allowed per client IP per minute before 429",
    )
    trusted_proxy_cidrs: str = Field(
        "127.0.0.0/8,::1/128,10.0.0.0/8,172.16.0.0/12,192.168.0.0/16",
        description="Peers whose X-Forwarded-For is trusted for client-IP rate limiting",
    )
    readiness_cache_seconds: float = Field(
        2.0,
        ge=0.0,
        description="Per-worker cache for the public /readyz and /health responses",
    )

    class Config:
        env_prefix = "API_"

        @classmethod
        def parse_env_var(cls, field_name: str, raw_val: Any):
            if field_name == "cors_origins" and isinstance(raw_val, str):
                value = raw_val.strip()
                if not value:
                    return []
                if value.startswith("["):
                    return json.loads(value)
                return [item.strip() for item in value.split(",") if item.strip()]
            return super().parse_env_var(field_name, raw_val)


class CacheConfig(BaseSettings):
    """Caching configuration."""

    enable_caching: bool = Field(True, description="Enable recommendation caching")
    default_ttl: int = Field(3600, description="Default cache TTL in seconds")
    user_features_ttl: int = Field(1800, description="User features cache TTL")
    content_features_ttl: int = Field(86400, description="Content features cache TTL")
    recommendations_ttl: int = Field(900, description="Recommendations cache TTL")
    candidate_ttl: int = Field(300, description="Candidate cache TTL in seconds")
    product_metadata_ttl: int = Field(
        86400, description="Product metadata cache TTL in seconds"
    )
    serving_pool_ttl: int = Field(1800, description="Serving pool cache TTL in seconds")
    hot_path_read_timeout_ms: float = Field(
        150.0,
        description="Maximum time to spend on optional Redis reads in the recommendation request path",
    )
    candidate_cache_race_timeout_ms: float = Field(
        5.0,
        description="Maximum time to wait for candidate cache before proceeding with live generation",
    )
    recommendation_cache_race_timeout_ms: float = Field(
        5.0,
        description="Maximum time to wait for recommendation cache before proceeding with live generation",
    )
    background_write_timeout_ms: float = Field(
        250.0,
        description="Maximum time to spend on best-effort cache/analytics writes in the request path",
    )
    background_task_queue_size: int = Field(
        8192,
        description="Bounded best-effort background task queue size per recommendation worker",
    )
    background_task_worker_count: int = Field(
        4,
        description="Best-effort background task workers per recommendation worker",
    )

    # Cache size limits
    max_cache_size: int = Field(10000, description="Maximum cache entries")
    cleanup_interval: int = Field(3600, description="Cache cleanup interval")

    # Intelligent caching
    adaptive_ttl: bool = Field(
        True, description="Enable adaptive TTL based on user activity"
    )
    high_activity_ttl: int = Field(300, description="TTL for high-activity users")
    low_activity_ttl: int = Field(7200, description="TTL for low-activity users")

    class Config:
        env_prefix = "CACHE_"


class MonitoringConfig(BaseSettings):
    """Monitoring and logging configuration."""

    log_level: str = Field("INFO", description="Logging level")
    log_format: str = Field(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        description="Log format string",
    )
    structured_logging: bool = Field(True, description="Emit logs as JSON")
    request_id_header: str = Field("X-Request-ID", description="Request ID header name")

    # Metrics collection
    enable_metrics: bool = Field(True, description="Enable metrics collection")
    enable_prometheus_metrics: bool = Field(
        True, description="Expose Prometheus metrics"
    )
    metrics_interval: int = Field(60, description="Metrics collection interval")
    worker_metrics_host: str = Field(
        "0.0.0.0", description="Host for worker Prometheus endpoints"
    )
    enable_tracing: bool = Field(False, description="Enable OpenTelemetry tracing")
    tracing_sample_rate: float = Field(
        0.01, description="OpenTelemetry trace sampling rate"
    )

    # Health checks
    health_check_interval: int = Field(30, description="Health check interval")
    component_timeout: int = Field(5, description="Component health check timeout")

    # Performance monitoring
    slow_request_threshold: float = Field(
        1.0, description="Slow request threshold in seconds"
    )
    enable_request_logging: bool = Field(True, description="Enable request logging")
    request_log_sample_rate: float = Field(
        0.01,
        description="Sample rate for successful request completion logs",
    )
    error_request_log_sample_rate: float = Field(
        0.01,
        description="Sample rate for HTTP error completion logs; exception logs and metrics remain complete",
    )
    enable_profiling_logs: bool = Field(
        False,
        description="Emit detailed timing breakdown logs for critical request paths",
    )
    profiling_log_min_duration_ms: float = Field(
        250.0,
        description="Minimum end-to-end request duration before detailed timing logs are emitted",
    )
    profiling_log_sample_rate: float = Field(
        0.001,
        description="Sample rate for successful detailed timing logs above the profiling threshold",
    )
    worker_heartbeat_interval_seconds: int = Field(
        15,
        description="How often workers publish heartbeat records to Redis",
    )
    worker_heartbeat_ttl_seconds: int = Field(
        45,
        description="Heartbeat TTL for worker readiness evaluation",
    )

    # Alerting thresholds
    error_rate_threshold: float = Field(0.05, description="Error rate alert threshold")
    response_time_threshold: float = Field(
        500, description="Response time threshold (ms)"
    )
    memory_threshold: float = Field(0.8, description="Memory usage threshold")

    class Config:
        env_prefix = "MONITORING_"


class KafkaConfig(BaseSettings):
    """Kafka message streaming configuration."""

    # Connection settings
    bootstrap_servers: str = Field(
        "localhost:9092", description="Kafka bootstrap servers"
    )
    enable: bool = Field(True, description="Enable Kafka integration")

    # Topic names
    user_interactions_topic: str = Field(
        "user-interactions", description="User interactions topic"
    )
    video_processing_topic: str = Field(
        "video-processing-tasks",
        description="Video processing tasks topic (the normal lane with priority lanes)",
    )
    video_processing_high_topic: str = Field(
        "video-processing-tasks-high",
        description="High-priority video processing lane",
    )
    video_processing_low_topic: str = Field(
        "video-processing-tasks-low",
        description="Low-priority video processing lane",
    )
    # Priority lanes (docs/operations/event-and-artifact-reliability.md).
    video_priority_lanes_enabled: bool = Field(
        False,
        description=(
            "Route content tasks to the high/normal/low topic by priority; "
            "content workers then consume all three lanes, higher lanes first"
        ),
    )
    video_priority_lanes_consumer_enabled: bool = Field(
        False,
        description=(
            "Content workers consume all three lanes even when producers do not "
            "route to them: before the rollout, and to drain the lanes after a "
            "rollback"
        ),
    )
    priority_starvation_limit: int = Field(
        8,
        ge=1,
        description=(
            "After this many consecutive tasks from higher lanes, a content "
            "worker takes one waiting task from a lower lane"
        ),
    )
    recommendation_events_topic: str = Field(
        "recommendation-events", description="Recommendation events topic"
    )
    feature_updates_topic: str = Field(
        "feature-updates", description="Feature updates topic"
    )
    catalog_feature_events_topic: str = Field(
        "catalog-feature-events", description="Versioned catalog feature events topic"
    )
    user_interactions_backfill_topic: str = Field(
        "user-interactions-backfill", description="One-time interaction backfill topic"
    )
    recommendation_events_backfill_topic: str = Field(
        "recommendation-events-backfill",
        description="One-time observation backfill topic",
    )
    catalog_feature_events_backfill_topic: str = Field(
        "catalog-feature-events-backfill", description="Initial catalog snapshot topic"
    )
    feature_history_backfill_quarantine_topic: str = Field(
        "feature-history-backfill-quarantine",
        description="Legacy records that cannot satisfy the current feature definition",
    )

    # Producer settings
    producer_acks: str = Field("all", description="Producer acknowledgment level")
    producer_retries: int = Field(3, description="Number of producer retries")
    producer_batch_size: int = Field(16384, description="Producer batch size in bytes")
    producer_linger_ms: int = Field(
        10, description="Producer linger time in milliseconds"
    )
    producer_compression_type: str = Field(
        "gzip", description="Producer compression type"
    )
    producer_max_request_size: int = Field(
        1048576,
        ge=1024,
        description=(
            "Producer max_request_size in bytes; must not exceed the broker or "
            "topic max.message.bytes"
        ),
    )

    # Consumer settings
    consumer_group_id: str = Field(
        "video-commerce-group", description="Consumer group ID"
    )
    consumer_auto_offset_reset: str = Field(
        "earliest", description="Auto offset reset policy"
    )
    consumer_enable_auto_commit: bool = Field(False, description="Enable auto commit")
    consumer_auto_commit_interval_ms: int = Field(
        5000, description="Auto commit interval"
    )
    consumer_max_poll_records: int = Field(500, description="Max records per poll")
    consumer_max_poll_interval_ms: int = Field(
        600000,
        description="Maximum handler processing interval before consumer rebalance",
    )
    consumer_handler_retries: int = Field(
        3, description="Handler retry attempts before DLQ/fail"
    )
    consumer_handler_retry_backoff_ms: int = Field(
        250, description="Base handler retry backoff in milliseconds"
    )
    consumer_handler_retry_max_backoff_ms: int = Field(
        10000,
        description="Cap for exponential handler retry backoff (jittered)",
    )
    dead_letter_enable: bool = Field(
        True, description="Publish poison messages to a dead-letter topic"
    )
    dead_letter_topic: str = Field(
        "dead-letter-events", description="Kafka dead-letter topic"
    )

    # Timeout settings
    request_timeout_ms: int = Field(
        30000, description="Request timeout in milliseconds"
    )
    session_timeout_ms: int = Field(
        10000, description="Session timeout in milliseconds"
    )

    # Retry settings
    retry_backoff_ms: int = Field(100, description="Retry backoff in milliseconds")
    max_in_flight_requests: int = Field(
        5, description="Max in-flight requests per connection"
    )

    def video_processing_lane_topics(self) -> List[str]:
        """The video processing topics in lane order: high, normal, low."""
        topics = {
            "high": self.video_processing_high_topic,
            "normal": self.video_processing_topic,
            "low": self.video_processing_low_topic,
        }
        return [topics[priority] for priority in CONTENT_PRIORITIES]

    def video_processing_topic_for(self, priority: Any) -> str:
        """The topic a content task of this priority is published to."""
        if not self.video_priority_lanes_enabled:
            return self.video_processing_topic
        lanes = self.video_processing_lane_topics()
        return lanes[content_priority_rank(priority)]

    def video_processing_consumed_topics(self) -> List[str]:
        """The topics content workers subscribe to, highest lane first."""
        if self.video_priority_lanes_enabled or self.video_priority_lanes_consumer_enabled:
            return self.video_processing_lane_topics()
        return [self.video_processing_topic]

    class Config:
        env_prefix = "KAFKA_"


class FeaturePipelineConfig(BaseSettings):
    """Interaction feature pipeline rollout configuration."""

    mode: str = Field(
        "flink",
        description="Feature pipeline mode: python, flink_shadow, or flink",
    )
    flink_feature_output_namespace: str = Field(
        "official",
        env="FLINK_FEATURE_OUTPUT_NAMESPACE",
        description="Flink Redis output namespace: shadow or official",
    )
    flink_checkpoint_dir: str = Field(
        "file:///flink/checkpoints/runtime",
        env="FLINK_CHECKPOINT_DIR",
        description="Flink checkpoint storage directory",
    )
    flink_watermark_out_of_orderness_seconds: int = Field(
        300,
        env="FLINK_WATERMARK_OUT_OF_ORDERNESS_SECONDS",
        description="Maximum interaction event-time out-of-orderness accepted by Flink watermarks",
    )
    flink_allowed_lateness_seconds: int = Field(
        600,
        env="FLINK_ALLOWED_LATENESS_SECONDS",
        description="Allowed lateness for Flink realtime feature windows",
    )

    @validator("mode")
    def validate_mode(cls, value: str) -> str:
        normalized = (value or "").strip().lower()
        if normalized not in {"python", "flink_shadow", "flink"}:
            raise ValueError("mode must be one of: python, flink_shadow, flink")
        return normalized

    flink_rest_url: str = Field(
        "",
        description="Flink REST URL for the informational job check in gateway /readyz/full",
    )
    flink_job_name: str = Field(
        "video-commerce-interaction-features",
        description="Name of the official Flink interaction feature job",
    )

    @validator("flink_feature_output_namespace")
    def validate_namespace(cls, value: str) -> str:
        normalized = (value or "").strip().lower()
        if normalized not in {"shadow", "official"}:
            raise ValueError(
                "flink_feature_output_namespace must be one of: shadow, official"
            )
        return normalized

    class Config:
        env_prefix = "FEATURE_PIPELINE_"


class FeatureLakeConfig(BaseSettings):
    """Offline historical feature store and point-in-time training settings."""

    enabled: bool = Field(
        False,
        description="Enable the Iceberg-backed offline feature store integration",
    )
    catalog_name: str = Field("feature_catalog", description="Iceberg catalog name")
    catalog_uri: Optional[str] = Field(
        None,
        description="Iceberg REST catalog URI",
    )
    warehouse_uri: Optional[str] = Field(
        None,
        description="S3 warehouse URI used by the Iceberg catalog",
    )
    s3_endpoint: Optional[str] = Field(
        None,
        description="S3 endpoint passed to externally submitted Flink PIT jobs",
    )
    namespace: str = Field("video_commerce", description="Iceberg namespace")
    training_source: str = Field(
        "legacy",
        description="Ranking trainer source: legacy or pit",
    )
    pit_shadow_enabled: bool = Field(
        False,
        description="Train a non-activating typed PIT shadow artifact beside legacy",
    )
    pit_orchestrator_enabled: bool = Field(
        False,
        description="Run the leased daily PIT export and manifest orchestrator",
    )
    pit_schedule_hour_utc: int = Field(
        2,
        ge=0,
        le=23,
        description="UTC hour used for deterministic daily PIT run cutoffs",
    )
    pit_orchestrator_lease_seconds: int = Field(
        7200,
        description="Lease duration for one daily PIT orchestration attempt",
    )
    pit_training_lease_seconds: int = Field(
        21600,
        description="Lease duration for one PIT training and artifact persistence run",
    )
    flink_jobmanager: Optional[str] = Field(
        None,
        description="Flink JobManager REST endpoint used by the PIT orchestrator",
    )
    pit_export_uri: Optional[str] = Field(
        None,
        description="Immutable Parquet and manifest output prefix",
    )
    pit_job_jar_path: str = Field(
        "/opt/flink/usrlib/interaction-features.jar",
        description="PIT Flink job jar path inside the orchestrator image",
    )
    ranking_pit_dataset_uri: Optional[str] = Field(
        None,
        description="Versioned PIT training dataset export URI consumed by model-trainer",
    )
    retrieval_pit_dataset_uri: Optional[str] = Field(
        None,
        description="Versioned retrieval PIT dataset pointer consumed by the offline Two-Tower trainer",
    )
    retrieval_pit_export_uri: Optional[str] = Field(
        None,
        description="Immutable retrieval PIT Parquet export prefix",
    )
    retrieval_catalog_generation_id: Optional[str] = Field(
        None,
        description="Immutable catalog generation pinned by a retrieval PIT run",
    )
    pit_reader_mode: str = Field(
        "streaming",
        description="PIT reader implementation: streaming or materialized",
    )
    pit_staging_dir: str = Field(
        "/tmp/video-commerce-pit",
        description="Local directory used for verified PIT generations",
    )
    pit_staging_max_bytes: int = Field(
        20 * 1024 * 1024 * 1024,
        description="Maximum bytes available to one staged PIT generation",
    )
    pit_batch_rows: int = Field(
        1024,
        description="Target rows per PIT training batch",
    )
    pit_max_group_rows: int = Field(
        4096,
        description="Maximum rows in one ranking impression or retrieval query",
    )
    pit_content_cache_bytes: int = Field(
        512 * 1024 * 1024,
        description="Byte bound for decoded content artifacts during PIT training",
    )
    feature_definition_version: str = Field(
        "ranking_ltr_v1",
        description="Shared online/offline ranking feature definition version",
    )
    attribution_window_hours: int = Field(
        168,
        description="Maximum feedback attribution window after a ranking impression",
    )
    allowed_lateness_hours: int = Field(
        1,
        ge=0,
        description="Additional lateness allowed before PIT observations finalize",
    )
    feature_max_age_seconds: int = Field(
        604800,
        description=(
            "Oldest user feature snapshot the ranking PIT join may use; shares the "
            "7-day contract with the Flink uf: TTL (FLINK_USER_FEATURES_TTL_SECONDS)"
        ),
    )
    pit_min_online_offline_parity_ratio: float = Field(
        0.99,
        ge=0.0,
        le=1.0,
        description="Minimum online/offline bundle parity a PIT manifest needs for training",
    )
    pit_max_quarantine_ratio: float = Field(
        0.2,
        ge=0.0,
        le=1.0,
        description="Maximum quarantined share of a PIT run before training fails closed",
    )
    pit_max_positive_rate_relative_shift: float = Field(
        0.5,
        ge=0.0,
        description=(
            "Maximum relative change of the PIT positive (click) rate versus the "
            "previous published run before publication is rejected"
        ),
    )
    pit_positive_rate_min_rows: int = Field(
        1000,
        description="Both runs need this many rows before the positive-rate shift is checked",
    )
    pit_materializer_catchup_timeout_seconds: int = Field(
        1800,
        description="How long a PIT run waits for the history materializer to pass the cutoff",
    )
    pit_materializer_catchup_poll_seconds: float = Field(
        15.0,
        description="First backoff between materializer catch-up checks (doubles up to 5 min)",
    )
    catalog_outbox_batch_size: int = Field(
        500, description="Catalog outbox rows claimed by one publisher iteration"
    )
    catalog_outbox_lease_seconds: int = Field(
        60, description="Catalog outbox publisher claim lease"
    )
    catalog_outbox_poll_seconds: float = Field(
        1.0, description="Catalog outbox publisher idle polling interval"
    )
    catalog_outbox_retention_days: int = Field(
        7, description="Published catalog outbox retention"
    )
    iceberg_maintenance_enabled: bool = Field(
        False, description="Enable scheduled Iceberg snapshot and orphan maintenance"
    )
    iceberg_maintenance_execute: bool = Field(
        False, description="Execute approved maintenance plans instead of dry-run only"
    )
    iceberg_maintenance_snapshot_retention_days: int = Field(30)
    iceberg_maintenance_retain_last_snapshots: int = Field(20)
    iceberg_maintenance_orphan_min_age_days: int = Field(7)
    iceberg_maintenance_delete_batch_size: int = Field(1000)
    iceberg_maintenance_run_seconds: int = Field(300)

    @validator("training_source")
    def validate_training_source(cls, value: str) -> str:
        normalized = (value or "").strip().lower()
        if normalized not in {"legacy", "pit"}:
            raise ValueError("training_source must be one of: legacy, pit")
        return normalized

    @validator("pit_reader_mode")
    def validate_pit_reader_mode(cls, value: str) -> str:
        normalized = (value or "").strip().lower()
        if normalized not in {"streaming", "materialized"}:
            raise ValueError("pit_reader_mode must be one of: streaming, materialized")
        return normalized

    @validator(
        "attribution_window_hours",
        "feature_max_age_seconds",
        "pit_positive_rate_min_rows",
        "pit_materializer_catchup_timeout_seconds",
        "catalog_outbox_batch_size",
        "catalog_outbox_lease_seconds",
        "catalog_outbox_retention_days",
        "pit_orchestrator_lease_seconds",
        "pit_training_lease_seconds",
        "pit_staging_max_bytes",
        "pit_batch_rows",
        "pit_max_group_rows",
        "pit_content_cache_bytes",
        "iceberg_maintenance_snapshot_retention_days",
        "iceberg_maintenance_retain_last_snapshots",
        "iceberg_maintenance_orphan_min_age_days",
        "iceberg_maintenance_delete_batch_size",
        "iceberg_maintenance_run_seconds",
    )
    def validate_positive_feature_lake_ints(cls, value: int) -> int:
        if value <= 0:
            raise ValueError("feature lake integer settings must be positive")
        return value

    @validator("pit_materializer_catchup_poll_seconds")
    def validate_pit_materializer_catchup_poll_seconds(cls, value: float) -> float:
        if value <= 0:
            raise ValueError("pit_materializer_catchup_poll_seconds must be positive")
        return value

    @validator("catalog_outbox_poll_seconds")
    def validate_catalog_outbox_poll_seconds(cls, value: float) -> float:
        if value <= 0:
            raise ValueError("catalog_outbox_poll_seconds must be positive")
        return value

    class Config:
        env_prefix = "FEATURE_LAKE_"


class SecurityConfig(BaseSettings):
    """Internal service authentication configuration."""

    auth_mode: str = Field(
        "api_key",
        description="Client auth mode: disabled, api_key, bearer, or api_key_or_bearer",
    )
    internal_service_key: Optional[str] = Field(
        None,
        description="Shared secret used for service-to-service HTTP calls",
    )
    internal_service_header: str = Field(
        "X-Internal-Service-Key",
        description="Header name used for service-to-service authentication",
    )
    oidc_enabled: bool = Field(
        False,
        description="Enable bearer token authentication backed by OIDC/JWT validation",
    )
    oidc_required: bool = Field(
        False,
        description="Require bearer auth when OIDC/JWT validation is enabled",
    )
    oidc_issuer: Optional[str] = Field(
        None,
        description="Expected issuer claim for bearer tokens",
    )
    oidc_audience: Optional[str] = Field(
        None,
        description="Expected audience claim for bearer tokens",
    )
    oidc_jwks_url: Optional[str] = Field(
        None,
        description="JWKS URL used to validate bearer tokens signed by an external IdP",
    )
    jwt_shared_secret: Optional[str] = Field(
        None,
        description="Fallback shared secret for HS256 bearer validation in local/test environments",
    )
    jwt_algorithms: List[str] = Field(
        ["RS256"],
        description="Allowed bearer token algorithms",
    )
    oidc_user_id_claim: str = Field(
        "sub",
        description="Bearer claim that must match the request user_id",
    )
    admin_scope: str = Field(
        "video-commerce:admin",
        description=(
            "Bearer scope required for /api/analytics and for priority=high "
            "content uploads (lowered to normal without it)"
        ),
    )
    jwks_timeout_seconds: float = Field(
        2.0,
        gt=0.0,
        description="Timeout for fetching the JWKS document",
    )
    jwks_min_refresh_interval_seconds: float = Field(
        30.0,
        ge=0.0,
        description="Minimum interval between JWKS refreshes forced by unknown key IDs",
    )

    class Config:
        env_prefix = "SECURITY_"

        @classmethod
        def parse_env_var(cls, field_name: str, raw_val: Any):
            if field_name == "jwt_algorithms" and isinstance(raw_val, str):
                value = raw_val.strip()
                if not value:
                    return []
                if value.startswith("["):
                    return json.loads(value)
                return [item.strip() for item in value.split(",") if item.strip()]
            return super().parse_env_var(field_name, raw_val)


class ServiceTopologyConfig(BaseSettings):
    """Inter-service routing and deployment configuration."""

    gateway_host: str = Field("0.0.0.0", description="Gateway bind host")
    gateway_port: int = Field(8000, description="Gateway bind port")
    recommendation_host: str = Field(
        "0.0.0.0", description="Recommendation service bind host"
    )
    recommendation_port: int = Field(
        8001, description="Recommendation service bind port"
    )
    ranking_host: str = Field("0.0.0.0", description="Ranking service bind host")
    ranking_port: int = Field(8003, description="Ranking service bind port")
    ranking_coordinator_host: str = Field(
        "",
        description="Host of the single ranking coordinator; when set ranking-service workers proxy to it",
    )
    ranking_coordinator_bind_host: str = Field(
        "0.0.0.0",
        description="Bind host for the single ranking coordinator process",
    )
    ranking_coordinator_port: int = Field(
        8013,
        description="TCP port for the single ranking coordinator process",
    )
    ranking_coordinator_backlog: int = Field(
        4096,
        description="TCP listen backlog for ranking coordinator client connections",
    )
    ranking_coordinator_stream_limit: int = Field(
        33554432,
        description="Per-connection stream buffer limit for ranking coordinator frames",
    )
    ranking_coordinator_client_pool_size: int = Field(
        128,
        description="Persistent coordinator TCP connections per ranking-service HTTP worker",
    )
    ranking_coordinator_direct_enabled: bool = Field(
        True,
        description="Allow recommendation workers to call the single ranking coordinator over TCP instead of proxying through ranking-service HTTP",
    )
    ranking_coordinator_connect_timeout_seconds: float = Field(
        1.0,
        description="TCP connect timeout from ranking-service workers to the coordinator",
    )
    ranking_coordinator_request_timeout_seconds: float = Field(
        2.0,
        description="End-to-end timeout for ranking-service worker coordinator calls",
    )
    ranking_runner_urls: str = Field(
        "",
        description="Comma-separated ranking-runner TCP endpoints used by the coordinator",
    )
    ranking_runner_bind_host: str = Field(
        "0.0.0.0",
        description="Bind host for ranking-runner TCP servers",
    )
    ranking_runner_port: int = Field(
        8014,
        description="TCP port for ranking-runner model batch servers",
    )
    ranking_runner_backlog: int = Field(
        4096,
        description="TCP listen backlog for ranking-runner client connections",
    )
    ranking_runner_stream_limit: int = Field(
        33554432,
        description="Per-connection stream buffer limit for ranking-runner frames",
    )
    ranking_runner_connect_timeout_seconds: float = Field(
        1.0,
        description="TCP connect timeout from ranking coordinator to ranking runners",
    )
    ranking_runner_request_timeout_seconds: float = Field(
        1.5,
        description="End-to-end timeout for ranking coordinator batch dispatches to ranking runners",
    )
    ranking_runner_unhealthy_cooldown_seconds: float = Field(
        0.2,
        description="Cooldown before retrying a ranking runner after a failed batch dispatch",
    )
    ranking_runner_dns_refresh_seconds: float = Field(
        5.0,
        description="Interval for refreshing ranking-runner DNS endpoint resolution",
    )
    ranking_runner_endpoint_missing_refreshes: int = Field(
        3,
        description="Consecutive DNS refresh misses before a ranking-runner endpoint starts draining",
    )
    ranking_runner_endpoint_missing_grace_seconds: float = Field(
        30.0,
        description="Minimum seconds an endpoint must be absent from DNS before draining",
    )
    ranking_min_healthy_runners: int = Field(
        2,
        description="Minimum verified healthy ranking runners required for coordinator readiness",
    )
    interaction_host: str = Field(
        "0.0.0.0", description="Interaction ingest service bind host"
    )
    interaction_port: int = Field(
        8002, description="Interaction ingest service bind port"
    )
    recommendation_service_url: str = Field(
        "http://recommendation-service:8001",
        description="Internal URL for the recommendation service",
    )
    recommendation_service_urls: str = Field(
        "",
        description="Comma-separated internal URLs for recommendation service replicas",
    )
    ranking_service_url: str = Field(
        "",
        description="Internal URL for the ranking service",
    )
    ranking_service_urls: str = Field(
        "",
        description="Comma-separated internal URLs for ranking service replicas",
    )
    interaction_ingest_service_url: str = Field(
        "http://interaction-ingest-service:8002",
        description="Internal URL for the interaction ingest service",
    )
    request_forward_timeout_seconds: float = Field(
        10.0,
        description="Gateway timeout when forwarding to internal services",
    )
    proxy_connect_timeout_seconds: float = Field(
        5.0,
        description="HTTP connect timeout from gateway to internal services",
    )
    proxy_read_timeout_seconds: float = Field(
        10.0,
        description="HTTP read timeout from gateway to internal services",
    )
    proxy_write_timeout_seconds: float = Field(
        10.0,
        description="HTTP write timeout from gateway to internal services",
    )
    interaction_ingest_publish_timeout_ms: int = Field(
        3000,
        ge=1,
        description=(
            "How long interaction ingest waits for a Kafka publish before "
            "answering 503; keep it well below proxy_read_timeout_seconds so "
            "the client sees the 503 instead of a gateway 504"
        ),
    )
    interaction_ingest_max_outstanding_publishes: int = Field(
        1000,
        ge=1,
        description=(
            "Kafka publishes one ingest worker may have unresolved, including "
            "ones that outlived the publish timeout; above it ingest answers "
            "503 at once"
        ),
    )
    interaction_ingest_breaker_failure_threshold: int = Field(
        5,
        ge=1,
        description=(
            "Consecutive Kafka publish timeouts or failures that make ingest "
            "answer 503 at once until a probe publish succeeds"
        ),
    )
    interaction_ingest_breaker_cooldown_seconds: float = Field(
        5.0,
        gt=0.0,
        description="How long ingest fails fast before letting one probe publish through",
    )
    proxy_pool_timeout_seconds: float = Field(
        5.0,
        description="HTTP connection-pool acquisition timeout in the gateway",
    )
    proxy_max_connections: int = Field(
        500,
        description="Maximum concurrent upstream HTTP connections per gateway worker",
    )
    proxy_max_keepalive_connections: int = Field(
        250,
        description="Maximum idle keepalive upstream HTTP connections per gateway worker",
    )
    proxy_keepalive_expiry_seconds: float = Field(
        30.0,
        description="Idle keepalive expiry for upstream HTTP connections in the gateway",
    )
    max_inflight_recommendations: int = Field(
        0,
        description="Maximum in-flight recommendation requests per worker; 0 disables admission control",
    )
    ranking_service_fallback_enabled: bool = Field(
        False,
        description="Allow recommendation service to use the local same-model ranker when remote ranking is unavailable",
    )
    ranking_single_coordinator_enabled: bool = Field(
        True,
        description="Route ranking requests to one logical coordinator URL so batching is not split across queues",
    )
    trainer_interval_seconds: int = Field(
        3600,
        description="Background model trainer interval in seconds",
    )
    gateway_workers: int = Field(2, description="Gateway worker process count")
    recommendation_workers: int = Field(
        2, description="Recommendation worker process count"
    )
    ranking_workers: int = Field(1, description="Ranking worker process count")
    interaction_workers: int = Field(
        2, description="Interaction ingest worker process count"
    )
    content_outbox_batch_size: int = Field(50, ge=1)
    content_outbox_lease_seconds: int = Field(30, ge=5)
    content_outbox_poll_seconds: float = Field(0.25, gt=0.0)
    content_outbox_retention_days: int = Field(7, ge=1)
    content_orphan_grace_seconds: int = Field(86400, ge=60)
    content_processing_lease_seconds: int = Field(300, ge=30)
    content_processing_max_redrives: int = Field(
        3,
        ge=0,
        description="Expired-lease redrives before a content run is terminal failed",
    )
    content_processing_redrive_grace_seconds: int = Field(
        60,
        ge=0,
        description="Seconds past lease expiry before the reaper redrives a run",
    )
    content_processing_reaper_interval_seconds: float = Field(
        15.0, gt=0.0, description="Content processing reaper cadence"
    )
    content_reconcile_page_size: int = Field(
        1000, ge=1, le=1000, description="Objects per orphan-reconcile page"
    )

    class Config:
        env_prefix = "SERVICE_"


class DataConfig(BaseSettings):
    """Data management configuration."""

    # Sample data
    load_sample_data: bool = Field(True, description="Load sample data on startup")
    use_csv_dataset: bool = Field(
        False, description="Load data from CSV files in Dataset folder"
    )
    dataset_dir: str = Field(
        "Dataset", description="Directory containing CSV dataset files"
    )
    sample_data_path: str = Field(
        "data/sample_products.json", description="Sample data file path"
    )
    sample_users: int = Field(1000, description="Number of sample users to generate")
    sample_interactions: int = Field(10000, description="Number of sample interactions")

    # CSV dataset loading limits (None = load all)
    csv_limit_users: Optional[int] = Field(
        None, description="Limit number of users to load from CSV"
    )
    csv_limit_products: Optional[int] = Field(
        None, description="Limit number of products to load from CSV"
    )
    csv_limit_interactions: Optional[int] = Field(
        None, description="Limit number of interactions to load from CSV"
    )
    csv_limit_content: Optional[int] = Field(
        None, description="Limit number of content items to load from CSV"
    )

    # Data storage
    upload_dir: str = Field("/tmp/uploads", description="File upload directory")
    max_file_size: int = Field(
        100 * 1024 * 1024,
        description=(
            "Max upload file size in bytes (100MiB, same as Compose and Helm). "
            "Clients read it from GET /api/content/upload-limits."
        ),
    )
    allowed_extensions: List[str] = Field(
        [".mp4", ".avi", ".mov", ".mkv", ".webm"],
        description="Allowed video file extensions",
    )
    allowed_mime_types: List[str] = Field(
        [
            "video/mp4",
            "video/quicktime",
            "video/x-msvideo",
            "video/x-matroska",
            "video/webm",
        ],
        description="Allowed upload MIME types",
    )
    upload_chunk_size_bytes: int = Field(
        1024 * 1024,
        description="Chunk size for streaming uploads to disk",
    )
    # Direct uploads: the client POSTs the file straight to object storage with
    # a presigned POST, then calls /complete. Requires OBJECT_STORAGE_BACKEND=s3.
    direct_upload_enabled: bool = Field(
        False,
        description=(
            "Offer POST /api/content/uploads (presigned direct upload to S3). "
            "Requires OBJECT_STORAGE_BACKEND=s3."
        ),
    )
    direct_upload_url_ttl_seconds: int = Field(
        900,
        description="How long a presigned direct-upload POST stays valid",
    )
    direct_upload_complete_grace_seconds: int = Field(
        3600,
        description=(
            "How long after the presigned POST expires /complete is still "
            "accepted, for uploads that started before it expired. After that "
            "the content-task-publisher marks the job upload_expired."
        ),
    )
    direct_upload_max_pending_per_user: int = Field(
        5,
        description="Unfinished direct-upload reservations allowed per user",
    )

    # Data processing
    cleanup_temp_files: bool = Field(True, description="Cleanup temporary files")
    temp_file_ttl: int = Field(3600, description="Temporary file TTL in seconds")

    class Config:
        env_prefix = "DATA_"

        @classmethod
        def parse_env_var(cls, field_name: str, raw_val: Any):
            # .env.example writes these comma-separated; JSON lists also work.
            if field_name in {"allowed_extensions", "allowed_mime_types"} and isinstance(
                raw_val, str
            ):
                value = raw_val.strip()
                if not value:
                    return []
                if value.startswith("["):
                    return json.loads(value)
                return [item.strip() for item in value.split(",") if item.strip()]
            return super().parse_env_var(field_name, raw_val)


class ObjectStorageConfig(BaseSettings):
    """Remote object storage configuration for upload durability."""

    backend: str = Field(
        "local",
        description="Upload storage backend: local or s3",
    )
    endpoint_url: Optional[str] = Field(
        None,
        description="S3-compatible endpoint URL such as http://minio:9000",
    )
    public_endpoint_url: Optional[str] = Field(
        None,
        description=(
            "Browser-reachable endpoint for presigned direct uploads, such as "
            "http://127.0.0.1:9000 for Compose MinIO. Defaults to endpoint_url."
        ),
    )
    region: str = Field("us-east-1", description="Object storage region")
    bucket: Optional[str] = Field(
        None,
        description="Bucket used for uploaded videos and related assets",
    )
    access_key_id: Optional[str] = Field(
        None,
        description="Access key ID for the object storage backend",
    )
    secret_access_key: Optional[str] = Field(
        None,
        description="Secret access key for the object storage backend",
    )
    prefix: str = Field(
        "uploads",
        description="Object key prefix for uploaded files",
    )
    create_bucket_on_startup: bool = Field(
        False,
        description="Create the configured bucket on startup if it does not already exist",
    )
    force_path_style: bool = Field(
        True,
        description="Force path-style S3 requests for compatibility with MinIO and similar stores",
    )
    connect_timeout_seconds: int = Field(
        5,
        description="S3 client connect timeout in seconds",
    )
    read_timeout_seconds: int = Field(
        60,
        description="S3 client read timeout in seconds",
    )
    max_attempts: int = Field(
        3,
        description="Maximum S3 client retry attempts",
    )
    checksum_algorithm: Optional[str] = Field(
        None,
        description="Optional S3 upload checksum algorithm, for example CRC32 or SHA256",
    )
    server_side_encryption: Optional[str] = Field(
        None,
        description="Optional S3 server-side encryption algorithm, for example AES256",
    )
    download_dir: str = Field(
        "/tmp/object-storage",
        description="Temporary directory used when materializing remote objects for processing",
    )

    class Config:
        env_prefix = "OBJECT_STORAGE_"


class DatabaseConfig(BaseSettings):
    """Postgres system-of-record configuration."""

    enable: bool = Field(False, description="Enable Postgres persistence layer")
    url: str = Field(
        "postgresql+asyncpg://video_commerce:video_commerce@postgres:5432/video_commerce",
        description="Async SQLAlchemy database URL",
    )
    pool_size: int = Field(5, description="Database connection pool size")
    max_overflow: int = Field(5, description="Database connection pool overflow")
    auto_create_schema: bool = Field(
        True,
        description="Create required tables automatically on startup",
    )
    analytics_window_hours: int = Field(
        24,
        description="Time window used by online Postgres analytics summaries",
    )
    analytics_summary_cache_ttl_seconds: int = Field(
        15,
        description=(
            "Short in-process TTL for Postgres analytics summary queries; "
            "0 disables caching"
        ),
    )
    training_sequence_lookback_days: int = Field(
        90,
        description="Lookback window for training sequence reads; 0 reads all retained history",
    )
    ltr_impression_lookback_days: int = Field(
        30,
        description="Lookback window for impression-backed LTR training samples",
    )
    ltr_attribution_window_hours: int = Field(
        168,
        ge=1,
        description="Maximum positive-feedback attribution window after an impression",
    )
    interaction_retention_days: int = Field(
        90,
        description="Retention window for raw interaction_events rows",
    )
    impression_retention_days: int = Field(
        90,
        description="Retention window for recommendation impression/slate rows",
    )
    enable_retention_cleanup: bool = Field(
        False,
        description="Enable periodic interaction_events retention cleanup",
    )
    interaction_events_partitioned: bool = Field(
        False,
        description="Set true after applying the interaction_events time-partition migration",
    )
    partition_backfill_months: int = Field(
        1,
        description="Months of historical interaction_events partitions to create on startup",
    )
    partition_premake_months: int = Field(
        6,
        description="Months of future interaction_events partitions to create on startup",
    )
    retention_cleanup_interval_seconds: int = Field(
        3600,
        description="How often to run interaction_events retention cleanup",
    )
    echo_sql: bool = Field(False, description="Enable SQLAlchemy SQL logging")
    pool_timeout_seconds: float = Field(
        2.0,
        gt=0,
        description=(
            "Seconds to wait for a pooled connection before failing; offline "
            "services (trainer, PIT orchestrator, iceberg maintenance) override it"
        ),
    )
    pool_recycle_seconds: int = Field(
        1800,
        ge=-1,
        description="Recycle pooled connections older than this; -1 disables",
    )
    connect_timeout_seconds: float = Field(
        5.0,
        gt=0,
        description="asyncpg connection establishment timeout",
    )
    idle_in_transaction_session_timeout_ms: int = Field(
        60000,
        ge=0,
        description=(
            "Server-side idle_in_transaction_session_timeout for every session; "
            "0 leaves the server default"
        ),
    )
    hot_path_statement_timeout_ms: int = Field(
        1000,
        ge=0,
        description=(
            "SET LOCAL statement_timeout for latency-sensitive methods (outbox "
            "enqueue, ingest ledger, slate lookup, health); 0 disables"
        ),
    )
    schema_lock_timeout_ms: int = Field(
        5000,
        ge=0,
        description=(
            "SET LOCAL lock_timeout for startup DDL after the schema advisory "
            "lock is held; 0 disables"
        ),
    )
    statement_cache_size: Optional[int] = Field(
        None,
        ge=0,
        description=(
            "asyncpg prepared statement cache size; set 0 behind PgBouncer "
            "transaction pooling"
        ),
    )

    @validator("statement_cache_size", pre=True)
    def blank_statement_cache_size_is_unset(cls, value):
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @validator(
        "training_sequence_lookback_days",
        "ltr_impression_lookback_days",
        "interaction_retention_days",
        "impression_retention_days",
        "partition_backfill_months",
        "partition_premake_months",
        "retention_cleanup_interval_seconds",
    )
    def validate_non_negative_database_ints(cls, value: int, field) -> int:
        if value < 0:
            raise ValueError(f"{field.name} must be >= 0")
        return value

    class Config:
        env_prefix = "DATABASE_"


class ModelReleaseConfig(BaseSettings):
    """Durable ranking release lifecycle and offline quality-gate settings."""

    gate_mode: str = Field(
        "observe", description="Release selection mode: legacy, observe, or enforced"
    )
    environment: str = Field(
        "production", description="Release pointer environment selected by serving"
    )
    holdout_days: int = Field(7, ge=1)
    bootstrap_samples: int = Field(2000, ge=1)
    random_seed: int = Field(42, ge=0)
    min_impressions: int = Field(1000, ge=1)
    min_users: int = Field(200, ge=1)
    min_clicks: int = Field(50, ge=1)
    min_purchases: int = Field(30, ge=1)
    min_slice_impressions: int = Field(200, ge=1)
    min_slice_users: int = Field(50, ge=1)
    min_slice_positives: int = Field(20, ge=1)
    evaluation_max_age_hours: int = Field(168, ge=1)
    overall_ndcg_min_delta: float = Field(0.0)
    overall_ndcg_ci_lower: float = Field(-0.005)
    slice_ndcg_min_delta: float = Field(-0.02)
    slice_ndcg_ci_lower: float = Field(-0.03)
    pr_auc_max_absolute_regression: float = Field(0.005, ge=0.0)
    probability_error_max_relative_regression: float = Field(0.02, ge=0.0)
    value_wape_max_relative_regression: float = Field(0.05, ge=0.0)
    slice_error_max_relative_regression: float = Field(0.05, ge=0.0)

    @validator("gate_mode")
    def validate_gate_mode(cls, value: str) -> str:
        normalized = str(value or "").strip().lower()
        if normalized not in {"legacy", "observe", "enforced"}:
            raise ValueError("gate_mode must be legacy, observe, or enforced")
        return normalized

    class Config:
        env_prefix = "MODEL_RELEASE_"


# Time a content-processing attempt spends outside keyframe extraction and ASR:
# object download, CLIP/OCR/detection inference and artifact persistence.
CONTENT_HANDLER_OTHER_STAGES_SECONDS = 60.0


def content_handler_budget_errors(config: "Config") -> List[str]:
    """One content-processing attempt must fit inside the Kafka retry budget.

    The consumer stops retrying a message once another attempt would run past
    90% of max.poll.interval (``KafkaConsumerClient._process_message_with_retries``).
    If a single worst-case attempt does not fit, the partition is rebalanced
    away mid-processing instead of the message being retried or dead-lettered.

    Only the content worker checks this at startup (``validate_content_worker_config``),
    so a content-only setting cannot stop other services. The 60 s for the
    other stages is an allowance, not an enforced timeout (OCR has none).
    """
    model = config.model_config
    worst_case = (
        float(model.keyframe_extraction_deadline_seconds)
        # Audio extraction decodes audio only (~1 s for 300 s of AAC), so it
        # keeps the base timeout rather than the per-media-second scaling.
        + float(model.ffmpeg_timeout_seconds)
        + CONTENT_HANDLER_OTHER_STAGES_SECONDS
    )
    if model.speech_to_text_enabled:
        worst_case += float(model.speech_to_text_timeout_seconds) * max(
            1, int(model.speech_to_text_max_attempts)
        )
    budget = 0.9 * float(config.kafka_config.consumer_max_poll_interval_ms) / 1000.0
    if budget > 0 and worst_case > budget:
        return [
            "Content processing worst case "
            f"({worst_case:.0f}s = MODEL_KEYFRAME_EXTRACTION_DEADLINE_SECONDS "
            "+ MODEL_FFMPEG_TIMEOUT_SECONDS + speech-to-text timeout x attempts "
            f"+ {CONTENT_HANDLER_OTHER_STAGES_SECONDS:.0f}s) exceeds 90% of "
            f"KAFKA_CONSUMER_MAX_POLL_INTERVAL_MS ({budget:.0f}s)"
        ]
    return []


class Config:
    """Main configuration class that combines all configuration sections."""

    def __init__(self, config_file: Optional[str] = None):
        """Initialize configuration from environment variables and optional config file."""
        self.config_file = config_file
        _load_secret_file_env()

        # Load configuration sections
        self.redis_config = RedisConfig()
        self.model_config = ModelConfig()
        self.vector_config = VectorConfig()
        self.recommendation_config = RecommendationConfig()
        self.ranking_config = RankingConfig()
        self.api_config = APIConfig()
        self.cache_config = CacheConfig()
        self.monitoring_config = MonitoringConfig()
        self.data_config = DataConfig()
        self.object_storage_config = ObjectStorageConfig()
        self.kafka_config = KafkaConfig()
        self.feature_pipeline_config = FeaturePipelineConfig()
        self.feature_lake_config = FeatureLakeConfig()
        self.security_config = SecurityConfig()
        self.service_topology_config = ServiceTopologyConfig()
        self.database_config = DatabaseConfig()
        self.model_release_config = ModelReleaseConfig()

        # Load additional config from file if provided
        if config_file and os.path.exists(config_file):
            self._load_config_file(config_file)

        # Set up derived configurations
        self._setup_derived_config()

        # Validate configuration
        self._validate_config()

        logger.info("Configuration loaded successfully")

    def _load_config_file(self, config_file: str):
        """Load additional configuration from JSON file."""
        try:
            with open(config_file, "r") as f:
                file_config = json.load(f)

            # Override default values with file config
            for section, values in file_config.items():
                if hasattr(self, f"{section}_config"):
                    config_obj = getattr(self, f"{section}_config")
                    for key, value in values.items():
                        if hasattr(config_obj, key):
                            setattr(config_obj, key, value)

            logger.info(f"Loaded configuration from {config_file}")

        except Exception as e:
            logger.warning(f"Failed to load config file {config_file}: {e}")

    def _setup_derived_config(self):
        """Set up derived configuration values."""
        # Ensure cache directory exists
        os.makedirs(self.model_config.cache_dir, exist_ok=True)
        os.makedirs(self.data_config.upload_dir, exist_ok=True)
        os.makedirs(self.object_storage_config.download_dir, exist_ok=True)

        if not self.model_config.ranking_model_path:
            self.model_config.ranking_model_path = str(
                Path(self.model_config.cache_dir) / "ranking_model.pt"
            )
        if (
            "VECTOR_INDEX_PATH" not in os.environ
            and self.vector_config.index_path == "/tmp/vector_index.faiss"
        ):
            self.vector_config.index_path = str(
                Path(self.model_config.cache_dir) / "vector_index.faiss"
            )
        if (
            "RECOMMENDATION_CF_INDEX_PATH" not in os.environ
            and self.recommendation_config.cf_index_path == "/tmp/cf_vector_index.faiss"
        ):
            self.recommendation_config.cf_index_path = str(
                Path(self.model_config.cache_dir) / "cf_vector_index.faiss"
            )
        if not self.recommendation_config.sasrec_checkpoint_path:
            self.recommendation_config.sasrec_checkpoint_path = str(
                Path(self.model_config.cache_dir) / "sasrec_model.pt"
            )
        if not self.recommendation_config.sasrec_vocab_path:
            self.recommendation_config.sasrec_vocab_path = str(
                Path(self.model_config.cache_dir) / "sasrec_vocab.json"
            )
        if not self.recommendation_config.sasrec_metadata_path:
            self.recommendation_config.sasrec_metadata_path = str(
                Path(self.model_config.cache_dir) / "sasrec_metadata.json"
            )
        if not self.recommendation_config.swing_itemcf_index_path:
            self.recommendation_config.swing_itemcf_index_path = str(
                Path(self.model_config.cache_dir) / "swing_itemcf.json.gz"
            )

        # Set embedding dimension consistency
        if self.vector_config.embedding_dim != self.model_config.embedding_dim:
            logger.warning("Vector and model embedding dimensions don't match")
            self.vector_config.embedding_dim = self.model_config.embedding_dim

        # Environment-specific overrides. Explicit env values should win over
        # the broad ENVIRONMENT defaults so load-test profiles can suppress
        # third-party debug log storms even when a local .env says development.
        explicit_monitoring_log_level = "MONITORING_LOG_LEVEL" in os.environ
        if os.getenv("ENVIRONMENT") == "production":
            self.api_config.debug = False
            self.api_config.reload = False
            if not explicit_monitoring_log_level:
                self.monitoring_config.log_level = "WARNING"
        elif os.getenv("ENVIRONMENT") == "development":
            self.api_config.debug = True
            self.api_config.reload = True
            if not explicit_monitoring_log_level:
                self.monitoring_config.log_level = "DEBUG"

    def _validate_config(self):
        """Validate configuration values."""
        errors = []

        # Validate weights sum to reasonable values
        total_weight = (
            self.recommendation_config.cf_weight
            + self.recommendation_config.content_weight
            + self.recommendation_config.popularity_weight
        )
        if abs(total_weight - 1.0) > 0.1:
            errors.append(
                f"Recommendation weights should sum to ~1.0, got {total_weight}"
            )

        # Validate cache TTL values
        if self.cache_config.high_activity_ttl >= self.cache_config.low_activity_ttl:
            errors.append("High activity TTL should be less than low activity TTL")

        # Validate batch sizes
        if self.model_config.batch_size <= 0:
            errors.append("Model batch size must be positive")
        if self.model_config.keyframe_sampling_strategy not in {
            "scene_adaptive",
            "uniform",
        }:
            errors.append(
                "Model keyframe sampling strategy must be scene_adaptive or uniform"
            )
        if self.model_config.min_keyframes < 1:
            errors.append("Model minimum keyframes must be positive")
        if self.model_config.min_keyframes > self.model_config.num_keyframes:
            errors.append("Model minimum keyframes must not exceed maximum keyframes")
        if self.model_config.ocr_backend not in {"paddle", "tesseract"}:
            errors.append("Model OCR backend must be paddle or tesseract")
        if self.model_config.content_artifact_format not in {"json", "npz"}:
            errors.append("Model content artifact format must be json or npz")
        elif (
            self.model_config.content_artifact_format == "npz"
            and self.object_storage_config.backend != "s3"
        ):
            # Postgres and Redis then keep only a serving view, so the archive
            # is the only copy of the embeddings: a local file lives in one
            # container and no other service can read it.
            errors.append(
                "MODEL_CONTENT_ARTIFACT_FORMAT=npz requires OBJECT_STORAGE_BACKEND=s3"
            )
        if not 0.0 <= self.model_config.keyframe_scene_threshold <= 1.0:
            errors.append("Model keyframe scene threshold must be between 0.0 and 1.0")
        if self.model_config.keyframe_floor_seconds <= 0:
            errors.append("Model keyframe floor seconds must be positive")
        if self.model_config.keyframe_min_scene_gap_seconds <= 0:
            errors.append("Model keyframe minimum scene gap must be positive")
        if self.model_config.keyframe_dedupe_luma_diff_threshold < 0:
            errors.append(
                "Model keyframe dedupe luma diff threshold must be non-negative"
            )
        if self.model_config.keyframe_dedupe_luma_diff_threshold > 255:
            errors.append(
                "Model keyframe dedupe luma diff threshold must be at most 255"
            )
        if self.model_config.keyframe_min_luma < 0:
            errors.append("Model keyframe minimum luma must be non-negative")
        if self.model_config.keyframe_min_luma > 255:
            errors.append("Model keyframe minimum luma must be at most 255")
        if self.model_config.keyframe_min_blur_laplacian_var < 0:
            errors.append(
                "Model keyframe minimum blur Laplacian variance must be non-negative"
            )
        if self.model_config.ffmpeg_timeout_seconds <= 0:
            errors.append("Model FFmpeg timeout must be positive")
        if self.model_config.ffmpeg_timeout_per_media_second < 0:
            errors.append("Model FFmpeg timeout per media second must be non-negative")
        if self.model_config.ffmpeg_decode_threads < 0:
            errors.append("Model FFmpeg decode threads must be non-negative")
        if self.model_config.keyframe_extraction_deadline_seconds <= 0:
            errors.append("Model keyframe extraction deadline must be positive")
        if self.model_config.speech_to_text_timeout_seconds <= 0:
            errors.append("Speech-to-text timeout must be positive")
        if self.model_config.speech_to_text_max_attempts <= 0:
            errors.append("Speech-to-text max attempts must be positive")
        if self.model_config.speech_to_text_max_transcript_chars <= 0:
            errors.append("Speech-to-text maximum transcript length must be positive")
        if self.kafka_config.consumer_max_poll_interval_ms <= 0:
            errors.append("Kafka consumer maximum poll interval must be positive")
        lane_topics = self.kafka_config.video_processing_consumed_topics()
        if len(set(lane_topics)) != len(lane_topics):
            errors.append(
                "KAFKA_VIDEO_PROCESSING_HIGH_TOPIC, KAFKA_VIDEO_PROCESSING_TOPIC and "
                "KAFKA_VIDEO_PROCESSING_LOW_TOPIC must be three different topics"
            )
        topology = self.service_topology_config
        if (
            topology.interaction_ingest_publish_timeout_ms
            >= topology.proxy_read_timeout_seconds * 1000
        ):
            errors.append(
                "SERVICE_INTERACTION_INGEST_PUBLISH_TIMEOUT_MS must be below "
                "SERVICE_PROXY_READ_TIMEOUT_SECONDS, or the gateway times out "
                "before ingest can answer 503"
            )
        if os.getenv("ENVIRONMENT", "").lower() == "production":
            if not (
                os.getenv("RANKING_VALUE_CURRENCY")
                or os.getenv("RANKING_VALUE_CURRENCY_FILE")
            ):
                errors.append(
                    "RANKING_VALUE_CURRENCY must be explicitly set in production"
                )
            if (
                self.recommendation_config.candidate_fusion_mode == "rrf"
                and self.recommendation_config.candidate_rrf_k != 60
            ):
                errors.append(
                    "retrieval_sources_v1 production RRF requires CANDIDATE_RRF_K=60"
                )
            if not self.model_config.artifact_generation_root:
                errors.append(
                    "MODEL_ARTIFACT_GENERATION_ROOT must be set in production"
                )
            if self.vector_config.bootstrap_mode != "required":
                errors.append(
                    "VECTOR_BOOTSTRAP_MODE=required is mandatory in production"
                )
            if self.model_release_config.gate_mode != "enforced":
                errors.append(
                    "MODEL_RELEASE_GATE_MODE=enforced is mandatory in production"
                )
            if self.recommendation_config.retrieval_training_source != "pit":
                errors.append(
                    "RETRIEVAL_TRAINING_SOURCE=pit is mandatory in production"
                )
            if self.recommendation_config.retrieval_release_gate_mode != "enforced":
                errors.append(
                    "RETRIEVAL_RELEASE_GATE_MODE=enforced is mandatory in production"
                )
            if self.recommendation_config.online_retraining_enabled:
                errors.append(
                    "RECOMMENDATION_ONLINE_RETRAINING_ENABLED=false is mandatory in production"
                )
            if self.feature_lake_config.pit_reader_mode != "streaming":
                errors.append(
                    "FEATURE_LAKE_PIT_READER_MODE=streaming is mandatory in production"
                )
            if "FEATURE_LAKE_PIT_STAGING_MAX_BYTES" not in os.environ:
                errors.append(
                    "FEATURE_LAKE_PIT_STAGING_MAX_BYTES must be explicitly set in production"
                )

        # Validate file paths
        if not os.path.exists(os.path.dirname(self.model_config.cache_dir)):
            try:
                os.makedirs(os.path.dirname(self.model_config.cache_dir), exist_ok=True)
            except Exception as e:
                errors.append(f"Cannot create model cache directory: {e}")

        if self.object_storage_config.backend not in {"local", "s3"}:
            errors.append(
                f"Object storage backend must be 'local' or 's3', got {self.object_storage_config.backend}"
            )
        if self.object_storage_config.backend == "s3":
            if not self.object_storage_config.bucket:
                errors.append(
                    "Object storage bucket is required when OBJECT_STORAGE_BACKEND=s3"
                )
            if self.object_storage_config.max_attempts <= 0:
                errors.append("Object storage max attempts must be positive")
            if os.getenv("ENVIRONMENT", "").lower() == "production":
                if not self.object_storage_config.access_key_id:
                    errors.append(
                        "Object storage access key is required in production when S3 is enabled"
                    )
                if not self.object_storage_config.secret_access_key:
                    errors.append(
                        "Object storage secret key is required in production when S3 is enabled"
                    )
                if self.object_storage_config.access_key_id == "minioadmin":
                    errors.append(
                        "Default MinIO access key is not allowed in production"
                    )
                if self.object_storage_config.secret_access_key == "minioadmin":
                    errors.append(
                        "Default MinIO secret key is not allowed in production"
                    )
        if self.data_config.direct_upload_enabled:
            errors.extend(self._direct_upload_errors())
        if self.security_config.auth_mode not in {
            "disabled",
            "api_key",
            "bearer",
            "api_key_or_bearer",
        }:
            errors.append(
                "Security auth mode must be disabled, api_key, bearer, or api_key_or_bearer"
            )
        if self.database_config.enable and not self.database_config.url:
            errors.append(
                "DATABASE_URL or DATABASE_URL_FILE is required when DATABASE_ENABLE=true"
            )
        if self.feature_lake_config.enabled:
            if not self.feature_lake_config.catalog_uri:
                errors.append(
                    "FEATURE_LAKE_CATALOG_URI is required when FEATURE_LAKE_ENABLED=true"
                )
            if not self.feature_lake_config.warehouse_uri:
                errors.append(
                    "FEATURE_LAKE_WAREHOUSE_URI is required when FEATURE_LAKE_ENABLED=true"
                )
        if self.feature_lake_config.training_source == "pit":
            if not self.feature_lake_config.enabled:
                errors.append(
                    "FEATURE_LAKE_ENABLED=true is required when FEATURE_LAKE_TRAINING_SOURCE=pit"
                )
            if not self.feature_lake_config.ranking_pit_dataset_uri:
                errors.append(
                    "FEATURE_LAKE_RANKING_PIT_DATASET_URI is required when FEATURE_LAKE_TRAINING_SOURCE=pit"
                )
        if self.feature_lake_config.pit_shadow_enabled:
            if not self.feature_lake_config.enabled:
                errors.append(
                    "FEATURE_LAKE_ENABLED=true is required when FEATURE_LAKE_PIT_SHADOW_ENABLED=true"
                )
            if not self.feature_lake_config.ranking_pit_dataset_uri:
                errors.append(
                    "FEATURE_LAKE_RANKING_PIT_DATASET_URI is required when FEATURE_LAKE_PIT_SHADOW_ENABLED=true"
                )
        if self.feature_lake_config.pit_orchestrator_enabled:
            if not self.feature_lake_config.enabled:
                errors.append(
                    "FEATURE_LAKE_ENABLED=true is required when FEATURE_LAKE_PIT_ORCHESTRATOR_ENABLED=true"
                )
            if self.feature_lake_config.training_source != "pit":
                errors.append(
                    "FEATURE_LAKE_TRAINING_SOURCE=pit is required when FEATURE_LAKE_PIT_ORCHESTRATOR_ENABLED=true"
                )
            if not self.feature_lake_config.flink_jobmanager:
                errors.append(
                    "FEATURE_LAKE_FLINK_JOBMANAGER is required when FEATURE_LAKE_PIT_ORCHESTRATOR_ENABLED=true"
                )
            if not self.feature_lake_config.pit_export_uri:
                errors.append(
                    "FEATURE_LAKE_PIT_EXPORT_URI is required when FEATURE_LAKE_PIT_ORCHESTRATOR_ENABLED=true"
                )
        if self.feature_lake_config.iceberg_maintenance_enabled:
            if not self.feature_lake_config.enabled:
                errors.append(
                    "FEATURE_LAKE_ENABLED=true is required when FEATURE_LAKE_ICEBERG_MAINTENANCE_ENABLED=true"
                )
            if not self.feature_lake_config.flink_jobmanager:
                errors.append(
                    "FEATURE_LAKE_FLINK_JOBMANAGER is required when Iceberg maintenance is enabled"
                )
        if (
            self.ranking_config.runtime_auth_mode == "required"
            and not self.security_config.internal_service_key
        ):
            errors.append(
                "SECURITY_INTERNAL_SERVICE_KEY or SECURITY_INTERNAL_SERVICE_KEY_FILE is required when RANKING_RUNTIME_AUTH_MODE=required"
            )

        if os.getenv("ENVIRONMENT", "").lower() == "production":
            if self.security_config.auth_mode == "disabled":
                errors.append(
                    "SECURITY_AUTH_MODE=disabled is not allowed in production"
                )
            if (
                self.security_config.auth_mode in {"api_key", "api_key_or_bearer"}
                and not self.api_config.api_key
            ):
                errors.append(
                    "API_API_KEY or API_API_KEY_FILE is required in production"
                )
            if self.security_config.auth_mode in {"bearer", "api_key_or_bearer"} and (
                self.security_config.oidc_enabled
            ):
                if not self.security_config.oidc_issuer:
                    errors.append("SECURITY_OIDC_ISSUER is required for bearer auth in production")
                if not self.security_config.oidc_audience:
                    errors.append(
                        "SECURITY_OIDC_AUDIENCE is required for bearer auth in production"
                    )
                if not self.security_config.oidc_jwks_url:
                    errors.append(
                        "SECURITY_OIDC_JWKS_URL is required for bearer auth in production"
                    )
                if self.security_config.jwt_shared_secret:
                    errors.append(
                        "SECURITY_JWT_SHARED_SECRET is for local/test only; use JWKS in production"
                    )
            if not self.security_config.internal_service_key:
                errors.append(
                    "SECURITY_INTERNAL_SERVICE_KEY or SECURITY_INTERNAL_SERVICE_KEY_FILE is required in production"
                )
            if self.security_config.internal_service_key == "change-me-in-production":
                errors.append(
                    "Default internal service key is not allowed in production"
                )
            if self.ranking_config.runtime_auth_mode == "disabled":
                errors.append(
                    "RANKING_RUNTIME_AUTH_MODE=disabled is not allowed in production; use permissive or required"
                )
            if not self.redis_config.password:
                errors.append(
                    "REDIS_PASSWORD or REDIS_PASSWORD_FILE is required in production"
                )
            if self.redis_config.cache_host and not (
                self.redis_config.cache_password or self.redis_config.password
            ):
                errors.append(
                    "REDIS_CACHE_PASSWORD, REDIS_CACHE_PASSWORD_FILE, or REDIS_PASSWORD is required in production when cache Redis is separate"
                )
            if "video_commerce:video_commerce@" in self.database_config.url:
                errors.append(
                    "Default Postgres credentials are not allowed in production"
                )

        if errors:
            logger.error("Configuration validation failed:")
            for error in errors:
                logger.error(f"  - {error}")
            raise ValueError("Invalid configuration")

    def _direct_upload_errors(self) -> List[str]:
        data = self.data_config
        errors = []
        if self.object_storage_config.backend != "s3":
            errors.append(
                "DATA_DIRECT_UPLOAD_ENABLED=true requires OBJECT_STORAGE_BACKEND=s3"
            )
        if data.max_file_size > S3_MAX_COPY_OBJECT_BYTES:
            errors.append(
                "DATA_DIRECT_UPLOAD_ENABLED=true requires DATA_MAX_FILE_SIZE <= 5 GiB: "
                "/complete copies the object with a single S3 CopyObject"
            )
        if (
            not DIRECT_UPLOAD_MIN_URL_TTL_SECONDS
            <= data.direct_upload_url_ttl_seconds
            <= 43200
        ):
            errors.append(
                "DATA_DIRECT_UPLOAD_URL_TTL_SECONDS must be between "
                f"{DIRECT_UPLOAD_MIN_URL_TTL_SECONDS} and 43200"
            )
        if data.direct_upload_complete_grace_seconds < 0:
            errors.append("DATA_DIRECT_UPLOAD_COMPLETE_GRACE_SECONDS must be >= 0")
        if (
            data.direct_upload_url_ttl_seconds
            + data.direct_upload_complete_grace_seconds
            >= DIRECT_UPLOAD_INCOMING_EXPIRY_SECONDS
        ):
            errors.append(
                "DATA_DIRECT_UPLOAD_URL_TTL_SECONDS + "
                "DATA_DIRECT_UPLOAD_COMPLETE_GRACE_SECONDS must be under one day: "
                "the incoming/ lifecycle rule deletes uploads after a day"
            )
        if data.direct_upload_max_pending_per_user < 1:
            errors.append("DATA_DIRECT_UPLOAD_MAX_PENDING_PER_USER must be >= 1")
        public_endpoint = self.object_storage_config.public_endpoint_url
        if public_endpoint:
            parsed = urlparse(public_endpoint)
            if parsed.scheme not in {"http", "https"} or not parsed.netloc:
                errors.append(
                    "OBJECT_STORAGE_PUBLIC_ENDPOINT_URL must be an http(s) URL, "
                    "for example http://127.0.0.1:9000"
                )
        return errors

    def get_redis_url(self) -> str:
        """Get Redis connection URL."""
        auth = f":{self.redis_config.password}@" if self.redis_config.password else ""
        return f"redis://{auth}{self.redis_config.host}:{self.redis_config.port}/{self.redis_config.db}"

    def get_model_device(self) -> str:
        """Get the appropriate device for ML models."""
        if self.model_config.device == "auto":
            try:
                import torch

                return (
                    "cuda"
                    if torch.cuda.is_available() and self.model_config.enable_gpu
                    else "cpu"
                )
            except ImportError:
                return "cpu"
        return self.model_config.device

    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary (for logging/debugging)."""
        config_dict = {}
        for attr_name in dir(self):
            if attr_name.endswith("_config") and not attr_name.startswith("_"):
                config_obj = getattr(self, attr_name)
                if hasattr(config_obj, "__dict__"):
                    config_dict[attr_name] = config_obj.__dict__.copy()
                    # Remove sensitive information
                    if "password" in config_dict[attr_name]:
                        config_dict[attr_name]["password"] = "***"
                    if "api_key" in config_dict[attr_name]:
                        config_dict[attr_name]["api_key"] = "***"
                    if "internal_service_key" in config_dict[attr_name]:
                        config_dict[attr_name]["internal_service_key"] = "***"
                    if "secret_access_key" in config_dict[attr_name]:
                        config_dict[attr_name]["secret_access_key"] = "***"
                    if "access_key_id" in config_dict[attr_name]:
                        config_dict[attr_name]["access_key_id"] = "***"
                    if "jwt_shared_secret" in config_dict[attr_name]:
                        config_dict[attr_name]["jwt_shared_secret"] = "***"

        return config_dict

    @property
    def model_version(self) -> str:
        """Get model version string."""
        return "v1.0.0"

    @property
    def load_sample_data(self) -> bool:
        """Whether to load sample data on startup."""
        return self.data_config.load_sample_data and not os.getenv("NO_SAMPLE_DATA")


# Global configuration instance
_config_instance: Optional[Config] = None


def get_config(config_file: Optional[str] = None) -> Config:
    """Get the global configuration instance."""
    global _config_instance

    if _config_instance is None:
        # Look for config file in standard locations
        if config_file is None:
            for path in [
                "config.json",
                "config/config.json",
                "/etc/recommender/config.json",
            ]:
                if os.path.exists(path):
                    config_file = path
                    break

        _config_instance = Config(config_file)

    return _config_instance


def reset_config():
    """Reset the global configuration instance (useful for testing)."""
    global _config_instance
    _config_instance = None


# Convenience function for getting specific config sections
def get_redis_config() -> RedisConfig:
    """Get Redis configuration."""
    return get_config().redis_config


def get_model_config() -> ModelConfig:
    """Get model configuration."""
    return get_config().model_config


def get_api_config() -> APIConfig:
    """Get API configuration."""
    return get_config().api_config


def get_kafka_config() -> KafkaConfig:
    """Get Kafka configuration."""
    return get_config().kafka_config


def get_database_config() -> DatabaseConfig:
    """Get database configuration."""
    return get_config().database_config


# Environment detection
def is_production() -> bool:
    """Check if running in production environment."""
    return os.getenv("ENVIRONMENT", "").lower() == "production"


def is_development() -> bool:
    """Check if running in development environment."""
    return os.getenv("ENVIRONMENT", "").lower() in ("development", "dev", "")


def is_testing() -> bool:
    """Check if running in test environment."""
    return os.getenv("ENVIRONMENT", "").lower() in ("test", "testing")
