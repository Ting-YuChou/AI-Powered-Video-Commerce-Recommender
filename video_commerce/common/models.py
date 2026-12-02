"""
AI-Powered Video Commerce Recommender - Data Models
===================================================

This module contains all Pydantic models used for API request/response validation,
data serialization, and internal data structures throughout the system.
"""

from __future__ import annotations

try:
    from pydantic.v1 import BaseModel, Field, root_validator, validator
except ImportError:
    from pydantic import BaseModel, Field, root_validator, validator
from typing import List, Dict, Optional, Any, Union, TYPE_CHECKING
from enum import Enum
import json
import time
import math
from uuid import UUID


# Public identifiers flow into Redis keys and SCAN patterns ("rc:{user_id}:*"),
# Postgres VARCHAR columns and Kafka keys. User IDs exclude ":" so one user's
# key prefix cannot cover another's; no ID may carry glob metacharacters,
# whitespace or control characters. \Z, not $, so a trailing newline is rejected.
USER_ID_PATTERN = r"^[A-Za-z0-9._@-]{1,255}\Z"
CATALOG_ID_PATTERN = r"^[A-Za-z0-9._:@/+-]{1,255}\Z"

# Client-supplied context is copied into the outbox, Kafka and feature
# snapshots; bound it so one request cannot produce a multi-megabyte event.
CONTEXT_MAX_BYTES = 8192
CONTEXT_MAX_KEYS = 64
CONTEXT_MAX_DEPTH = 3


def _context_shape(value: Any, depth: int) -> int:
    """Return the number of mapping keys, enforcing the nesting limit."""
    if isinstance(value, dict):
        if depth > CONTEXT_MAX_DEPTH:
            raise ValueError(f"context nesting exceeds {CONTEXT_MAX_DEPTH} levels")
        return len(value) + sum(_context_shape(item, depth + 1) for item in value.values())
    if isinstance(value, (list, tuple)):
        if depth > CONTEXT_MAX_DEPTH:
            raise ValueError(f"context nesting exceeds {CONTEXT_MAX_DEPTH} levels")
        return sum(_context_shape(item, depth + 1) for item in value)
    return 0


def validate_bounded_context(value: Dict[str, Any]) -> Dict[str, Any]:
    """Reject (not truncate) oversized context, so idempotency hashes stay stable."""
    if _context_shape(value, 1) > CONTEXT_MAX_KEYS:
        raise ValueError(f"context has more than {CONTEXT_MAX_KEYS} keys")
    encoded = json.dumps(value, separators=(",", ":"), default=str)
    if len(encoded.encode("utf-8")) > CONTEXT_MAX_BYTES:
        raise ValueError(f"context exceeds {CONTEXT_MAX_BYTES} bytes")
    return value


# Enums for categorical fields
class InteractionType(str, Enum):
    """User interaction types with products."""

    VIEW = "view"
    CLICK = "click"
    PURCHASE = "purchase"
    ADD_TO_CART = "add_to_cart"
    REMOVE_FROM_CART = "remove_from_cart"
    FAVORITE = "favorite"
    SHARE = "share"


class ContentStatus(str, Enum):
    """Content processing status."""

    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class HealthStatus(str, Enum):
    """System health status."""

    HEALTHY = "healthy"
    DEGRADED = "degraded"
    UNHEALTHY = "unhealthy"


# Request Models
class RecommendationRequest(BaseModel):
    """Request model for product recommendations."""

    user_id: str = Field(
        ...,
        min_length=1,
        max_length=255,
        regex=USER_ID_PATTERN,
        description="Unique user identifier",
    )
    content_id: Optional[str] = Field(
        None,
        min_length=1,
        max_length=255,
        regex=CATALOG_ID_PATTERN,
        description="Video content identifier",
    )
    context: Dict[str, Any] = Field(
        default_factory=dict, description="Additional context"
    )
    k: int = Field(10, ge=1, le=100, description="Number of recommendations to return")

    _bounded_context = validator("context", allow_reuse=True)(validate_bounded_context)

    # Context field examples
    class Config:
        schema_extra = {
            "example": {
                "user_id": "user_12345",
                "content_id": "video_67890",
                "context": {
                    "device": "mobile",
                    "time_of_day": "evening",
                    "location": "home",
                    "session_id": "sess_abc123",
                },
                "k": 10,
            }
        }


class UserInteractionRequest(BaseModel):
    """Request model for logging user interactions."""

    event_id: Optional[UUID] = Field(
        None, description="Stable client event identifier reused across retries"
    )
    user_id: str = Field(
        ...,
        min_length=1,
        max_length=255,
        regex=USER_ID_PATTERN,
        description="Unique user identifier",
    )
    product_id: str = Field(
        ...,
        min_length=1,
        max_length=255,
        regex=CATALOG_ID_PATTERN,
        description="Product identifier",
    )
    action: InteractionType = Field(..., description="Type of interaction")
    context: Dict[str, Any] = Field(
        default_factory=dict, description="Interaction context"
    )

    _bounded_context = validator("context", allow_reuse=True)(validate_bounded_context)
    event_time: Optional[float] = Field(
        None,
        description="Client event time as a Unix timestamp; bounded by the ingest service",
    )
    timestamp: Optional[float] = Field(
        None,
        description="Deprecated alias for event_time, retained for backwards compatibility",
    )

    @root_validator
    def normalize_event_time_aliases(cls, values):
        event_time = values.get("event_time")
        timestamp = values.get("timestamp")
        if event_time is not None and timestamp is not None:
            if float(event_time) != float(timestamp):
                raise ValueError(
                    "event_time and timestamp must match when both are provided"
                )
        resolved = event_time if event_time is not None else timestamp
        if resolved is None:
            resolved = time.time()
        resolved = float(resolved)
        values["event_time"] = resolved
        # Keep the legacy attribute available to existing internal callers.
        values["timestamp"] = resolved
        return values

    class Config:
        schema_extra = {
            "example": {
                "user_id": "user_12345",
                "product_id": "prod_67890",
                "action": "click",
                "context": {
                    "recommendation_position": 2,
                    "page": "video_recommendations",
                    "session_id": "sess_abc123",
                },
            }
        }


class ViewedImpressionItem(BaseModel):
    event_id: UUID = Field(..., description="Stable per-item viewport event ID")
    product_id: str = Field(
        ..., min_length=1, max_length=255, regex=CATALOG_ID_PATTERN
    )
    position: int = Field(..., ge=1, le=1000)


class ViewedImpressionRequest(BaseModel):
    impression_id: UUID
    viewed_at: float
    items: List[ViewedImpressionItem] = Field(..., min_items=1, max_items=100)
    context: Dict[str, Any] = Field(default_factory=dict)

    _bounded_context = validator("context", allow_reuse=True)(validate_bounded_context)

    @validator("items")
    def reject_duplicate_item_event_ids(cls, items):
        seen = set()
        for item in items:
            if item.event_id in seen:
                raise ValueError(f"duplicate item event_id: {item.event_id}")
            seen.add(item.event_id)
        return items


# Response Models
class ProductRecommendation(BaseModel):
    """Single product recommendation item."""

    product_id: str = Field(..., description="Unique product identifier")
    title: str = Field(..., description="Product title")
    description: Optional[str] = Field(None, description="Product description")
    price: float = Field(..., ge=0, description="Product price")
    currency: str = Field("USD", description="Currency code")
    image_url: Optional[str] = Field(None, description="Product image URL")
    image_storage_uri: Optional[str] = Field(
        None, description="Internal durable object-storage URI for product imagery"
    )
    image_sha256: Optional[str] = Field(
        None, description="SHA-256 of the durable product image object"
    )
    category: Optional[str] = Field(None, description="Product category")
    brand: Optional[str] = Field(None, description="Product brand")
    rating: Optional[float] = Field(
        None, ge=0, le=5, description="Product rating (0-5)"
    )
    confidence_score: float = Field(
        ..., ge=0, le=1, description="Recommendation confidence"
    )
    ranking_score: float = Field(..., description="Internal ranking score")
    raw_ranking_score: Optional[float] = Field(
        None, description="Model ranking score before the canonical serving policy"
    )
    ctcvr: Optional[float] = Field(
        None, description="Predicted click-through conversion"
    )
    predicted_value: Optional[float] = Field(
        None, description="Inverse-transformed predicted business value"
    )
    score_policy_version: Optional[str] = Field(
        None, description="Canonical serving score policy version"
    )
    reason: Optional[str] = Field(None, description="Recommendation explanation")

    @validator("price", pre=True, always=True)
    def validate_price(cls, v):
        """Validate price is positive."""
        if v < 0:
            raise ValueError("Price must be non-negative")
        return round(float(v), 2)

    @validator("confidence_score", pre=True, always=True)
    def validate_confidence_score(cls, v):
        """Validate confidence score range."""
        score = float(v)
        if not (0 <= score <= 1):
            raise ValueError("Confidence score must be between 0 and 1")
        return score

    class Config:
        schema_extra = {
            "example": {
                "product_id": "prod_12345",
                "title": "Wireless Bluetooth Headphones",
                "description": "High-quality wireless headphones with noise cancellation",
                "price": 129.99,
                "currency": "USD",
                "image_url": "https://example.com/product_image.jpg",
                "category": "Electronics",
                "brand": "AudioTech",
                "rating": 4.5,
                "confidence_score": 0.85,
                "ranking_score": 0.92,
                "reason": "Based on your interest in audio products",
            }
        }


class RecommendationResponse(BaseModel):
    """Response model for product recommendations."""

    user_id: str = Field(..., description="User ID from request")
    recommendations: List[ProductRecommendation] = Field(
        ..., description="List of recommendations"
    )
    metadata: Dict[str, Any] = Field(..., description="Response metadata")

    class Config:
        schema_extra = {
            "example": {
                "user_id": "user_12345",
                "recommendations": [
                    {
                        "product_id": "prod_12345",
                        "title": "Wireless Headphones",
                        "price": 129.99,
                        "confidence_score": 0.85,
                        "ranking_score": 0.92,
                    }
                ],
                "metadata": {
                    "total_candidates": 1000,
                    "response_time_ms": 145,
                    "model_version": "v1.0.0",
                },
            }
        }


class ContentUploadResponse(BaseModel):
    """Response model for content upload."""

    content_id: str = Field(..., description="Generated content identifier")
    filename: str = Field(..., description="Original filename")
    size_bytes: int = Field(..., description="File size in bytes")
    status: ContentStatus = Field(..., description="Processing status")
    message: str = Field(..., description="Status message")
    upload_timestamp: float = Field(
        default_factory=time.time, description="Upload timestamp"
    )

    class Config:
        schema_extra = {
            "example": {
                "content_id": "content_1642123456_video.mp4",
                "filename": "product_demo.mp4",
                "size_bytes": 15728640,
                "status": "processing",
                "message": "Content uploaded successfully. Processing in background.",
                "upload_timestamp": 1642123456.789,
            }
        }


class AnalyticsResponse(BaseModel):
    """Response model for system analytics."""

    total_users: int = Field(..., description="Total number of users")
    total_recommendations: int = Field(..., description="Total recommendations served")
    total_interactions: int = Field(..., description="Total user interactions")
    average_response_time_ms: float = Field(
        ..., description="Average API response time"
    )
    recommendation_accuracy: Dict[str, float] = Field(
        ..., description="Accuracy metrics"
    )
    top_categories: List[Dict[str, Any]] = Field(
        ..., description="Most popular categories"
    )
    daily_stats: List[Dict[str, Any]] = Field(..., description="Daily statistics")

    class Config:
        schema_extra = {
            "example": {
                "total_users": 50000,
                "total_recommendations": 1000000,
                "total_interactions": 250000,
                "average_response_time_ms": 185.5,
                "recommendation_accuracy": {"ctr": 0.12, "conversion_rate": 0.034},
                "top_categories": [
                    {"category": "Electronics", "count": 15000},
                    {"category": "Fashion", "count": 12000},
                ],
                "daily_stats": [
                    {
                        "date": "2024-01-01",
                        "recommendations": 8500,
                        "interactions": 2100,
                    }
                ],
            }
        }


# Health Check Models
class ComponentHealth(BaseModel):
    """Health status of individual system component."""

    status: HealthStatus = Field(..., description="Component health status")
    response_time_ms: Optional[float] = Field(
        None, description="Component response time"
    )
    error_message: Optional[str] = Field(None, description="Error details if unhealthy")
    last_check: float = Field(
        default_factory=time.time, description="Last health check timestamp"
    )


class UploadLimitsResponse(BaseModel):
    """Upload constraints the gateway enforces for POST /api/content/upload."""

    max_file_size: int = Field(..., gt=0, description="Maximum upload size in bytes")
    allowed_extensions: List[str] = Field(
        ..., description="Lowercase file extensions, including the leading dot"
    )
    allowed_mime_types: List[str] = Field(
        ..., description="Lowercase MIME types accepted for the uploaded file part"
    )
    direct_upload_enabled: bool = Field(
        False,
        description="Whether POST /api/content/uploads (direct upload) is offered",
    )


class DirectUploadRequest(BaseModel):
    """Body of POST /api/content/uploads: reserve a direct upload to storage."""

    filename: str = Field(..., min_length=1, max_length=1024)
    content_type: str = Field(..., min_length=1, max_length=255)
    size_bytes: int = Field(..., gt=0, description="Exact size of the file in bytes")
    priority: str = Field("normal", description="low, normal, or high")
    user_id: Optional[str] = Field(
        None,
        min_length=1,
        max_length=255,
        regex=USER_ID_PATTERN,
        description="Owner of the upload; defaults to the bearer token subject",
    )


class HealthResponse(BaseModel):
    """Complete system health check response."""

    status: HealthStatus = Field(..., description="Overall system health")
    components: Dict[str, ComponentHealth] = Field(
        ..., description="Individual component health"
    )
    timestamp: float = Field(
        default_factory=time.time, description="Health check timestamp"
    )
    version: str = Field("1.0.0", description="System version")
    uptime_seconds: Optional[float] = Field(
        None, description="System uptime in seconds"
    )

    class Config:
        schema_extra = {
            "example": {
                "status": "healthy",
                "components": {
                    "redis": {
                        "status": "healthy",
                        "response_time_ms": 2.1,
                        "last_check": 1642123456.789,
                    },
                    "content_processor": {
                        "status": "healthy",
                        "response_time_ms": 45.2,
                        "last_check": 1642123456.789,
                    },
                },
                "timestamp": 1642123456.789,
                "version": "1.0.0",
                "uptime_seconds": 86400.0,
            }
        }


# Internal Data Models
class UserFeatures(BaseModel):
    """User feature representation for ML models."""

    user_id: str = Field(..., description="User identifier")
    total_interactions: int = Field(0, description="Total user interactions")
    avg_session_length: float = Field(
        0.0, description="Average session length in seconds"
    )
    preferred_categories: List[str] = Field(
        default_factory=list, description="Preferred product categories"
    )
    price_sensitivity: float = Field(
        0.5, ge=0, le=1, description="Price sensitivity score"
    )
    click_through_rate: float = Field(0.0, ge=0, le=1, description="Historical CTR")
    conversion_rate: float = Field(
        0.0, ge=0, le=1, description="Historical conversion rate"
    )
    last_active: float = Field(
        default_factory=time.time, description="Last activity timestamp"
    )
    demographics: Dict[str, Any] = Field(
        default_factory=dict, description="User demographics"
    )


class AudioFeatures(BaseModel):
    """Speech and audio metadata extracted from uploaded video content."""

    has_audio: bool = Field(
        False, description="Whether the media reports an audio stream"
    )
    audio_length: Optional[float] = Field(None, description="Audio duration in seconds")
    audio_transcript: Optional[str] = Field(
        None, description="Speech-to-text transcript"
    )
    transcription_status: str = Field(
        "not_attempted", description="ASR processing outcome"
    )
    alignment_status: str = Field(
        "not_attempted", description="Forced-alignment processing outcome"
    )
    asr_segments: List[Dict[str, Any]] = Field(
        default_factory=list,
        description="Timestamped ASR text segments and frozen text embeddings",
    )
    asr_model: Optional[str] = Field(None, description="ASR model identifier")
    speech_detected: Optional[bool] = Field(
        None, description="Whether non-empty speech was transcribed"
    )
    transcription_time_seconds: Optional[float] = Field(
        None, description="Audio extraction and ASR latency in seconds"
    )
    speech_categories: List[str] = Field(
        default_factory=list,
        description="Canonical commerce categories inferred from speech",
    )
    audio_sentiment: Optional[float] = Field(
        None, description="Optional imported audio sentiment feature"
    )

    class Config:
        extra = "allow"


class ContentFeatures(BaseModel):
    """Content feature representation extracted from videos."""

    content_id: str = Field(..., description="Content identifier")
    visual_embedding: List[float] = Field(..., description="CLIP visual embedding")
    frame_embeddings: List[List[float]] = Field(
        default_factory=list, description="Ordered normalized CLIP frame embeddings"
    )
    frame_timestamps_seconds: List[float] = Field(
        default_factory=list, description="Timestamp aligned with each frame embedding"
    )
    retrieval_visual_embedding: List[float] = Field(
        default_factory=list,
        description="Attention-pooled visual query in the frozen CLIP image space",
    )
    retrieval_model_version: Optional[str] = Field(
        None, description="Visual retrieval attention checkpoint version"
    )
    retrieval_product_index_version: Optional[str] = Field(
        None, description="Compatible product CLIP index version"
    )
    retrieval_clip_model: Optional[str] = Field(
        None, description="Frozen CLIP model used for the retrieval query"
    )
    retrieval_clip_revision: Optional[str] = Field(
        None, description="Pinned CLIP revision used for the retrieval query"
    )
    ocr_tracks: List[Dict[str, Any]] = Field(
        default_factory=list, description="Temporally deduplicated OCR regions"
    )
    modality_status: Dict[str, str] = Field(
        default_factory=dict,
        description=(
            "Per-modality extraction outcome (clip, ocr, object_detection): "
            "completed, degraded, failed, zero_norm, or skipped"
        ),
    )
    multimodal_schema_version: str = Field(
        "temporal_multimodal_v2", description="Content feature contract version"
    )
    text_embedding_model: Optional[str] = Field(
        None, description="Frozen multilingual text embedding model identifier"
    )
    text_embedding_revision: Optional[str] = Field(
        None, description="Pinned multilingual text embedding model revision"
    )
    artifact_uri: Optional[str] = Field(
        None, description="Immutable content feature artifact URI"
    )
    artifact_sha256: Optional[str] = Field(
        None, description="Immutable content feature artifact SHA-256"
    )
    artifact_schema_version: Optional[str] = Field(
        None, description="Immutable artifact encoding schema"
    )
    artifact_created_at: Optional[float] = Field(
        None, description="Immutable artifact creation time"
    )
    heavy_fields_externalized: bool = Field(
        False,
        description=(
            "Serving view: frame embeddings, frame timestamps, and OCR/ASR text "
            "embeddings were left out; the artifact holds the full features"
        ),
    )
    audio_features: Optional[AudioFeatures] = Field(
        None, description="Audio analysis features"
    )
    text_features: Optional[Dict[str, Any]] = Field(
        None, description="Extracted text features"
    )
    duration_seconds: Optional[float] = Field(None, description="Video duration")
    detected_objects: List[str] = Field(
        default_factory=list, description="Detected objects in video"
    )
    extracted_text: List[str] = Field(
        default_factory=list, description="OCR extracted text"
    )
    product_mentions: List[str] = Field(
        default_factory=list, description="Mentioned products"
    )
    category_scores: Dict[str, float] = Field(
        default_factory=dict, description="Content category scores"
    )
    processing_time: Optional[float] = Field(
        None, description="Processing time in seconds"
    )
    created_at: float = Field(
        default_factory=time.time, description="Feature extraction timestamp"
    )


class ContentFeaturesServingViewError(ValueError):
    """Full content features were needed, but a serving view was given."""


def require_full_content_features(features: Any, purpose: str) -> None:
    """Refuse a serving view where frame, OCR, or ASR embeddings are read.

    A serving view keeps the fields online serving reads and leaves the heavy
    ones in the immutable artifact. Its empty lists do not mean the video had
    no frames or text, so code that reads them must load the artifact instead.
    """
    if getattr(features, "heavy_fields_externalized", False):
        raise ContentFeaturesServingViewError(
            f"{purpose} needs the full content features; "
            f"{getattr(features, 'content_id', '?')} is a serving view "
            "(load its artifact)"
        )


# Features published as this archive are stored in Postgres and Redis as a
# serving view: the archive keeps the embeddings the view leaves out.
CONTENT_ARTIFACT_SCHEMA_VERSION_V4 = "content_feature_artifact_v4"


def _references_v4_artifact(
    uri: Any, sha256: Any, schema_version: Any, created_at: Any
) -> bool:
    return bool(
        uri
        and sha256
        and created_at is not None
        and schema_version == CONTENT_ARTIFACT_SCHEMA_VERSION_V4
    )


def _without_text_embeddings(items: Any) -> List[Any]:
    return [
        {key: value for key, value in item.items() if key != "text_embedding"}
        if isinstance(item, dict)
        else item
        for item in items or []
    ]


def stored_as_serving_view(features: Any) -> bool:
    """Whether these full features are stored as a serving view.

    Only features whose immutable artifact is a v4 archive, which is written
    once ``MODEL_CONTENT_ARTIFACT_FORMAT=npz`` is set. Features with a JSON
    artifact, or none (no object storage), are stored whole.
    """
    return not getattr(features, "heavy_fields_externalized", False) and (
        _references_v4_artifact(
            getattr(features, "artifact_uri", None),
            getattr(features, "artifact_sha256", None),
            getattr(features, "artifact_schema_version", None),
            getattr(features, "artifact_created_at", None),
        )
    )


def content_serving_view(features: "ContentFeatures") -> "ContentFeatures":
    """The features as Postgres and Redis store them.

    For features with a v4 artifact, a serving view: no frame embeddings,
    frame timestamps, or OCR/ASR text embeddings. Everything serving reads
    stays, as do the OCR and ASR text and timings. Other features are
    returned unchanged.
    """
    if not stored_as_serving_view(features):
        return features
    audio = features.audio_features
    return features.copy(
        update={
            "frame_embeddings": [],
            "frame_timestamps_seconds": [],
            "ocr_tracks": _without_text_embeddings(features.ocr_tracks),
            "audio_features": (
                audio.copy(
                    update={
                        "asr_segments": _without_text_embeddings(audio.asr_segments)
                    }
                )
                if audio is not None
                else None
            ),
            "heavy_fields_externalized": True,
        }
    )


def content_serving_view_fields(fields: Dict[str, Any]) -> Dict[str, Any]:
    """``content_serving_view`` for the field dict the durable row stores."""
    if fields.get("heavy_fields_externalized") or not _references_v4_artifact(
        fields.get("artifact_uri"),
        fields.get("artifact_sha256"),
        fields.get("artifact_schema_version"),
        fields.get("artifact_created_at"),
    ):
        return fields
    view = dict(fields)
    view["frame_embeddings"] = []
    view["frame_timestamps_seconds"] = []
    view["ocr_tracks"] = _without_text_embeddings(fields.get("ocr_tracks"))
    audio = fields.get("audio_features")
    if isinstance(audio, dict):
        view["audio_features"] = {
            **audio,
            "asr_segments": _without_text_embeddings(audio.get("asr_segments")),
        }
    view["heavy_fields_externalized"] = True
    return view


class RealtimeWindowFeatures(BaseModel):
    """Realtime aggregate features produced by the Flink interaction pipeline."""

    entity_type: str = Field(
        ..., description="Feature entity type: user, product, or category"
    )
    entity_id: str = Field(..., description="Feature entity identifier")
    window: str = Field(..., description="Window label, such as 5m, 1h, or 24h")
    views: int = Field(0, ge=0, description="View events in the window")
    clicks: int = Field(0, ge=0, description="Click events in the window")
    add_to_cart: int = Field(0, ge=0, description="Add-to-cart events in the window")
    purchases: int = Field(0, ge=0, description="Purchase events in the window")
    total_events: int = Field(
        0, ge=0, description="All interaction events in the window"
    )
    click_through_rate: float = Field(0.0, ge=0, description="Window CTR")
    conversion_rate: float = Field(0.0, ge=0, description="Window CVR")
    window_start: float = Field(0.0, description="Window start timestamp")
    window_end: float = Field(0.0, description="Window end timestamp")


class ProductData(BaseModel):
    """Product catalog data model."""

    product_id: str = Field(..., description="Product identifier")
    title: str = Field(..., description="Product title")
    description: str = Field(..., description="Product description")
    price: float = Field(..., ge=0, description="Product price")
    currency: str = Field("USD", description="Currency code")
    category: str = Field(..., description="Product category")
    brand: str = Field(..., description="Product brand")
    image_url: Optional[str] = Field(None, description="Product image URL")
    rating: Optional[float] = Field(None, ge=0, le=5, description="Product rating")
    num_reviews: Optional[int] = Field(0, description="Number of reviews")
    in_stock: bool = Field(True, description="Stock availability")
    tags: List[str] = Field(default_factory=list, description="Product tags")
    embedding: Optional[List[float]] = Field(
        None, description="Product embedding vector"
    )
    created_at: float = Field(
        default_factory=time.time, description="Product creation timestamp"
    )
    updated_at: float = Field(
        default_factory=time.time, description="Last update timestamp"
    )


class RetrievalSourceSignal(BaseModel):
    """One source-specific candidate observation retained through ranking."""

    raw_source: str = Field(..., description="Original candidate source name")
    raw_score: float = Field(..., description="Uncalibrated source-native score")
    source_rank: int = Field(..., ge=1, description="One-based rank in source pool")
    source_count: int = Field(..., ge=1, description="Source pool size")
    normalized_rank: float = Field(
        ..., ge=0, le=1, description="Rank percentile within source pool"
    )
    reciprocal_rank: float = Field(
        ..., ge=0, description="Reciprocal-rank contribution used by fusion"
    )

    @validator("raw_score")
    def validate_finite_raw_score(cls, value):
        if not math.isfinite(value):
            raise ValueError("retrieval raw score must be finite")
        return value


class CandidateProduct(BaseModel):
    """Candidate product with scores from different sources."""

    product_id: str = Field(..., description="Product identifier")
    collaborative_score: Optional[float] = Field(
        None, description="Collaborative filtering score"
    )
    content_similarity_score: Optional[float] = Field(
        None, description="Content similarity score"
    )
    popularity_score: Optional[float] = Field(
        None, description="Popularity/trending score"
    )
    combined_score: float = Field(0.0, description="Combined candidate score")
    source: str = Field(
        ..., description="Recommendation source (cf, content, trending)"
    )
    retrieval_signals: Dict[str, RetrievalSourceSignal] = Field(
        default_factory=dict,
        description="Versioned source-specific retrieval lineage",
    )
    fusion_policy_version: Optional[str] = Field(
        None, description="Candidate fusion policy used to build the pool"
    )
    source_registry_version: Optional[str] = Field(
        None, description="Canonical source registry used by fusion"
    )
    candidate_pool_position: Optional[int] = Field(
        None, ge=1, description="One-based position after candidate fusion"
    )


class RankingFeatures(BaseModel):
    """Feature vector for ranking model."""

    user_features: Dict[str, float] = Field(..., description="User feature vector")
    product_features: Dict[str, float] = Field(
        ..., description="Product feature vector"
    )
    context_features: Dict[str, float] = Field(
        ..., description="Context feature vector"
    )
    interaction_features: Dict[str, float] = Field(
        ..., description="User-product interaction features"
    )
    candidate_scores: Dict[str, float] = Field(
        ..., description="Candidate generation scores"
    )


class SystemMetrics(BaseModel):
    """System performance and business metrics."""

    api_metrics: Dict[str, Any] = Field(..., description="API performance metrics")
    ml_metrics: Dict[str, Any] = Field(..., description="ML model performance metrics")
    business_metrics: Dict[str, Any] = Field(..., description="Business KPIs")
    resource_metrics: Dict[str, Any] = Field(..., description="System resource usage")
    timestamp: float = Field(default_factory=time.time, description="Metrics timestamp")


class TwoTowerTrainingSample(BaseModel):
    """Structured training sample for the Two-Tower retrieval model."""

    user_id: str = Field(..., description="User identifier")
    positive_item_id: str = Field(
        ..., description="Positively interacted item identifier"
    )
    interaction_weight: float = Field(
        1.0, ge=0, description="Interaction signal weight"
    )
    user_features: Dict[str, float] = Field(
        default_factory=dict, description="User side features"
    )
    item_features: Dict[str, float] = Field(
        default_factory=dict, description="Item side features"
    )
    timestamp: float = Field(
        default_factory=time.time, description="Interaction timestamp"
    )


# Remove these - validators are now in the ProductRecommendation class


# Configuration Models
class RedisConfig(BaseModel):
    """Redis configuration."""

    host: str = Field("localhost", description="Redis host")
    port: int = Field(6379, description="Redis port")
    db: int = Field(0, description="Redis database number")
    password: Optional[str] = Field(None, description="Redis password")
    decode_responses: bool = Field(True, description="Decode responses")
    max_connections: int = Field(100, description="Maximum connections")


class ModelConfig(BaseModel):
    """ML model configuration."""

    clip_model: str = Field(
        "openai/clip-vit-large-patch14", description="CLIP model identifier"
    )
    embedding_dim: int = Field(512, description="Embedding dimension")
    ranking_model_path: Optional[str] = Field(
        None, description="Ranking model file path"
    )
    cache_dir: str = Field("/tmp/models", description="Model cache directory")
    device: str = Field("auto", description="Compute device (cpu/cuda/auto)")
    batch_size: int = Field(32, description="Processing batch size")


# Export all models
__all__ = [
    # Enums
    "InteractionType",
    "ContentStatus",
    "HealthStatus",
    # Request models
    "RecommendationRequest",
    "UserInteractionRequest",
    # Response models
    "ProductRecommendation",
    "RecommendationResponse",
    "ContentUploadResponse",
    "AnalyticsResponse",
    "HealthResponse",
    "ComponentHealth",
    # Internal models
    "UserFeatures",
    "AudioFeatures",
    "ContentFeatures",
    "RealtimeWindowFeatures",
    "ProductData",
    "CandidateProduct",
    "RankingFeatures",
    "SystemMetrics",
    "TwoTowerTrainingSample",
    # Configuration models
    "RedisConfig",
    "ModelConfig",
]
