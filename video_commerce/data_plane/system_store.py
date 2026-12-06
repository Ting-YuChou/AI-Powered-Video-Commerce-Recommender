"""
Durable Postgres-backed system store for operational state and training data.
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import hashlib
import json
import logging
import os
import time
import uuid
from types import SimpleNamespace
from collections import Counter
from collections.abc import Mapping
from typing import (
    Any,
    AsyncIterator,
    Dict,
    Iterable,
    List,
    Optional,
    Sequence,
    Set,
    Tuple,
)

import orjson
from sqlalchemy import (
    BigInteger,
    Boolean,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    JSON,
    SmallInteger,
    String,
    Text,
    and_,
    bindparam,
    cast,
    delete,
    desc,
    event,
    func,
    or_,
    select,
    text,
    tuple_,
    update,
)
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.exc import IntegrityError
from sqlalchemy.exc import TimeoutError as PoolTimeoutError
from sqlalchemy.ext.asyncio import AsyncEngine, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from video_commerce.common.config import DatabaseConfig
from video_commerce.common.models import content_serving_view_fields
from video_commerce.common.content_priority import (
    CONTENT_PRIORITIES,
    content_priority_rank,
    normalize_content_priority,
)
from video_commerce.common.feature_history_contracts import (
    build_catalog_feature_event,
    payload_sha256,
)

logger = logging.getLogger(__name__)

POSITIVE_SEQUENCE_ACTIONS = ("view", "click", "add_to_cart", "purchase")
MAX_REJECTED_CANDIDATE_ITEMS = 50
IMPRESSION_CONTEXT_KEYS = {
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


@dataclass(frozen=True)
class PreparedCatalogActivation:
    activation_id: str
    source_version: str
    expected_count: int
    manifest_hash: str
    snapshot_rows: List[Dict[str, Any]]
    outbox_rows: List[Dict[str, Any]]


CONTENT_UPLOAD_IDEMPOTENCY_INDEX = "ux_content_jobs_user_idempotency_key"


class ContentIdempotencyKeyInUse(Exception):
    """Another content job already owns this (user_id, Idempotency-Key) pair."""


# Direct uploads (migration 014): a reserved job waits in AWAITING_UPLOAD until
# /complete stages it, or the publisher marks it UPLOAD_EXPIRED.
CONTENT_AWAITING_UPLOAD_STATUS = "awaiting_upload"
CONTENT_UPLOAD_EXPIRED_STATUS = "upload_expired"
CONTENT_AWAITING_UPLOAD_INDEX = "ix_content_jobs_awaiting_upload"


class ContentUploadReservationLimit(Exception):
    """The user already has the maximum number of open direct-upload reservations."""


@dataclass(frozen=True)
class PreparedContentTask:
    event_id: str
    content_id: str
    pipeline_version: str
    payload_hash: str
    payload: Dict[str, Any]

    @property
    def priority_rank(self) -> int:
        """Outbox claim order: the lane the task is published to (0 is high)."""
        return content_priority_rank(self.payload.get("priority"))


# migrations/postgres/015_content_priority_lanes.sql
CONTENT_OUTBOX_CLAIM_ORDER_INDEX = "ix_content_task_outbox_claim_order"


async def _database_now(session) -> datetime:
    """Transaction timestamp from Postgres (the clock lease comparisons use)."""
    return (await session.execute(select(func.now()))).scalar_one()


def _content_job_dict(row: "ContentJob") -> Dict[str, Any]:
    return {
        "content_id": row.content_id,
        "filename": row.filename,
        "storage_path": row.storage_path,
        "user_id": row.user_id,
        "priority": row.priority,
        "status": row.status,
        "error_message": row.error_message,
        "payload": row.payload or {},
        "pipeline_version": row.pipeline_version,
        "task_event_id": row.task_event_id,
        "idempotency_key": row.idempotency_key,
        "request_fingerprint": row.request_fingerprint,
        "declared_size_bytes": row.declared_size_bytes,
        "declared_content_type": row.declared_content_type,
        "upload_expires_at": (
            row.upload_expires_at.timestamp() if row.upload_expires_at else None
        ),
        "created_at": row.created_at.timestamp() if row.created_at else None,
        "updated_at": row.updated_at.timestamp() if row.updated_at else None,
    }


def prepare_content_task(
    *,
    content_id: str,
    pipeline_version: str,
    storage_path: str,
    filename: Optional[str],
    user_id: Optional[str],
    priority: str,
    request_id: Optional[str],
    timestamp: float,
) -> PreparedContentTask:
    """Build the stable Kafka task persisted in the content outbox."""
    normalized_content_id = str(content_id or "").strip()
    normalized_pipeline_version = str(pipeline_version or "").strip()
    if not normalized_content_id:
        raise ValueError("content_id must not be blank")
    if not normalized_pipeline_version:
        raise ValueError("pipeline_version must not be blank")
    event_id = uuid.uuid5(
        uuid.NAMESPACE_URL,
        f"video-commerce:content-task:{normalized_content_id}:{normalized_pipeline_version}",
    ).hex
    payload = {
        "schema_version": 1,
        "event_id": event_id,
        "source_event_id": event_id,
        "event_type": "video_processing_task",
        "request_id": request_id,
        "occurred_at": float(timestamp),
        "timestamp": float(timestamp),
        "content_id": normalized_content_id,
        "pipeline_version": normalized_pipeline_version,
        "file_path": storage_path,
        "filename": filename,
        "user_id": user_id,
        "priority": priority,
        "status": "pending",
    }
    return PreparedContentTask(
        event_id=event_id,
        content_id=normalized_content_id,
        pipeline_version=normalized_pipeline_version,
        payload_hash=payload_sha256(payload),
        payload=payload,
    )


def prepare_catalog_activation(
    *,
    source_version: str,
    metadata_map: Mapping[str, Mapping[str, Any]],
    event_time: float,
    available_at: float,
) -> PreparedCatalogActivation:
    """Build deterministic snapshot/outbox rows before opening a DB transaction."""
    normalized_version = str(source_version or "").strip()
    if not normalized_version:
        raise ValueError("source_version must not be blank")
    activation_id = hashlib.sha256(
        f"catalog_activation\x00{normalized_version}".encode("utf-8")
    ).hexdigest()
    snapshot_rows: List[Dict[str, Any]] = []
    outbox_rows: List[Dict[str, Any]] = []
    for product_id in sorted(metadata_map):
        payload = dict(metadata_map[product_id])
        event = build_catalog_feature_event(
            product_id=product_id,
            source_version=normalized_version,
            event_time=event_time,
            available_at=available_at,
            payload=payload,
        )
        event["activation_id"] = activation_id
        snapshot_rows.append(
            {
                "product_id": product_id,
                "snapshot": payload,
                "updated_at": _coerce_datetime(available_at),
            }
        )
        outbox_rows.append(
            {
                "event_id": event["event_id"],
                "activation_id": activation_id,
                "product_id": product_id,
                "payload": event["payload"],
                "payload_hash": event["payload_hash"],
                "event_payload": event,
                "event_time": _coerce_datetime(event_time),
                "available_at": _coerce_datetime(available_at),
            }
        )
    return PreparedCatalogActivation(
        activation_id=activation_id,
        source_version=normalized_version,
        expected_count=len(outbox_rows),
        manifest_hash=payload_sha256(
            {
                "source_version": normalized_version,
                "products": {
                    row["product_id"]: row["snapshot"] for row in snapshot_rows
                },
            }
        ),
        snapshot_rows=snapshot_rows,
        outbox_rows=outbox_rows,
    )


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _coerce_datetime(value: Any) -> Optional[datetime]:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    if isinstance(value, (int, float)):
        return datetime.fromtimestamp(value, tz=timezone.utc)
    if isinstance(value, str):
        try:
            return datetime.fromtimestamp(float(value), tz=timezone.utc)
        except ValueError:
            try:
                parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
            except ValueError:
                return None
            return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)
    return None


def _event_value(event: Any, key: str, default: Any = None) -> Any:
    if isinstance(event, Mapping):
        return event.get(key, default)
    return getattr(event, key, default)


def _event_to_sequence_dict(event: Any) -> Dict[str, Any]:
    occurred_at = (
        _coerce_datetime(_event_value(event, "event_time"))
        or _coerce_datetime(_event_value(event, "occurred_at"))
        or _utc_now()
    )
    return {
        "event_id": _event_value(event, "event_id"),
        "schema_version": int(_event_value(event, "schema_version", 1) or 1),
        "request_id": _event_value(event, "request_id"),
        "user_id": _event_value(event, "user_id"),
        "product_id": _event_value(event, "product_id"),
        "action": _event_value(event, "action"),
        "context": _event_value(event, "context", {}) or {},
        "event_time": occurred_at.timestamp(),
        "timestamp": occurred_at.timestamp(),
        "occurred_at": occurred_at.timestamp(),
    }


def build_chronological_user_sequences(
    events: Iterable[Any],
    *,
    max_events_per_user: int,
    min_sequence_length: int,
) -> Dict[str, List[Dict[str, Any]]]:
    """Build bounded positive product sequences keyed by user id."""
    if max_events_per_user <= 0:
        return {}

    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for event in events:
        user_id = _event_value(event, "user_id")
        product_id = _event_value(event, "product_id")
        action = _event_value(event, "action")
        if not user_id or not product_id or action not in POSITIVE_SEQUENCE_ACTIONS:
            continue
        grouped.setdefault(user_id, []).append(_event_to_sequence_dict(event))

    min_sequence_length = max(1, int(min_sequence_length))
    bounded: Dict[str, List[Dict[str, Any]]] = {}
    for user_id, sequence in grouped.items():
        sequence.sort(
            key=lambda item: (
                float(item.get("occurred_at") or 0.0),
                str(item.get("event_id") or ""),
            )
        )
        sequence = sequence[-max_events_per_user:]
        if len(sequence) >= min_sequence_length:
            bounded[user_id] = sequence
    return bounded


def _interaction_relevance(action: Any) -> float:
    normalized = str(action or "").lower()
    if normalized == "purchase":
        return 4.0
    if normalized == "add_to_cart":
        return 3.0
    if normalized == "click":
        return 2.0
    if normalized == "view":
        return 1.0
    return 0.0


def _first_numeric_value(*values: Any) -> Optional[float]:
    for value in values:
        if value is None:
            continue
        try:
            return float(value)
        except (TypeError, ValueError):
            continue
    return None


def _safe_dict(value: Any) -> Dict[str, Any]:
    return dict(value) if isinstance(value, Mapping) else {}


def _bounded_json_value(value: Any) -> Any:
    if isinstance(value, (str, int, float, bool)) or value is None:
        if isinstance(value, str):
            return value[:512]
        return value
    if isinstance(value, list):
        bounded = []
        for item in value[:20]:
            if isinstance(item, (str, int, float, bool)) or item is None:
                bounded.append(item[:512] if isinstance(item, str) else item)
        return bounded
    return None


def _impression_context_snapshot(context: Any) -> Dict[str, Any]:
    source = _safe_dict(context)
    snapshot: Dict[str, Any] = {}
    for key in IMPRESSION_CONTEXT_KEYS:
        if key not in source:
            continue
        bounded = _bounded_json_value(source.get(key))
        if bounded is not None:
            snapshot[key] = bounded
    return snapshot


def _timestamp(value: Any, fallback: Optional[datetime] = None) -> float:
    coerced = _coerce_datetime(value) or fallback or _utc_now()
    return coerced.timestamp()


def _score_snapshot_from_item(item: Mapping[str, Any]) -> Dict[str, Any]:
    scores = _safe_dict(item.get("scores"))
    for key in (
        "collaborative_score",
        "content_similarity_score",
        "popularity_score",
        "combined_score",
        "ranking_score",
        "confidence_score",
    ):
        if key in item and key not in scores:
            scores[key] = item.get(key)
    return scores


def build_ltr_training_samples_from_impression_records(
    impression_items: Iterable[Mapping[str, Any]],
    interactions: Iterable[Mapping[str, Any]],
    impression_views: Optional[Iterable[Mapping[str, Any]]] = None,
    attribution_window_hours: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Build slate-level ranking samples with no-click negatives."""
    impression_items = list(impression_items)
    impression_times = {
        str(item.get("impression_id") or "").strip(): _coerce_datetime(
            item.get("created_at")
        )
        for item in impression_items
    }
    strongest_interactions: Dict[tuple[str, str, str], Mapping[str, Any]] = {}
    for interaction in interactions:
        context = _safe_dict(interaction.get("context"))
        impression_id = str(context.get("impression_id") or "").strip()
        product_id = str(interaction.get("product_id") or "").strip()
        user_id = str(interaction.get("user_id") or "").strip()
        if not impression_id or not product_id or not user_id:
            continue
        if attribution_window_hours is not None:
            impression_time = impression_times.get(impression_id)
            interaction_time = _coerce_datetime(
                interaction.get("occurred_at") or interaction.get("event_time")
            )
            if (
                impression_time is None
                or interaction_time is None
                or interaction_time < impression_time
                or interaction_time
                > impression_time + timedelta(hours=attribution_window_hours)
            ):
                continue
        key = (impression_id, product_id, user_id)
        previous = strongest_interactions.get(key)
        if previous is None or _interaction_relevance(
            interaction.get("action")
        ) >= _interaction_relevance(previous.get("action")):
            strongest_interactions[key] = interaction

    viewed_keys = None
    if impression_views is not None:
        viewed_keys = {
            (
                str(view.get("impression_id") or "").strip(),
                str(view.get("product_id") or "").strip(),
            )
            for view in impression_views
        }

    samples: List[Dict[str, Any]] = []
    for item in impression_items:
        impression_id = str(item.get("impression_id") or "").strip()
        product_id = str(item.get("product_id") or "").strip()
        user_id = str(item.get("user_id") or "").strip()
        if not impression_id or not product_id or not user_id:
            continue

        matched_interaction = strongest_interactions.get(
            (impression_id, product_id, user_id)
        )
        was_viewed = viewed_keys is None or (impression_id, product_id) in viewed_keys
        if matched_interaction is None and not was_viewed:
            continue
        action = str(
            matched_interaction.get("action") if matched_interaction else "view"
        )
        impression_context = _safe_dict(item.get("context"))
        interaction_context = (
            _safe_dict(matched_interaction.get("context"))
            if matched_interaction
            else {}
        )
        feature_snapshot = _safe_dict(item.get("feature_snapshot"))
        scores = _score_snapshot_from_item(item)
        source = (
            item.get("source")
            or feature_snapshot.get("candidate_source")
            or interaction_context.get("recommendation_source")
        )
        position = item.get("position")
        created_at = _coerce_datetime(item.get("created_at")) or _utc_now()
        occurred_at = (
            _coerce_datetime(matched_interaction.get("occurred_at"))
            if matched_interaction
            else created_at
        )
        context = {
            **impression_context,
            **interaction_context,
            "impression_id": impression_id,
            "recommendation_position": position,
            "recommendation_source": source,
            "recommendation_ranking_score": scores.get("ranking_score"),
            "candidate_scores": scores,
            "impression_viewed": bool(was_viewed),
        }
        if item.get("content_id") is not None:
            context["content_id"] = item.get("content_id")
        if item.get("session_id") is not None:
            context["session_id"] = item.get("session_id")

        product_metadata = {
            key: feature_snapshot.get(key)
            for key in ("price", "category", "brand")
            if key in feature_snapshot
        }
        value = _first_numeric_value(
            matched_interaction.get("value") if matched_interaction else None,
            interaction_context.get("value"),
            matched_interaction.get("gmv") if matched_interaction else None,
            interaction_context.get("gmv"),
            matched_interaction.get("purchase_value") if matched_interaction else None,
            interaction_context.get("purchase_value"),
        )
        if value is None and action == "purchase":
            value = feature_snapshot.get("price")
        attributed_purchase = action == "purchase"
        attributed_click = action in {"click", "add_to_cart", "purchase"}
        business_value = _first_numeric_value(
            matched_interaction.get("margin") if matched_interaction else None,
            matched_interaction.get("profit") if matched_interaction else None,
            matched_interaction.get("gross_margin") if matched_interaction else None,
            interaction_context.get("margin"),
            interaction_context.get("profit"),
            interaction_context.get("gross_margin"),
            value,
            feature_snapshot.get("price") if attributed_purchase else None,
        )
        if business_value is None:
            business_value = 0.0
        context["attributed_click"] = attributed_click
        context["attributed_purchase"] = attributed_purchase
        context["business_value"] = business_value

        sample = {
            "event_id": (
                matched_interaction.get("event_id")
                if matched_interaction
                else f"{impression_id}:{product_id}:impression"
            ),
            "schema_version": (
                matched_interaction.get("schema_version", 1)
                if matched_interaction
                else 1
            ),
            "request_id": item.get("request_id"),
            "user_id": user_id,
            "product_id": product_id,
            "action": action,
            "context": context,
            "timestamp": _timestamp(occurred_at, created_at),
            "occurred_at": _timestamp(occurred_at, created_at),
            "source": source,
            "candidate_scores": scores,
            "product_metadata": product_metadata,
            "value": business_value,
            "purchase_value": value,
            "business_value": business_value,
        }
        sample.update(scores)
        samples.append(sample)

    return samples


TWO_TOWER_POSITIVE_ACTIONS = {"click", "add_to_cart", "purchase", "favorite", "share"}


def build_two_tower_training_negatives_from_impression_records(
    impression_items: Iterable[Mapping[str, Any]],
    interactions: Iterable[Mapping[str, Any]],
    impression_views: Optional[Iterable[Mapping[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """Build weak retrieval negatives from returned no-click and rejected candidates."""
    positive_keys: Set[tuple[str, str, str]] = set()
    for interaction in interactions:
        action = str(interaction.get("action") or "").lower()
        if action not in TWO_TOWER_POSITIVE_ACTIONS:
            continue
        context = _safe_dict(interaction.get("context"))
        impression_id = str(context.get("impression_id") or "").strip()
        product_id = str(interaction.get("product_id") or "").strip()
        user_id = str(interaction.get("user_id") or "").strip()
        if impression_id and product_id and user_id:
            positive_keys.add((impression_id, product_id, user_id))

    viewed_keys = None
    if impression_views is not None:
        viewed_keys = {
            (
                str(view.get("impression_id") or "").strip(),
                str(view.get("product_id") or "").strip(),
            )
            for view in impression_views
        }

    negatives: List[Dict[str, Any]] = []
    emitted: Set[tuple[str, str, str, str]] = set()
    rejected_contexts: Dict[tuple[str, str], List[Mapping[str, Any]]] = {}

    for item in impression_items:
        impression_id = str(item.get("impression_id") or "").strip()
        product_id = str(item.get("product_id") or "").strip()
        user_id = str(item.get("user_id") or "").strip()
        if not impression_id or not product_id or not user_id:
            continue

        context = _safe_dict(item.get("context"))
        rejected_items = context.get("rejected_candidate_items")
        if isinstance(rejected_items, list):
            rejected_contexts.setdefault((impression_id, user_id), [])
            for rejected in rejected_items:
                if isinstance(rejected, Mapping):
                    rejected_contexts[(impression_id, user_id)].append(rejected)

        if (impression_id, product_id, user_id) in positive_keys:
            continue
        if viewed_keys is not None and (impression_id, product_id) not in viewed_keys:
            continue
        key = (impression_id, product_id, user_id, "impression_no_click")
        if key in emitted:
            continue
        emitted.add(key)
        negatives.append(
            {
                "user_id": user_id,
                "product_id": product_id,
                "source": "impression_no_click",
                "weight": 0.25,
                "exposed": True,
                "sample_prob": 1.0,
                "rank_position": item.get("position"),
                "context": {
                    "impression_id": impression_id,
                    "recommendation_source": item.get("source")
                    or _safe_dict(item.get("feature_snapshot")).get("candidate_source"),
                    "candidate_scores": _score_snapshot_from_item(item),
                },
            }
        )

    for (impression_id, user_id), rejected_items in rejected_contexts.items():
        for rejected in rejected_items:
            product_id = str(rejected.get("product_id") or "").strip()
            if not product_id:
                continue
            if (impression_id, product_id, user_id) in positive_keys:
                continue
            key = (impression_id, product_id, user_id, "ranker_rejected")
            if key in emitted:
                continue
            emitted.add(key)
            negatives.append(
                {
                    "user_id": user_id,
                    "product_id": product_id,
                    "source": "ranker_rejected",
                    "weight": 0.15,
                    "exposed": False,
                    "sample_prob": 1.0,
                    "rank_position": rejected.get("position")
                    or rejected.get("rank_position"),
                    "context": {
                        "impression_id": impression_id,
                        "recommendation_source": rejected.get("source")
                        or rejected.get("candidate_source"),
                        "candidate_scores": _safe_dict(rejected.get("scores")),
                    },
                }
            )

    return negatives


class Base(DeclarativeBase):
    """Base metadata for system store tables."""


class InteractionEvent(Base):
    __tablename__ = "interaction_events"

    event_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    schema_version: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    request_id: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    user_id: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    product_id: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    action: Mapped[str] = mapped_column(String(64), nullable=False)
    context: Mapped[Dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    occurred_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )


class RecommendationImpression(Base):
    __tablename__ = "recommendation_impressions"

    impression_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    request_id: Mapped[Optional[str]] = mapped_column(
        String(64), nullable=True, index=True
    )
    user_id: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    session_id: Mapped[Optional[str]] = mapped_column(
        String(255), nullable=True, index=True
    )
    content_id: Mapped[Optional[str]] = mapped_column(
        String(255), nullable=True, index=True
    )
    model_version: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    ranking_model_version: Mapped[Optional[str]] = mapped_column(
        String(255), nullable=True
    )
    context: Mapped[Dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )


class RecommendationImpressionItem(Base):
    __tablename__ = "recommendation_impression_items"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    impression_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    product_id: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    position: Mapped[int] = mapped_column(Integer, nullable=False)
    source: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    feature_snapshot: Mapped[Dict[str, Any]] = mapped_column(
        JSON,
        nullable=False,
        default=dict,
    )
    scores: Mapped[Dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )


class RecommendationImpressionView(Base):
    __tablename__ = "recommendation_impression_views"

    event_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    impression_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    product_id: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    position: Mapped[int] = mapped_column(Integer, nullable=False)
    context: Mapped[Dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    viewed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class RecommendationEventOutbox(Base):
    __tablename__ = "recommendation_event_outbox"

    event_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    impression_id: Mapped[str] = mapped_column(
        String(64), nullable=False, unique=True, index=True
    )
    payload_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    event_payload: Mapped[Dict[str, Any]] = mapped_column(JSON, nullable=False)
    attempts: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    last_error: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    claimed_by: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    claim_expires_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    next_attempt_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    published_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    terminal_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    terminal_reason: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


# Executed with one parameter set per row (insertmanyvalues): the statement
# compiles once regardless of the batch size. Payloads arrive pre-serialized.
_RECOMMENDATION_OUTBOX_INSERT = (
    pg_insert(RecommendationEventOutbox)
    .values(
        event_id=bindparam("event_id"),
        impression_id=bindparam("impression_id"),
        payload_hash=bindparam("payload_hash"),
        event_payload=cast(bindparam("payload_json", type_=Text), JSON),
        next_attempt_at=bindparam("next_attempt_at"),
    )
    .on_conflict_do_nothing(index_elements=[RecommendationEventOutbox.event_id])
    .returning(RecommendationEventOutbox.event_id)
)


class InteractionIdempotencyLedger(Base):
    __tablename__ = "interaction_idempotency_ledger"

    event_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    payload_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    event_payload: Mapped[Dict[str, Any]] = mapped_column(JSON, nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False)
    lease_owner: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    lease_expires_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    published_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class ContentJob(Base):
    __tablename__ = "content_jobs"

    content_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    filename: Mapped[Optional[str]] = mapped_column(String(1024), nullable=True)
    storage_path: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    user_id: Mapped[Optional[str]] = mapped_column(
        String(255), nullable=True, index=True
    )
    priority: Mapped[str] = mapped_column(String(32), nullable=False, default="normal")
    status: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    payload: Mapped[Dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    pipeline_version: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    task_event_id: Mapped[Optional[str]] = mapped_column(
        String(64), nullable=True, unique=True
    )
    idempotency_key: Mapped[Optional[str]] = mapped_column(
        String(128), nullable=True
    )
    request_fingerprint: Mapped[Optional[str]] = mapped_column(
        String(128), nullable=True
    )
    # Direct uploads only (migration 014).
    declared_size_bytes: Mapped[Optional[int]] = mapped_column(
        BigInteger, nullable=True
    )
    declared_content_type: Mapped[Optional[str]] = mapped_column(
        String(255), nullable=True
    )
    upload_expires_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
        onupdate=func.now(),
    )


class ContentTaskOutbox(Base):
    __tablename__ = "content_task_outbox"

    event_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    content_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    pipeline_version: Mapped[str] = mapped_column(String(128), nullable=False)
    payload_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    event_payload: Mapped[Dict[str, Any]] = mapped_column(JSON, nullable=False)
    attempts: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    last_error: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    claimed_by: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    claim_expires_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    next_attempt_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    published_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    terminal_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    terminal_reason: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    # Claim order (migration 015): 0 high, 1 normal, 2 low.
    priority_rank: Mapped[int] = mapped_column(
        SmallInteger, nullable=False, default=1, server_default="1"
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class ContentProcessingRun(Base):
    __tablename__ = "content_processing_runs"

    content_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    pipeline_version: Mapped[str] = mapped_column(String(128), primary_key=True)
    task_event_id: Mapped[str] = mapped_column(String(64), nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="pending")
    attempts: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    redrive_count: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default="0"
    )
    last_error: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    lease_owner: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    lease_expires_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    artifact_uri: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    artifact_sha256: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    completed_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class ContentFeatureArtifact(Base):
    """Durable source of truth for offline multimodal training features."""

    __tablename__ = "content_feature_artifacts"

    content_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    schema_version: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    features: Mapped[Dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
        onupdate=func.now(),
    )


class ProductCatalogSnapshot(Base):
    __tablename__ = "product_catalog_snapshot"

    product_id: Mapped[str] = mapped_column(String(255), primary_key=True)
    snapshot: Mapped[Dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    activation_id: Mapped[Optional[str]] = mapped_column(
        String(64), nullable=True, index=True
    )
    source_version: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
        onupdate=func.now(),
    )


class CatalogActivation(Base):
    __tablename__ = "catalog_activations"

    activation_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    source_version: Mapped[str] = mapped_column(
        String(255), nullable=False, unique=True
    )
    expected_count: Mapped[int] = mapped_column(Integer, nullable=False)
    manifest_hash: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    actual_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="staging")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
        onupdate=func.now(),
    )
    completed_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )


class CatalogFeatureOutbox(Base):
    __tablename__ = "catalog_feature_outbox"

    event_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    activation_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    product_id: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    payload: Mapped[Dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    payload_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    event_payload: Mapped[Dict[str, Any]] = mapped_column(JSON, nullable=False)
    event_time: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )
    available_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )
    attempts: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    last_error: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    claimed_by: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    claim_expires_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    next_attempt_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    published_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    terminal_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    terminal_reason: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class FeatureHistoryBackfillRun(Base):
    __tablename__ = "feature_history_backfill_runs"

    run_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    range_start: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )
    range_end: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="active")
    phase: Mapped[str] = mapped_column(String(32), nullable=False, default="catalog")
    cursor_time: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    cursor_id: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    counts: Mapped[Dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    reconciliation: Mapped[Dict[str, Any]] = mapped_column(
        JSON, nullable=False, default=dict
    )
    last_error: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
        onupdate=func.now(),
    )
    completed_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )


class PitMaterializationRun(Base):
    __tablename__ = "pit_materialization_runs"

    run_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    cutoff_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="pending")
    phase: Mapped[str] = mapped_column(String(32), nullable=False, default="export")
    attempts: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    export_attempt: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    flink_job_id: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    worker_id: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    lease_expires_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    snapshot_id: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    manifest_uri: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    row_count: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0)
    quarantine_count: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0)
    last_error: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
        onupdate=func.now(),
    )
    completed_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    training_status: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    training_worker_id: Mapped[Optional[str]] = mapped_column(
        String(255), nullable=True
    )
    training_lease_expires_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    trained_model_version: Mapped[Optional[str]] = mapped_column(
        String(128), nullable=True
    )


class ModelCheckpoint(Base):
    __tablename__ = "model_checkpoints"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    model_name: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    model_version: Mapped[str] = mapped_column(String(128), nullable=False)
    checkpoint_path: Mapped[str] = mapped_column(Text, nullable=False)
    materialization_run_id: Mapped[Optional[str]] = mapped_column(
        String(64), nullable=True
    )
    payload: Mapped[Dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )


class ModelRelease(Base):
    __tablename__ = "model_releases"

    release_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    checkpoint_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("model_checkpoints.id"), nullable=False, unique=True
    )
    model_name: Mapped[str] = mapped_column(String(128), nullable=False)
    model_version: Mapped[str] = mapped_column(String(128), nullable=False)
    lifecycle_state: Mapped[str] = mapped_column(
        String(32), nullable=False, default="registered"
    )
    validation_status: Mapped[str] = mapped_column(
        String(32), nullable=False, default="pending"
    )
    bundle_manifest: Mapped[Dict[str, Any]] = mapped_column(
        JSON, nullable=False, default=dict
    )
    bootstrap_uncompared: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
        onupdate=func.now(),
    )


Index(
    "uq_model_releases_name_version",
    ModelRelease.model_name,
    ModelRelease.model_version,
    unique=True,
)
Index(
    "ix_model_releases_state",
    ModelRelease.model_name,
    ModelRelease.lifecycle_state,
    ModelRelease.created_at.desc(),
)


class ModelReleaseEvaluation(Base):
    __tablename__ = "model_release_evaluations"

    evaluation_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    release_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("model_releases.release_id"), nullable=False
    )
    champion_release_id: Mapped[Optional[str]] = mapped_column(
        String(36), ForeignKey("model_releases.release_id"), nullable=True
    )
    dataset_manifest_uri: Mapped[str] = mapped_column(Text, nullable=False)
    dataset_manifest_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    holdout_start: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )
    holdout_end: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )
    policy_version: Mapped[str] = mapped_column(String(128), nullable=False)
    decision: Mapped[str] = mapped_column(String(32), nullable=False)
    metrics: Mapped[Dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    slice_metrics: Mapped[Dict[str, Any]] = mapped_column(
        JSON, nullable=False, default=dict
    )
    bootstrap: Mapped[Dict[str, Any]] = mapped_column(
        JSON, nullable=False, default=dict
    )
    gate_config: Mapped[Dict[str, Any]] = mapped_column(
        JSON, nullable=False, default=dict
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


Index(
    "uq_model_release_evaluation_input",
    ModelReleaseEvaluation.release_id,
    ModelReleaseEvaluation.champion_release_id,
    ModelReleaseEvaluation.dataset_manifest_sha256,
    ModelReleaseEvaluation.policy_version,
    unique=True,
)


class ModelReleasePointer(Base):
    __tablename__ = "model_release_pointers"

    model_name: Mapped[str] = mapped_column(String(128), primary_key=True)
    environment: Mapped[str] = mapped_column(String(64), primary_key=True)
    slot: Mapped[str] = mapped_column(String(32), primary_key=True)
    release_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("model_releases.release_id"), nullable=False
    )
    generation: Mapped[int] = mapped_column(BigInteger, nullable=False, default=1)
    updated_by: Mapped[str] = mapped_column(String(255), nullable=False)
    reason: Mapped[str] = mapped_column(Text, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
        onupdate=func.now(),
    )


class ModelReleaseTransition(Base):
    __tablename__ = "model_release_transitions"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    release_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("model_releases.release_id"), nullable=False
    )
    evaluation_id: Mapped[Optional[str]] = mapped_column(
        String(36), ForeignKey("model_release_evaluations.evaluation_id"), nullable=True
    )
    from_state: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    to_state: Mapped[str] = mapped_column(String(32), nullable=False)
    actor: Mapped[str] = mapped_column(String(255), nullable=False)
    reason: Mapped[str] = mapped_column(Text, nullable=False)
    pointer_generation: Mapped[Optional[int]] = mapped_column(BigInteger, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class ModelReleaseInstanceObservation(Base):
    __tablename__ = "model_release_instance_observations"

    model_name: Mapped[str] = mapped_column(String(128), primary_key=True)
    environment: Mapped[str] = mapped_column(String(64), primary_key=True)
    service_name: Mapped[str] = mapped_column(String(128), primary_key=True)
    instance_id: Mapped[str] = mapped_column(String(255), primary_key=True)
    desired_release_id: Mapped[Optional[str]] = mapped_column(String(36), nullable=True)
    desired_generation: Mapped[int] = mapped_column(
        BigInteger, nullable=False, default=0
    )
    desired_bundle_digest: Mapped[Optional[str]] = mapped_column(
        String(64), nullable=True
    )
    observed_release_id: Mapped[Optional[str]] = mapped_column(
        String(36), nullable=True
    )
    observed_generation: Mapped[Optional[int]] = mapped_column(
        BigInteger, nullable=True
    )
    observed_model_version: Mapped[Optional[str]] = mapped_column(
        String(128), nullable=True
    )
    bundle_digest: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    state: Mapped[str] = mapped_column(String(32), nullable=False)
    last_error: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    activated_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    heartbeat_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
        onupdate=func.now(),
    )


class IcebergMaintenanceRun(Base):
    __tablename__ = "iceberg_maintenance_runs"

    run_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    table_name: Mapped[str] = mapped_column(String(255), nullable=False)
    mode: Mapped[str] = mapped_column(String(32), nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False)
    owner_token: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    lease_expires_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    plan_sha256: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    head_snapshot_id: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    plan: Mapped[Dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    before_counts: Mapped[Dict[str, Any]] = mapped_column(
        JSON, nullable=False, default=dict
    )
    after_counts: Mapped[Dict[str, Any]] = mapped_column(
        JSON, nullable=False, default=dict
    )
    deleted_counts: Mapped[Dict[str, Any]] = mapped_column(
        JSON, nullable=False, default=dict
    )
    last_error: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
        onupdate=func.now(),
    )
    completed_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )


Index(
    "ix_model_release_transitions_release",
    ModelReleaseTransition.release_id,
    ModelReleaseTransition.created_at.desc(),
)


Index(
    "uq_model_checkpoints_pit_run",
    ModelCheckpoint.model_name,
    ModelCheckpoint.materialization_run_id,
    unique=True,
    postgresql_where=ModelCheckpoint.materialization_run_id.is_not(None),
)


Index("ix_interaction_events_occurred_at_desc", InteractionEvent.occurred_at.desc())
Index(
    "ix_interaction_events_action_occurred_at",
    InteractionEvent.action,
    InteractionEvent.occurred_at.desc(),
)
Index(
    "ix_interaction_events_user_sequence",
    InteractionEvent.user_id,
    InteractionEvent.occurred_at,
    InteractionEvent.event_id,
)
Index(
    "ix_interaction_events_positive_user_sequence",
    InteractionEvent.user_id,
    InteractionEvent.occurred_at.desc(),
    InteractionEvent.event_id.desc(),
    postgresql_where=InteractionEvent.action.in_(POSITIVE_SEQUENCE_ACTIONS),
)
Index(
    "ix_model_checkpoints_latest",
    ModelCheckpoint.model_name,
    ModelCheckpoint.created_at.desc(),
    ModelCheckpoint.id.desc(),
)
Index(
    "ix_recommendation_impressions_user_created",
    RecommendationImpression.user_id,
    RecommendationImpression.created_at.desc(),
)
Index(
    "ix_recommendation_impressions_created_at",
    RecommendationImpression.created_at.desc(),
)
Index(
    "ix_recommendation_impression_items_product_created",
    RecommendationImpressionItem.product_id,
    RecommendationImpressionItem.created_at.desc(),
)
Index(
    "ux_recommendation_impression_items_impression_product",
    RecommendationImpressionItem.impression_id,
    RecommendationImpressionItem.product_id,
    unique=True,
)
Index(
    "ux_recommendation_impression_views_impression_product",
    RecommendationImpressionView.impression_id,
    RecommendationImpressionView.product_id,
    unique=True,
)
Index(
    "ix_recommendation_event_outbox_pending",
    RecommendationEventOutbox.published_at,
    RecommendationEventOutbox.next_attempt_at,
    RecommendationEventOutbox.claim_expires_at,
)
Index(
    "ix_catalog_feature_outbox_pending",
    CatalogFeatureOutbox.published_at,
    CatalogFeatureOutbox.claim_expires_at,
    CatalogFeatureOutbox.created_at,
)
Index(
    "ux_feature_history_backfill_active_range",
    FeatureHistoryBackfillRun.range_start,
    FeatureHistoryBackfillRun.range_end,
    unique=True,
    postgresql_where=FeatureHistoryBackfillRun.status == "active",
)
Index(
    "ix_pit_materialization_runs_status_lease",
    PitMaterializationRun.status,
    PitMaterializationRun.lease_expires_at,
    PitMaterializationRun.cutoff_at,
)
Index(
    "uq_pit_single_running_materialization",
    PitMaterializationRun.status,
    unique=True,
    postgresql_where=PitMaterializationRun.status == "running",
)


# Serializes startup DDL (create_all + additive ALTERs) across every service
# replica sharing one database. Distinct from the PIT orchestration lock.
SCHEMA_DDL_ADVISORY_LOCK_KEY = 1_947_420_118

OUTBOX_BACKOFF_MAX_SECONDS = 300


def outbox_retry_delay_seconds(attempts: int) -> int:
    """Exponential publish backoff shared by the Postgres outboxes."""
    return min(OUTBOX_BACKOFF_MAX_SECONDS, 2 ** min(max(0, int(attempts)), 8))


def _engine_options(config: DatabaseConfig) -> Dict[str, Any]:
    """Pool and connection budget for one service's engine.

    Statement timeouts are deliberately not global: latency-sensitive methods
    opt in through ``SystemStore._hot_path_session`` so offline scans (training,
    PIT, iceberg maintenance) keep running unbounded.
    """
    connect_args: Dict[str, Any] = {
        "timeout": float(config.connect_timeout_seconds),
    }
    server_settings: Dict[str, str] = {}
    if int(config.idle_in_transaction_session_timeout_ms) > 0:
        server_settings["idle_in_transaction_session_timeout"] = str(
            int(config.idle_in_transaction_session_timeout_ms)
        )
    if server_settings:
        connect_args["server_settings"] = server_settings
    if config.statement_cache_size is not None:
        # PgBouncer transaction pooling cannot keep prepared statements.
        connect_args["statement_cache_size"] = int(config.statement_cache_size)
    return {
        "pool_pre_ping": True,
        "pool_size": config.pool_size,
        "max_overflow": config.max_overflow,
        "pool_timeout": float(config.pool_timeout_seconds),
        "pool_recycle": int(config.pool_recycle_seconds),
        "echo": config.echo_sql,
        "connect_args": connect_args,
    }


class _WarmupRollback(Exception):
    """Ends a warmup transaction so its probe INSERT is rolled back."""


class OutboxWriteRolledBack(RuntimeError):
    """An outbox write failed before COMMIT was sent, so nothing committed.

    ``reason`` is ``pool_timeout`` when no pooled connection was free in time,
    ``deadline`` for a missed serving deadline, otherwise ``db_error``.
    """

    def __init__(self, message: str, *, reason: str = "db_error"):
        super().__init__(message)
        self.reason = reason


class OutboxCommitDeadlineExceeded(OutboxWriteRolledBack):
    """The serving deadline passed before COMMIT, so the insert was rolled back."""

    def __init__(
        self,
        message: str = "served impression outbox insert missed its serving deadline",
    ):
        super().__init__(message, reason="deadline")


class _OutboxBatchNothingToCommit(Exception):
    """Internal: every row of an outbox batch missed its deadline; roll back."""


@dataclass
class DatabaseHealth:
    status: str
    response_time_ms: float
    error: Optional[str] = None


class SystemStore:
    """Operational persistence layer backed by Postgres."""

    def __init__(self, config: DatabaseConfig, observability=None):
        self.config = config
        self.observability = observability
        self.engine: AsyncEngine | None = None
        self.session_factory: async_sessionmaker | None = None
        self.is_connected = False
        self._retention_cleanup_task: asyncio.Task | None = None
        self._analytics_summary_cache: Dict[int, tuple[float, Dict[str, Any]]] = {}

    @property
    def enabled(self) -> bool:
        return self.config.enable

    async def initialize(self) -> None:
        if not self.enabled:
            return

        self.engine = create_async_engine(
            self.config.url, **_engine_options(self.config)
        )
        self._install_metrics_listeners()
        self.session_factory = async_sessionmaker(self.engine, expire_on_commit=False)

        if self.config.auto_create_schema:
            async with self.engine.begin() as conn:
                # Replicas starting together would otherwise race create_all
                # (duplicate pg_type / relation errors). The xact lock is
                # released on commit; lock_timeout is set only after it is held
                # so waiting replicas queue behind the holder instead of failing,
                # while the holder's ALTERs cannot wedge behind a long reader.
                await conn.execute(
                    select(func.pg_advisory_xact_lock(SCHEMA_DDL_ADVISORY_LOCK_KEY))
                )
                if int(self.config.schema_lock_timeout_ms) > 0:
                    await conn.execute(
                        text(
                            "SET LOCAL lock_timeout = "
                            f"{int(self.config.schema_lock_timeout_ms)}"
                        )
                    )
                if self.config.interaction_events_partitioned:
                    await conn.run_sync(
                        lambda sync_conn: Base.metadata.create_all(
                            sync_conn,
                            tables=[
                                table
                                for table in Base.metadata.sorted_tables
                                if table.name != InteractionEvent.__tablename__
                            ],
                        )
                    )
                    await self._ensure_partitioned_interaction_events(conn)
                else:
                    await conn.run_sync(Base.metadata.create_all)
                await self._ensure_feature_lake_operational_schema(conn)
                await self._ensure_operational_indexes(conn)
                await self._ensure_content_reliability_schema(conn)

        self.is_connected = True
        self._update_pool_metrics()
        if self.config.enable_retention_cleanup:
            await self.prune_interaction_events()
            await self.prune_recommendation_impressions()
            self._retention_cleanup_task = asyncio.create_task(
                self._run_periodic_retention_cleanup(),
                name="postgres-interaction-retention-cleanup",
            )

    async def _create_index_if_missing(self, conn, name: str, ddl: str) -> None:
        """Skip CREATE INDEX when it exists: IF NOT EXISTS locks the table first."""
        exists = await conn.scalar(
            text("SELECT to_regclass(:name) IS NOT NULL"), {"name": name}
        )
        if not exists:
            await conn.execute(text(ddl))

    async def _ensure_operational_indexes(self, conn) -> None:
        # migrations/postgres/012: claims filter on both NULLs, and terminal
        # rows keep published_at NULL, so the old pending index stops helping.
        await self._create_index_if_missing(
            conn,
            "ix_recommendation_event_outbox_dispatchable",
            "CREATE INDEX IF NOT EXISTS ix_recommendation_event_outbox_dispatchable "
            "ON recommendation_event_outbox (next_attempt_at, created_at) "
            "WHERE published_at IS NULL AND terminal_at IS NULL",
        )
        await self._create_index_if_missing(
            conn,
            "ix_catalog_feature_outbox_dispatchable",
            "CREATE INDEX IF NOT EXISTS ix_catalog_feature_outbox_dispatchable "
            "ON catalog_feature_outbox (next_attempt_at, created_at) "
            "WHERE published_at IS NULL AND terminal_at IS NULL",
        )
        await self._create_index_if_missing(
            conn,
            "ix_interaction_events_occurred_at_desc",
            "CREATE INDEX IF NOT EXISTS ix_interaction_events_occurred_at_desc "
            "ON interaction_events (occurred_at DESC)",
        )

        await self._create_index_if_missing(
            conn,
            "ix_interaction_events_action_occurred_at",
            "CREATE INDEX IF NOT EXISTS ix_interaction_events_action_occurred_at "
            "ON interaction_events (action, occurred_at DESC)",
        )
        await self._create_index_if_missing(
            conn,
            "ix_interaction_events_user_sequence",
            "CREATE INDEX IF NOT EXISTS ix_interaction_events_user_sequence "
            "ON interaction_events (user_id, occurred_at, event_id)",
        )
        await self._create_index_if_missing(
            conn,
            "ix_interaction_events_positive_user_sequence",
            "CREATE INDEX IF NOT EXISTS ix_interaction_events_positive_user_sequence "
            "ON interaction_events (user_id, occurred_at DESC, event_id DESC) "
            "WHERE action IN ('view', 'click', 'add_to_cart', 'purchase')",
        )
        await self._create_index_if_missing(
            conn,
            "ix_model_checkpoints_latest",
            "CREATE INDEX IF NOT EXISTS ix_model_checkpoints_latest "
            "ON model_checkpoints (model_name, created_at DESC, id DESC)",
        )
        await self._create_index_if_missing(
            conn,
            "ix_recommendation_impressions_user_created",
            "CREATE INDEX IF NOT EXISTS ix_recommendation_impressions_user_created "
            "ON recommendation_impressions (user_id, created_at DESC)",
        )
        await self._create_index_if_missing(
            conn,
            "ix_recommendation_impressions_created_at",
            "CREATE INDEX IF NOT EXISTS ix_recommendation_impressions_created_at "
            "ON recommendation_impressions (created_at DESC)",
        )
        await self._create_index_if_missing(
            conn,
            "ix_recommendation_impression_items_impression",
            "CREATE INDEX IF NOT EXISTS ix_recommendation_impression_items_impression "
            "ON recommendation_impression_items (impression_id)",
        )
        await self._create_index_if_missing(
            conn,
            "ix_recommendation_impression_items_product_created",
            "CREATE INDEX IF NOT EXISTS ix_recommendation_impression_items_product_created "
            "ON recommendation_impression_items (product_id, created_at DESC)",
        )
        await self._create_index_if_missing(
            conn,
            "ux_recommendation_impression_items_impression_product",
            "CREATE UNIQUE INDEX IF NOT EXISTS "
            "ux_recommendation_impression_items_impression_product "
            "ON recommendation_impression_items (impression_id, product_id)",
        )

    async def _add_missing_columns(
        self, conn, table: str, columns: Dict[str, str]
    ) -> None:
        """ALTER only when a column is actually missing.

        ``ADD COLUMN IF NOT EXISTS`` still takes an ACCESS EXCLUSIVE lock even
        when it is a no-op, which would stall hot tables (the impression
        outbox) on every pod restart.
        """
        result = await conn.execute(
            text(
                "SELECT column_name FROM information_schema.columns "
                "WHERE table_schema = current_schema() AND table_name = :table"
            ),
            {"table": table},
        )
        existing = {str(row[0]) for row in result}
        missing = [
            f"ADD COLUMN IF NOT EXISTS {name} {ddl}"
            for name, ddl in columns.items()
            if name not in existing
        ]
        if missing:
            await conn.execute(text(f"ALTER TABLE {table} " + ", ".join(missing)))

    async def _ensure_feature_lake_operational_schema(self, conn) -> None:
        """Apply additive feature-lake columns for existing operational tables."""
        await self._add_missing_columns(
            conn,
            "product_catalog_snapshot",
            {"activation_id": "VARCHAR(64)", "source_version": "VARCHAR(255)"},
        )
        await self._add_missing_columns(
            conn,
            "content_jobs",
            {"pipeline_version": "VARCHAR(128)", "task_event_id": "VARCHAR(64)"},
        )
        await self._add_missing_columns(
            conn,
            "content_task_outbox",
            {"terminal_at": "TIMESTAMPTZ", "terminal_reason": "TEXT"},
        )
        await self._add_missing_columns(
            conn,
            "catalog_activations",
            {"manifest_hash": "VARCHAR(64)"},
        )
        # migrations/postgres/012_recommendation_outbox_terminal.sql
        await self._add_missing_columns(
            conn,
            "recommendation_event_outbox",
            {"terminal_at": "TIMESTAMPTZ", "terminal_reason": "TEXT"},
        )
        await self._add_missing_columns(
            conn,
            "catalog_feature_outbox",
            {
                "next_attempt_at": "TIMESTAMPTZ NOT NULL DEFAULT NOW()",
                "terminal_at": "TIMESTAMPTZ",
                "terminal_reason": "TEXT",
            },
        )

    async def _ensure_content_reliability_schema(self, conn) -> None:
        """Apply migrations 013 to 015 additively for existing content tables."""
        await self._add_missing_columns(
            conn,
            "content_jobs",
            {
                "idempotency_key": "VARCHAR(128)",
                "request_fingerprint": "VARCHAR(128)",
            },
        )
        await self._create_index_if_missing(
            conn,
            CONTENT_UPLOAD_IDEMPOTENCY_INDEX,
            f"CREATE UNIQUE INDEX IF NOT EXISTS {CONTENT_UPLOAD_IDEMPOTENCY_INDEX} "
            "ON content_jobs ((COALESCE(user_id, '')), idempotency_key) "
            "WHERE idempotency_key IS NOT NULL",
        )
        await self._create_index_if_missing(
            conn,
            "ix_content_jobs_storage_path",
            "CREATE INDEX IF NOT EXISTS ix_content_jobs_storage_path "
            "ON content_jobs (storage_path)",
        )
        await self._add_missing_columns(
            conn,
            "content_processing_runs",
            {"redrive_count": "INTEGER NOT NULL DEFAULT 0"},
        )
        # migrations/postgres/014_content_direct_upload.sql
        await self._add_missing_columns(
            conn,
            "content_jobs",
            {
                "declared_size_bytes": "BIGINT",
                "declared_content_type": "VARCHAR(255)",
                "upload_expires_at": "TIMESTAMPTZ",
            },
        )
        await self._create_index_if_missing(
            conn,
            CONTENT_AWAITING_UPLOAD_INDEX,
            f"CREATE INDEX IF NOT EXISTS {CONTENT_AWAITING_UPLOAD_INDEX} "
            "ON content_jobs (upload_expires_at) "
            f"WHERE status = '{CONTENT_AWAITING_UPLOAD_STATUS}'",
        )
        # migrations/postgres/015_content_priority_lanes.sql. A constant default
        # makes the ALTER metadata-only. Tasks already waiting keep rank 1
        # (normal) here; only the migration ranks them, so this transaction
        # does not rewrite outbox rows while it holds the table's lock.
        await self._add_missing_columns(
            conn,
            "content_task_outbox",
            {"priority_rank": "SMALLINT NOT NULL DEFAULT 1"},
        )
        await self._create_index_if_missing(
            conn,
            CONTENT_OUTBOX_CLAIM_ORDER_INDEX,
            f"CREATE INDEX IF NOT EXISTS {CONTENT_OUTBOX_CLAIM_ORDER_INDEX} "
            "ON content_task_outbox (priority_rank, created_at, event_id) "
            "WHERE published_at IS NULL AND terminal_at IS NULL",
        )

    async def _ensure_partitioned_interaction_events(self, conn) -> None:
        relation_result = await conn.execute(
            text(
                """
                SELECT c.relkind
                FROM pg_class c
                JOIN pg_namespace n ON n.oid = c.relnamespace
                WHERE n.nspname = current_schema()
                  AND c.relname = 'interaction_events'
                """
            )
        )
        relkind = relation_result.scalar_one_or_none()
        if relkind == "r":
            raise RuntimeError(
                "interaction_events already exists as a non-partitioned table; "
                "run migrations/postgres/001_partition_interaction_events.sql before "
                "setting DATABASE_INTERACTION_EVENTS_PARTITIONED=true"
            )

        if relkind is None:
            await conn.execute(
                text(
                    """
                    CREATE TABLE interaction_events (
                        event_id VARCHAR(64) NOT NULL,
                        schema_version INTEGER NOT NULL DEFAULT 1,
                        request_id VARCHAR(64),
                        user_id VARCHAR(255) NOT NULL,
                        product_id VARCHAR(255) NOT NULL,
                        action VARCHAR(64) NOT NULL,
                        context JSON NOT NULL DEFAULT '{}'::json,
                        occurred_at TIMESTAMPTZ NOT NULL,
                        created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                        PRIMARY KEY (event_id, occurred_at)
                    ) PARTITION BY RANGE (occurred_at)
                    """
                )
            )
            await conn.execute(
                text(
                    """
                    CREATE TABLE IF NOT EXISTS interaction_events_default
                    PARTITION OF interaction_events DEFAULT
                    """
                )
            )
        elif relkind != "p":
            raise RuntimeError(
                f"interaction_events has unsupported Postgres relkind {relkind!r}"
            )

        await self._ensure_interaction_event_partitions(conn)

    async def _ensure_interaction_event_partitions(self, conn) -> None:
        backfill_months = max(0, int(self.config.partition_backfill_months))
        premake_months = max(1, int(self.config.partition_premake_months))
        await conn.execute(
            text(
                f"""
                DO $$
                DECLARE
                    partition_start DATE := date_trunc('month', now())::date - INTERVAL '{backfill_months} months';
                    partition_end DATE := date_trunc('month', now())::date + INTERVAL '{premake_months} months';
                    current_start DATE;
                    current_end DATE;
                    partition_name TEXT;
                BEGIN
                    current_start := partition_start;
                    WHILE current_start < partition_end LOOP
                        current_end := current_start + INTERVAL '1 month';
                        partition_name := format('interaction_events_%s', to_char(current_start, 'YYYY_MM'));
                        EXECUTE format(
                            'CREATE TABLE IF NOT EXISTS %I PARTITION OF interaction_events FOR VALUES FROM (%L) TO (%L)',
                            partition_name,
                            current_start,
                            current_end
                        );
                        current_start := current_end;
                    END LOOP;
                END $$;
                """
            )
        )

    async def close(self) -> None:
        if self._retention_cleanup_task:
            self._retention_cleanup_task.cancel()
            try:
                await self._retention_cleanup_task
            except asyncio.CancelledError:
                pass
            self._retention_cleanup_task = None
        if self.engine is not None:
            await self.engine.dispose()
        self.engine = None
        self.session_factory = None
        self.is_connected = False
        self._analytics_summary_cache.clear()

    def _install_metrics_listeners(self) -> None:
        if self.engine is None or self.observability is None:
            return

        @event.listens_for(self.engine.sync_engine, "before_cursor_execute")
        def before_cursor_execute(
            conn, cursor, statement, parameters, context, executemany
        ):
            conn.info.setdefault("video_commerce_query_start_time", []).append(
                time.perf_counter()
            )

        @event.listens_for(self.engine.sync_engine, "after_cursor_execute")
        def after_cursor_execute(
            conn, cursor, statement, parameters, context, executemany
        ):
            started_stack = conn.info.get("video_commerce_query_start_time", [])
            started_at = started_stack.pop(-1) if started_stack else time.perf_counter()
            operation = _sql_operation(statement)
            self.observability.record_database_query(
                operation,
                time.perf_counter() - started_at,
                "success",
            )

        @event.listens_for(self.engine.sync_engine, "handle_error")
        def handle_error(exception_context):
            operation = _sql_operation(exception_context.statement)
            self.observability.record_database_query(operation, 0.0, "error")

    def _update_pool_metrics(self) -> None:
        if self.observability is not None:
            self.observability.update_database_pool_metrics(self)

    @asynccontextmanager
    async def _hot_path_session(self) -> AsyncIterator[Any]:
        """Transaction for request-path queries with a bounded statement time.

        ``SET LOCAL`` scopes the timeout to this transaction, so it is safe with
        pooled connections and PgBouncer transaction pooling.
        """
        async with self.session_factory.begin() as session:
            timeout_ms = int(self.config.hot_path_statement_timeout_ms)
            if timeout_ms > 0:
                await session.execute(
                    text(f"SET LOCAL statement_timeout = {timeout_ms}")
                )
            yield session

    async def health_check(self) -> DatabaseHealth:
        if not self.enabled:
            return DatabaseHealth(status="healthy", response_time_ms=0.0)

        started_at = time.time()
        try:
            async with self._hot_path_session() as session:
                await session.execute(text("SELECT 1"))
            self._update_pool_metrics()
            return DatabaseHealth(
                status="healthy",
                response_time_ms=round((time.time() - started_at) * 1000, 2),
            )
        except Exception as exc:
            self._update_pool_metrics()
            return DatabaseHealth(
                status="unhealthy",
                response_time_ms=round((time.time() - started_at) * 1000, 2),
                error=str(exc),
            )

    async def warm_hot_path_pool(self, connections: int) -> int:
        """Open and prime pooled connections for the served-impression write.

        The first outbox write on a new connection pays for connect and auth,
        and every connection's first INSERT pays for statement compile and
        prepare plus the backend loading the table's indexes; under the
        serving budget that can miss. Holding ``connections`` hot-path
        sessions at once makes the pool open that many distinct connections.
        Each runs the production INSERT for a throwaway row and rolls back,
        so nothing is committed or dispatched. Returns the number primed;
        errors propagate to the caller.
        """
        if not self.enabled or self.session_factory is None:
            return 0
        target = max(1, int(connections))
        primed = 0
        all_primed = asyncio.Event()

        async def prime() -> None:
            nonlocal primed
            probe_id = f"pool-warmup-{uuid.uuid4().hex}"
            try:
                async with self._hot_path_session() as session:
                    # A one-row list, as enqueue_recommendation_events sends
                    # for a lone impression, so the same SQL is prepared.
                    result = await session.execute(
                        _RECOMMENDATION_OUTBOX_INSERT,
                        [
                            {
                                "event_id": probe_id,
                                "impression_id": probe_id,
                                "payload_hash": "0" * 64,
                                "payload_json": orjson.dumps(
                                    {
                                        "event_id": probe_id,
                                        "metadata": {"impression_id": probe_id},
                                    }
                                ).decode("utf-8"),
                                "next_attempt_at": _utc_now(),
                            }
                        ],
                    )
                    result.scalars().all()
                    primed += 1
                    if primed == target:
                        all_primed.set()
                    # Hold this connection until every session has one;
                    # releasing early would let the next session reuse it.
                    await all_primed.wait()
                    raise _WarmupRollback()
            except _WarmupRollback:
                pass

        tasks = [asyncio.ensure_future(prime()) for _ in range(target)]
        try:
            await asyncio.gather(*tasks)
        finally:
            for task in tasks:
                task.cancel()
            self._update_pool_metrics()
        return primed

    async def prune_interaction_events(self) -> int:
        """Delete raw interaction events older than the configured retention window."""
        if not self.enabled:
            return 0
        retention_days = int(self.config.interaction_retention_days)
        if retention_days <= 0:
            return 0

        cutoff = _utc_now() - timedelta(days=retention_days)
        stmt = delete(InteractionEvent).where(InteractionEvent.occurred_at < cutoff)
        async with self.session_factory.begin() as session:
            result = await session.execute(stmt)
        deleted_count = int(result.rowcount or 0)
        self._update_pool_metrics()
        return deleted_count

    async def prune_recommendation_impressions(self) -> int:
        """Delete recommendation impression/slate rows older than retention."""
        if not self.enabled:
            return 0
        retention_days = int(self.config.impression_retention_days)
        if retention_days <= 0:
            return 0

        cutoff = _utc_now() - timedelta(days=retention_days)
        item_stmt = delete(RecommendationImpressionItem).where(
            RecommendationImpressionItem.created_at < cutoff
        )
        impression_stmt = delete(RecommendationImpression).where(
            RecommendationImpression.created_at < cutoff
        )
        async with self.session_factory.begin() as session:
            item_result = await session.execute(item_stmt)
            impression_result = await session.execute(impression_stmt)
        deleted_count = int(item_result.rowcount or 0) + int(
            impression_result.rowcount or 0
        )
        self._update_pool_metrics()
        return deleted_count

    async def _run_periodic_retention_cleanup(self) -> None:
        interval_seconds = max(60, int(self.config.retention_cleanup_interval_seconds))
        while True:
            try:
                await asyncio.sleep(interval_seconds)
                deleted_count = await self.prune_interaction_events()
                impression_deleted_count = await self.prune_recommendation_impressions()
                if deleted_count or impression_deleted_count:
                    logger.info(
                        "postgres_retention_deleted",
                        extra={
                            "interaction_events_deleted_count": deleted_count,
                            "recommendation_impression_rows_deleted_count": (
                                impression_deleted_count
                            ),
                        },
                    )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("interaction_events_retention_cleanup_failed: %s", exc)
                await asyncio.sleep(min(interval_seconds, 300))

    async def record_interaction_events_batch(
        self,
        interactions: Iterable[Dict[str, Any]],
    ) -> None:
        if not self.enabled:
            return

        rows = []
        for interaction in interactions:
            occurred_at = interaction.get("occurred_at")
            if isinstance(occurred_at, (int, float)):
                occurred_at = datetime.fromtimestamp(occurred_at, tz=timezone.utc)
            elif not isinstance(occurred_at, datetime):
                occurred_at = _utc_now()

            rows.append(
                {
                    "event_id": interaction["event_id"],
                    "schema_version": int(interaction.get("schema_version", 1)),
                    "request_id": interaction.get("request_id"),
                    "user_id": interaction["user_id"],
                    "product_id": interaction["product_id"],
                    "action": interaction["action"],
                    "context": interaction.get("context", {}),
                    "occurred_at": occurred_at,
                }
            )

        if not rows:
            return

        stmt = pg_insert(InteractionEvent).values(rows)
        if self.config.interaction_events_partitioned:
            stmt = stmt.on_conflict_do_nothing()
        else:
            stmt = stmt.on_conflict_do_nothing(
                index_elements=[InteractionEvent.event_id]
            )
        async with self.session_factory.begin() as session:
            await session.execute(stmt)
        self._update_pool_metrics()

    async def record_recommendation_impression(self, event: Mapping[str, Any]) -> None:
        """Persist one recommendation impression/slate event idempotently."""
        if not self.enabled:
            return

        metadata = _safe_dict(event.get("metadata"))
        impression_id = str(
            metadata.get("impression_id") or event.get("impression_id") or ""
        ).strip()
        user_id = str(event.get("user_id") or metadata.get("user_id") or "").strip()
        displayed_items = (
            metadata.get("displayed_items") or event.get("displayed_items") or []
        )
        if not impression_id or not user_id or not isinstance(displayed_items, list):
            return

        created_at = (
            _coerce_datetime(event.get("timestamp"))
            or _coerce_datetime(metadata.get("created_at"))
            or _utc_now()
        )
        session_id = metadata.get("session_id")
        context = _impression_context_snapshot(
            metadata.get("context") or metadata.get("request_context")
        )
        if session_id is None:
            session_id = context.get("session_id")
        if metadata.get("content_id") is not None:
            context.setdefault("content_id", metadata.get("content_id"))
        if metadata.get("item_snapshot_scope") is not None:
            context["item_snapshot_scope"] = str(metadata.get("item_snapshot_scope"))[
                :64
            ]
        rejected_candidate_items = metadata.get("rejected_candidate_items")
        if isinstance(rejected_candidate_items, list):
            bounded_rejected_items = []
            for raw_item in rejected_candidate_items[:MAX_REJECTED_CANDIDATE_ITEMS]:
                if not isinstance(raw_item, Mapping):
                    continue
                product_id = str(raw_item.get("product_id") or "").strip()
                if not product_id:
                    continue
                bounded_rejected_items.append(
                    {
                        "product_id": product_id,
                        "position": raw_item.get("position")
                        or raw_item.get("rank_position"),
                        "source": raw_item.get("source")
                        or raw_item.get("candidate_source"),
                        "candidate_source": raw_item.get("candidate_source")
                        or raw_item.get("source"),
                        "feature_snapshot": _safe_dict(
                            raw_item.get("feature_snapshot")
                        ),
                        "scores": _safe_dict(raw_item.get("scores")),
                    }
                )
            if bounded_rejected_items:
                context["rejected_candidate_items"] = bounded_rejected_items

        impression_row = {
            "impression_id": impression_id,
            "request_id": event.get("request_id") or metadata.get("request_id"),
            "user_id": user_id,
            "session_id": session_id,
            "content_id": metadata.get("content_id"),
            "model_version": metadata.get("model_version"),
            "ranking_model_version": metadata.get("ranking_model_version"),
            "context": context,
            "created_at": created_at,
        }

        item_rows = []
        for raw_item in displayed_items:
            if not isinstance(raw_item, Mapping):
                continue
            product_id = str(raw_item.get("product_id") or "").strip()
            if not product_id:
                continue
            feature_snapshot = _safe_dict(raw_item.get("feature_snapshot"))
            for key in ("price", "category", "brand"):
                if key in raw_item and key not in feature_snapshot:
                    feature_snapshot[key] = raw_item.get(key)
            source = raw_item.get("source") or raw_item.get("candidate_source")
            if source is not None:
                feature_snapshot.setdefault("candidate_source", source)
            item_rows.append(
                {
                    "impression_id": impression_id,
                    "product_id": product_id,
                    "position": int(raw_item.get("position") or 0),
                    "source": source,
                    "feature_snapshot": feature_snapshot,
                    "scores": _score_snapshot_from_item(raw_item),
                    "created_at": created_at,
                }
            )

        if not item_rows:
            return

        impression_stmt = pg_insert(RecommendationImpression).values(impression_row)
        impression_stmt = impression_stmt.on_conflict_do_update(
            index_elements=[RecommendationImpression.impression_id],
            set_={
                "request_id": impression_stmt.excluded.request_id,
                "user_id": impression_stmt.excluded.user_id,
                "session_id": impression_stmt.excluded.session_id,
                "content_id": impression_stmt.excluded.content_id,
                "model_version": impression_stmt.excluded.model_version,
                "ranking_model_version": impression_stmt.excluded.ranking_model_version,
                "context": impression_stmt.excluded.context,
                "created_at": impression_stmt.excluded.created_at,
            },
        )
        item_stmt = pg_insert(RecommendationImpressionItem).values(item_rows)
        item_stmt = item_stmt.on_conflict_do_update(
            index_elements=[
                RecommendationImpressionItem.impression_id,
                RecommendationImpressionItem.product_id,
            ],
            set_={
                "position": item_stmt.excluded.position,
                "source": item_stmt.excluded.source,
                "feature_snapshot": item_stmt.excluded.feature_snapshot,
                "scores": item_stmt.excluded.scores,
                "created_at": item_stmt.excluded.created_at,
            },
        )

        async with self.session_factory.begin() as session:
            await session.execute(impression_stmt)
            await session.execute(item_stmt)
        self._update_pool_metrics()

    async def record_recommendation_impression_views(
        self,
        *,
        impression_id: str,
        viewed_at: float,
        items: Iterable[Mapping[str, Any]],
        context: Optional[Mapping[str, Any]] = None,
    ) -> int:
        """Persist viewport-confirmed items idempotently."""
        if not self.enabled:
            return 0
        rows = []
        for item in items:
            event_id = str(item.get("event_id") or "").strip()
            product_id = str(item.get("product_id") or "").strip()
            if not event_id or not product_id:
                continue
            rows.append(
                {
                    "event_id": event_id,
                    "impression_id": impression_id,
                    "product_id": product_id,
                    "position": max(1, int(item.get("position") or 1)),
                    "context": dict(context or {}),
                    "viewed_at": _coerce_datetime(viewed_at) or _utc_now(),
                }
            )
        if not rows:
            return 0
        stmt = pg_insert(RecommendationImpressionView).values(rows)
        stmt = stmt.on_conflict_do_nothing()
        async with self.session_factory.begin() as session:
            result = await session.execute(stmt)
        self._update_pool_metrics()
        return int(result.rowcount or 0)

    async def is_known_recommendation_impression(self, impression_id: str) -> bool:
        """Return whether an impression is durable in the outbox or materialized tables."""
        if not self.enabled:
            return False
        async with self._hot_path_session() as session:
            materialized = await session.scalar(
                select(RecommendationImpression.impression_id)
                .where(RecommendationImpression.impression_id == impression_id)
                .limit(1)
            )
            if materialized is not None:
                return True
            staged = await session.scalar(
                select(RecommendationEventOutbox.impression_id)
                .where(
                    RecommendationEventOutbox.impression_id == impression_id,
                    # not_exposed / undeliverable rows were never returned to a
                    # client (or never reach Kafka), so they cannot anchor views.
                    RecommendationEventOutbox.terminal_at.is_(None),
                )
                .limit(1)
            )
            return staged is not None

    async def get_recommendation_impression_slate(
        self, impression_id: str
    ) -> Optional[Dict[str, Any]]:
        """Resolve the durable user, served time and product positions for a slate."""
        if not self.enabled:
            return None
        async with self._hot_path_session() as session:
            impression = await session.scalar(
                select(RecommendationImpression).where(
                    RecommendationImpression.impression_id == impression_id
                )
            )
            if impression is not None:
                items = (
                    (
                        await session.execute(
                            select(RecommendationImpressionItem).where(
                                RecommendationImpressionItem.impression_id
                                == impression_id
                            )
                        )
                    )
                    .scalars()
                    .all()
                )
                return {
                    "user_id": impression.user_id,
                    "served_at": _coerce_datetime(impression.created_at).timestamp(),
                    "items": {item.product_id: item.position for item in items},
                }
            outbox = await session.scalar(
                select(RecommendationEventOutbox).where(
                    RecommendationEventOutbox.impression_id == impression_id,
                    RecommendationEventOutbox.terminal_at.is_(None),
                )
            )
            if outbox is None:
                return None
            event = dict(outbox.event_payload or {})
            metadata = _safe_dict(event.get("metadata"))
            displayed_items = metadata.get("displayed_items") or []
            # Same served-time precedence that record_recommendation_impression
            # uses when it later materializes created_at from this payload.
            served_at = (
                _coerce_datetime(event.get("timestamp"))
                or _coerce_datetime(metadata.get("created_at"))
                or _coerce_datetime(outbox.created_at)
            )
            return {
                "user_id": str(event.get("user_id") or ""),
                "served_at": served_at.timestamp() if served_at else None,
                "items": {
                    str(item.get("product_id")): int(item.get("position") or 0)
                    for item in displayed_items
                    if isinstance(item, Mapping) and item.get("product_id")
                },
            }

    async def claim_interaction_event(
        self,
        *,
        event_id: str,
        payload_hash: str,
        event_payload: Mapping[str, Any],
        lease_seconds: int,
    ) -> Dict[str, Any]:
        """Claim an interaction publish lease and preserve its original payload."""
        now = _utc_now()
        lease_expires_at = now + timedelta(seconds=max(1, int(lease_seconds)))
        claim_token = uuid.uuid4().hex
        insert_stmt = (
            pg_insert(InteractionIdempotencyLedger)
            .values(
                event_id=event_id,
                payload_hash=payload_hash,
                event_payload=dict(event_payload),
                status="pending",
                lease_owner=claim_token,
                lease_expires_at=lease_expires_at,
                updated_at=now,
            )
            .on_conflict_do_nothing(
                index_elements=[InteractionIdempotencyLedger.event_id]
            )
        )
        async with self._hot_path_session() as session:
            insert_result = await session.execute(insert_stmt)
            inserted = bool(insert_result.rowcount)
            row = await session.scalar(
                select(InteractionIdempotencyLedger)
                .where(InteractionIdempotencyLedger.event_id == event_id)
                .with_for_update()
            )
            if row is None:
                raise RuntimeError("interaction ledger claim disappeared")
            if row.payload_hash != payload_hash:
                return {"status": "collision"}
            if row.status == "published":
                return {"status": "duplicate", "event_payload": dict(row.event_payload)}
            if not inserted and row.lease_expires_at and row.lease_expires_at > now:
                return {"status": "pending"}
            row.status = "pending"
            row.lease_owner = claim_token
            row.lease_expires_at = lease_expires_at
            row.updated_at = now
            return {
                "status": "claimed",
                "claim_token": claim_token,
                "event_payload": dict(row.event_payload),
            }

    async def mark_interaction_event_published(
        self, event_id: str, *, claim_token: str
    ) -> bool:
        now = _utc_now()
        async with self._hot_path_session() as session:
            result = await session.execute(
                update(InteractionIdempotencyLedger)
                .where(
                    InteractionIdempotencyLedger.event_id == event_id,
                    InteractionIdempotencyLedger.status == "pending",
                    InteractionIdempotencyLedger.lease_owner == claim_token,
                )
                .values(
                    status="published",
                    published_at=now,
                    lease_owner=None,
                    lease_expires_at=None,
                    updated_at=now,
                )
            )
        return bool(result.rowcount)

    async def renew_interaction_event_claims(
        self, claims: Sequence[Tuple[str, str]], *, lease_seconds: int
    ) -> int:
        """Extend the leases of (event_id, claim_token) claims still publishing.

        Ingest keeps a claim pending while a timed-out Kafka send can still
        land, which can outlast any fixed lease; renewing it in one batch keeps
        a retry from reclaiming the event_id meanwhile.
        """
        if not claims:
            return 0
        now = _utc_now()
        lease_expires_at = now + timedelta(seconds=max(1, int(lease_seconds)))
        ledger = InteractionIdempotencyLedger
        renewed = 0
        async with self._hot_path_session() as session:
            for start in range(0, len(claims), 500):
                result = await session.execute(
                    update(ledger)
                    .where(
                        ledger.status == "pending",
                        tuple_(ledger.event_id, ledger.lease_owner).in_(
                            list(claims[start : start + 500])
                        ),
                    )
                    .values(lease_expires_at=lease_expires_at, updated_at=now)
                    .execution_options(synchronize_session=False)
                )
                renewed += result.rowcount or 0
        return renewed

    async def release_interaction_event_claim(
        self, event_id: str, *, claim_token: str
    ) -> bool:
        now = _utc_now()
        async with self._hot_path_session() as session:
            result = await session.execute(
                update(InteractionIdempotencyLedger)
                .where(
                    InteractionIdempotencyLedger.event_id == event_id,
                    InteractionIdempotencyLedger.status == "pending",
                    InteractionIdempotencyLedger.lease_owner == claim_token,
                )
                .values(lease_owner=None, lease_expires_at=now, updated_at=now)
            )
        return bool(result.rowcount)

    async def enqueue_recommendation_event(
        self,
        event: Mapping[str, Any],
        *,
        commit_deadline: Optional[float] = None,
        publish_hold_seconds: float = 0.0,
    ) -> str:
        """Durably stage one served-impression event before returning its ID.

        Single-row form of ``enqueue_recommendation_events``; the row's
        exception, if any, is raised.
        """
        (outcome,) = await self.enqueue_recommendation_events(
            [(event, commit_deadline)], publish_hold_seconds=publish_hold_seconds
        )
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    async def enqueue_recommendation_events(
        self,
        entries: Sequence[Tuple[Mapping[str, Any], Optional[float]]],
        *,
        publish_hold_seconds: float = 0.0,
    ) -> List[Any]:
        """Durably stage served-impression events in one transaction.

        Each entry is ``(event, commit_deadline)``, where the deadline is a
        ``time.monotonic()`` instant after which the caller has answered
        without the impression_id. The result holds, per entry and in order,
        ``"inserted"``, ``"duplicate"``, or that row's exception:
        ``OutboxCommitDeadlineExceeded`` when its deadline passed before
        COMMIT (the row is deleted inside the transaction, or the whole
        transaction rolls back), ``ValueError`` for a malformed event or an
        event_id payload collision.

        A failure before COMMIT is sent raises ``OutboxWriteRolledBack``:
        nothing in the batch committed. An error from COMMIT itself propagates
        unchanged because the rows may have committed.

        ``publish_hold_seconds`` delays the first claim so a COMMIT that lands
        after a deadline can be retired as ``not_exposed`` before any
        dispatcher can pick the row up.
        """
        if not self.enabled:
            return [False] * len(entries)
        outcomes: List[Any] = [None] * len(entries)
        rows: Dict[str, Dict[str, Any]] = {}
        deadlines: Dict[str, Optional[float]] = {}
        index_by_event: Dict[str, int] = {}
        next_attempt_at = _utc_now() + timedelta(
            seconds=max(0.0, float(publish_hold_seconds))
        )
        now = time.monotonic()
        for index, (event, commit_deadline) in enumerate(entries):
            metadata = _safe_dict(event.get("metadata"))
            event_id = str(event.get("event_id") or "").strip()
            impression_id = str(metadata.get("impression_id") or "").strip()
            if not event_id or not impression_id:
                outcomes[index] = ValueError(
                    "recommendation outbox event requires event_id and impression_id"
                )
                continue
            if event_id in rows:
                outcomes[index] = ValueError(
                    "recommendation outbox event_id repeated within one batch"
                )
                continue
            if commit_deadline is not None and now > commit_deadline:
                outcomes[index] = OutboxCommitDeadlineExceeded()
                continue
            # Serialized once: the same bytes are hashed and stored (cast to
            # JSON in SQL), instead of a sorted json.dumps for the hash plus
            # another for the column, all on the serving event loop.
            payload_json = orjson.dumps(
                dict(event),
                option=orjson.OPT_SORT_KEYS | orjson.OPT_NON_STR_KEYS,
                default=str,
            )
            rows[event_id] = {
                "event_id": event_id,
                "impression_id": impression_id,
                "payload_hash": hashlib.sha256(payload_json).hexdigest(),
                "payload_json": payload_json.decode("utf-8"),
                "next_attempt_at": next_attempt_at,
            }
            deadlines[event_id] = commit_deadline
            index_by_event[event_id] = index
        if not rows:
            return outcomes

        inserted: Set[str] = set()
        late: Set[str] = set()
        committing = False
        try:
            async with self._hot_path_session() as session:
                result = await session.execute(
                    _RECOMMENDATION_OUTBOX_INSERT, list(rows.values())
                )
                inserted = set(result.scalars().all())
                conflicted = [event_id for event_id in rows if event_id not in inserted]
                if conflicted:
                    existing = dict(
                        (
                            await session.execute(
                                select(
                                    RecommendationEventOutbox.event_id,
                                    RecommendationEventOutbox.payload_hash,
                                ).where(
                                    RecommendationEventOutbox.event_id.in_(conflicted)
                                )
                            )
                        ).all()
                    )
                    for event_id in conflicted:
                        outcomes[index_by_event[event_id]] = (
                            "duplicate"
                            if existing.get(event_id) == rows[event_id]["payload_hash"]
                            else ValueError(
                                "recommendation outbox event_id payload collision"
                            )
                        )
                now = time.monotonic()
                late = {
                    event_id
                    for event_id, deadline in deadlines.items()
                    if deadline is not None and now > deadline
                }
                if inserted and inserted <= late:
                    raise _OutboxBatchNothingToCommit()
                if late & inserted:
                    await session.execute(
                        delete(RecommendationEventOutbox).where(
                            RecommendationEventOutbox.event_id.in_(late & inserted)
                        )
                    )
                committing = True
        except _OutboxBatchNothingToCommit:
            inserted = set()
        except Exception as exc:
            if committing:
                raise
            reason = "pool_timeout" if isinstance(exc, PoolTimeoutError) else "db_error"
            raise OutboxWriteRolledBack(
                f"served impression outbox write rolled back: {exc}", reason=reason
            ) from exc
        for event_id in late:
            outcomes[index_by_event[event_id]] = OutboxCommitDeadlineExceeded()
        for event_id in inserted - late:
            outcomes[index_by_event[event_id]] = "inserted"
        self._update_pool_metrics()
        return outcomes

    async def claim_recommendation_outbox(
        self, *, worker_id: str, batch_size: int = 50, lease_seconds: int = 30
    ) -> List[Dict[str, Any]]:
        if not self.enabled:
            return []
        now = _utc_now()
        statement = (
            select(RecommendationEventOutbox)
            .where(
                RecommendationEventOutbox.published_at.is_(None),
                RecommendationEventOutbox.terminal_at.is_(None),
                RecommendationEventOutbox.next_attempt_at <= now,
                or_(
                    RecommendationEventOutbox.claim_expires_at.is_(None),
                    RecommendationEventOutbox.claim_expires_at < now,
                ),
            )
            .order_by(RecommendationEventOutbox.created_at)
            .limit(max(1, int(batch_size)))
            .with_for_update(skip_locked=True)
        )
        async with self.session_factory.begin() as session:
            rows = list((await session.execute(statement)).scalars().all())
            for row in rows:
                row.claimed_by = worker_id
                row.claim_expires_at = now + timedelta(seconds=max(1, lease_seconds))
            events = [dict(row.event_payload) for row in rows]
        self._update_pool_metrics()
        return events

    async def mark_recommendation_outbox_published(
        self, event_id: str, *, worker_id: str
    ) -> None:
        if not self.enabled:
            return
        async with self.session_factory.begin() as session:
            await session.execute(
                update(RecommendationEventOutbox)
                .where(
                    RecommendationEventOutbox.event_id == event_id,
                    RecommendationEventOutbox.claimed_by == worker_id,
                )
                .values(
                    published_at=_utc_now(),
                    attempts=RecommendationEventOutbox.attempts + 1,
                    claimed_by=None,
                    claim_expires_at=None,
                    last_error=None,
                )
            )
        self._update_pool_metrics()

    async def mark_recommendation_outbox_failed(
        self,
        event_id: str,
        error: str,
        *,
        worker_id: str,
        retryable: bool = True,
        terminal_reason: Optional[str] = None,
        max_attempts: Optional[int] = None,
        counts_toward_max_attempts: bool = True,
    ) -> Optional[str]:
        """Record a failed publish; return the terminal reason if the row stopped.

        A row goes terminal (never claimed again, excluded from stats) on a
        non-retryable error such as an oversized record, or once it has used
        ``max_attempts`` publishes. Transient broker outages pass
        ``counts_toward_max_attempts=False`` so a long Kafka outage cannot
        retire every pending row; they still back off exponentially.
        """
        if not self.enabled:
            return None
        now = _utc_now()
        terminal: Optional[str] = None
        async with self.session_factory.begin() as session:
            row = await session.get(
                RecommendationEventOutbox, event_id, with_for_update=True
            )
            if (
                row is None
                or row.claimed_by != worker_id
                or row.published_at is not None
                or row.terminal_at is not None
            ):
                return None
            attempts = int(row.attempts or 0) + 1
            row.attempts = attempts
            row.last_error = str(error)[:2000]
            row.claimed_by = None
            row.claim_expires_at = None
            if not retryable:
                terminal = terminal_reason or "non_retryable"
            elif (
                counts_toward_max_attempts
                and max_attempts is not None
                and attempts >= int(max_attempts)
            ):
                terminal = "max_attempts"
            if terminal is not None:
                row.terminal_at = now
                row.terminal_reason = terminal
            else:
                row.next_attempt_at = now + timedelta(
                    seconds=outbox_retry_delay_seconds(attempts)
                )
        self._update_pool_metrics()
        return terminal

    async def mark_recommendation_outbox_not_exposed(self, event_id: str) -> str:
        """Retire one row; see ``mark_recommendation_outbox_not_exposed_many``."""
        statuses = await self.mark_recommendation_outbox_not_exposed_many([event_id])
        return statuses.get(event_id, "missing")

    async def mark_recommendation_outbox_not_exposed_many(
        self, event_ids: Sequence[str]
    ) -> Dict[str, str]:
        """Retire rows whose insert committed after the serving budget expired.

        The responses already went out without these impression_ids, so the
        events must never be published or used to resolve view slates. One
        UPDATE covers the whole batch. Each id maps to ``retired``,
        ``missing`` (nothing committed), ``already_terminal``, or
        ``already_dispatched`` when a dispatcher holds a live claim or has
        already published it (the race was lost).
        """
        ids = sorted({str(event_id) for event_id in event_ids if event_id})
        if not self.enabled or not ids:
            return {event_id: "missing" for event_id in ids}
        now = _utc_now()
        statuses: Dict[str, str] = {}
        async with self._hot_path_session() as session:
            result = await session.execute(
                update(RecommendationEventOutbox)
                .where(
                    RecommendationEventOutbox.event_id.in_(ids),
                    RecommendationEventOutbox.published_at.is_(None),
                    RecommendationEventOutbox.terminal_at.is_(None),
                    or_(
                        RecommendationEventOutbox.claimed_by.is_(None),
                        RecommendationEventOutbox.claim_expires_at < now,
                    ),
                )
                .values(
                    terminal_at=now,
                    terminal_reason="not_exposed",
                    claimed_by=None,
                    claim_expires_at=None,
                )
                .returning(RecommendationEventOutbox.event_id)
                .execution_options(synchronize_session=False)
            )
            for event_id in result.scalars().all():
                statuses[event_id] = "retired"
            remaining = [event_id for event_id in ids if event_id not in statuses]
            if remaining:
                rows = (
                    await session.execute(
                        select(
                            RecommendationEventOutbox.event_id,
                            RecommendationEventOutbox.terminal_at,
                        ).where(RecommendationEventOutbox.event_id.in_(remaining))
                    )
                ).all()
                found = {event_id: terminal_at for event_id, terminal_at in rows}
                for event_id in remaining:
                    if event_id not in found:
                        statuses[event_id] = "missing"
                    elif found[event_id] is not None:
                        statuses[event_id] = "already_terminal"
                    else:
                        statuses[event_id] = "already_dispatched"
        self._update_pool_metrics()
        return statuses

    async def prune_terminal_recommendation_outbox(
        self, *, retention_days: int = 7, batch_size: int = 5000
    ) -> int:
        """Delete terminal rows past retention, in bounded batches.

        Published rows are kept: view ingest may still resolve slates from the
        outbox until the impression is materialized.
        """
        if not self.enabled:
            return 0
        cutoff = _utc_now() - timedelta(days=max(1, int(retention_days)))
        doomed = (
            select(RecommendationEventOutbox.event_id)
            .where(
                RecommendationEventOutbox.terminal_at.is_not(None),
                RecommendationEventOutbox.terminal_at < cutoff,
            )
            .limit(max(1, int(batch_size)))
            .with_for_update(skip_locked=True)
            .scalar_subquery()
        )
        async with self.session_factory.begin() as session:
            result = await session.execute(
                delete(RecommendationEventOutbox).where(
                    RecommendationEventOutbox.event_id.in_(doomed)
                )
            )
        self._update_pool_metrics()
        return int(result.rowcount or 0)

    async def get_recommendation_outbox_stats(self) -> Dict[str, Any]:
        if not self.enabled:
            return {"pending": 0, "oldest_age_seconds": 0.0}
        async with self.session_factory() as session:
            pending, oldest = (
                await session.execute(
                    select(
                        func.count(RecommendationEventOutbox.event_id),
                        func.min(RecommendationEventOutbox.created_at),
                    ).where(
                        RecommendationEventOutbox.published_at.is_(None),
                        RecommendationEventOutbox.terminal_at.is_(None),
                    )
                )
            ).one()
        oldest_age = max(0.0, (_utc_now() - oldest).total_seconds()) if oldest else 0.0
        return {"pending": int(pending or 0), "oldest_age_seconds": oldest_age}

    async def get_ltr_training_impressions(
        self,
        *,
        limit: int = 50000,
        lookback_days: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """Read impression-backed ranking samples with no-click negatives."""
        if not self.enabled:
            return []
        limit = max(0, int(limit))
        if limit <= 0:
            return []

        if lookback_days is None:
            lookback_days = int(self.config.ltr_impression_lookback_days)
        cutoff = None
        if int(lookback_days or 0) > 0:
            cutoff = _utc_now() - timedelta(days=int(lookback_days or 0))

        stmt = (
            select(RecommendationImpression)
            .order_by(RecommendationImpression.created_at.desc())
            .limit(limit)
        )
        if cutoff is not None:
            stmt = stmt.where(RecommendationImpression.created_at >= cutoff)

        async with self.session_factory() as session:
            result = await session.execute(stmt)
            impression_rows = result.scalars().all()

            impression_ids = {
                impression.impression_id for impression in impression_rows
            }
            item_rows = []
            interaction_rows = []
            view_rows = []
            if impression_ids:
                item_stmt = (
                    select(RecommendationImpressionItem)
                    .where(
                        RecommendationImpressionItem.impression_id.in_(
                            sorted(impression_ids)
                        )
                    )
                    .order_by(
                        RecommendationImpressionItem.impression_id.asc(),
                        RecommendationImpressionItem.position.asc(),
                    )
                )
                item_result = await session.execute(item_stmt)
                item_rows = item_result.scalars().all()
                view_rows = (
                    (
                        await session.execute(
                            select(RecommendationImpressionView).where(
                                RecommendationImpressionView.impression_id.in_(
                                    sorted(impression_ids)
                                )
                            )
                        )
                    )
                    .scalars()
                    .all()
                )

                user_ids = sorted(
                    {
                        impression.user_id
                        for impression in impression_rows
                        if impression.user_id
                    }
                )
                interaction_stmt = select(InteractionEvent).where(
                    InteractionEvent.context["impression_id"]
                    .as_string()
                    .in_(sorted(impression_ids))
                )
                if user_ids:
                    interaction_stmt = interaction_stmt.where(
                        InteractionEvent.user_id.in_(user_ids)
                    )
                if cutoff is not None:
                    interaction_stmt = interaction_stmt.where(
                        InteractionEvent.occurred_at >= cutoff
                    )
                interaction_result = await session.execute(interaction_stmt)
                interaction_rows = interaction_result.scalars().all()

        self._update_pool_metrics()

        impressions_by_id = {
            impression.impression_id: impression for impression in impression_rows
        }
        flattened_items: List[Dict[str, Any]] = []
        for item in item_rows:
            impression = impressions_by_id.get(item.impression_id)
            if impression is None:
                continue
            flattened_items.append(
                {
                    "impression_id": impression.impression_id,
                    "request_id": impression.request_id,
                    "user_id": impression.user_id,
                    "session_id": impression.session_id,
                    "content_id": impression.content_id,
                    "model_version": impression.model_version,
                    "ranking_model_version": impression.ranking_model_version,
                    "context": impression.context or {},
                    "created_at": impression.created_at,
                    "product_id": item.product_id,
                    "position": item.position,
                    "source": item.source,
                    "feature_snapshot": item.feature_snapshot or {},
                    "scores": item.scores or {},
                }
            )
        interactions = [
            {
                "event_id": row.event_id,
                "schema_version": row.schema_version,
                "request_id": row.request_id,
                "user_id": row.user_id,
                "product_id": row.product_id,
                "action": row.action,
                "context": row.context or {},
                "occurred_at": row.occurred_at,
            }
            for row in interaction_rows
        ]
        return build_ltr_training_samples_from_impression_records(
            flattened_items,
            interactions,
            impression_views=[
                {
                    "event_id": row.event_id,
                    "impression_id": row.impression_id,
                    "product_id": row.product_id,
                    "viewed_at": row.viewed_at,
                }
                for row in view_rows
            ],
            attribution_window_hours=int(self.config.ltr_attribution_window_hours),
        )

    async def get_two_tower_training_impression_negatives(
        self,
        *,
        limit: int = 50000,
        lookback_days: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """Read weak retrieval negatives from returned no-click and rejected candidates."""
        if not self.enabled:
            return []
        limit = max(0, int(limit))
        if limit <= 0:
            return []

        if lookback_days is None:
            lookback_days = int(self.config.ltr_impression_lookback_days)
        cutoff = None
        if int(lookback_days or 0) > 0:
            cutoff = _utc_now() - timedelta(days=int(lookback_days or 0))

        stmt = (
            select(RecommendationImpression)
            .order_by(RecommendationImpression.created_at.desc())
            .limit(limit)
        )
        if cutoff is not None:
            stmt = stmt.where(RecommendationImpression.created_at >= cutoff)

        async with self.session_factory() as session:
            result = await session.execute(stmt)
            impression_rows = result.scalars().all()

            impression_ids = {
                impression.impression_id for impression in impression_rows
            }
            item_rows = []
            interaction_rows = []
            view_rows = []
            if impression_ids:
                item_stmt = (
                    select(RecommendationImpressionItem)
                    .where(
                        RecommendationImpressionItem.impression_id.in_(
                            sorted(impression_ids)
                        )
                    )
                    .order_by(
                        RecommendationImpressionItem.impression_id.asc(),
                        RecommendationImpressionItem.position.asc(),
                    )
                )
                item_result = await session.execute(item_stmt)
                item_rows = item_result.scalars().all()
                view_rows = (
                    (
                        await session.execute(
                            select(RecommendationImpressionView).where(
                                RecommendationImpressionView.impression_id.in_(
                                    sorted(impression_ids)
                                )
                            )
                        )
                    )
                    .scalars()
                    .all()
                )

                user_ids = sorted(
                    {
                        impression.user_id
                        for impression in impression_rows
                        if impression.user_id
                    }
                )
                interaction_stmt = select(InteractionEvent).where(
                    InteractionEvent.context["impression_id"]
                    .as_string()
                    .in_(sorted(impression_ids))
                )
                if user_ids:
                    interaction_stmt = interaction_stmt.where(
                        InteractionEvent.user_id.in_(user_ids)
                    )
                if cutoff is not None:
                    interaction_stmt = interaction_stmt.where(
                        InteractionEvent.occurred_at >= cutoff
                    )
                interaction_result = await session.execute(interaction_stmt)
                interaction_rows = interaction_result.scalars().all()

        self._update_pool_metrics()

        impressions_by_id = {
            impression.impression_id: impression for impression in impression_rows
        }
        flattened_items: List[Dict[str, Any]] = []
        for item in item_rows:
            impression = impressions_by_id.get(item.impression_id)
            if impression is None:
                continue
            flattened_items.append(
                {
                    "impression_id": impression.impression_id,
                    "request_id": impression.request_id,
                    "user_id": impression.user_id,
                    "session_id": impression.session_id,
                    "content_id": impression.content_id,
                    "model_version": impression.model_version,
                    "ranking_model_version": impression.ranking_model_version,
                    "context": impression.context or {},
                    "created_at": impression.created_at,
                    "product_id": item.product_id,
                    "position": item.position,
                    "source": item.source,
                    "feature_snapshot": item.feature_snapshot or {},
                    "scores": item.scores or {},
                }
            )
        interactions = [
            {
                "event_id": row.event_id,
                "schema_version": row.schema_version,
                "request_id": row.request_id,
                "user_id": row.user_id,
                "product_id": row.product_id,
                "action": row.action,
                "context": row.context or {},
                "occurred_at": row.occurred_at,
            }
            for row in interaction_rows
        ]
        return build_two_tower_training_negatives_from_impression_records(
            flattened_items,
            interactions,
            impression_views=[
                {
                    "event_id": row.event_id,
                    "impression_id": row.impression_id,
                    "product_id": row.product_id,
                    "viewed_at": row.viewed_at,
                }
                for row in view_rows
            ],
        )

    async def get_training_interactions(
        self, limit: int = 50000
    ) -> List[Dict[str, Any]]:
        if not self.enabled:
            return []

        async with self.session_factory() as session:
            result = await session.execute(
                select(InteractionEvent)
                .order_by(InteractionEvent.occurred_at.desc())
                .limit(limit)
            )
            rows = result.scalars().all()
        self._update_pool_metrics()

        interactions: List[Dict[str, Any]] = []
        for row in rows:
            interactions.append(
                {
                    "event_id": row.event_id,
                    "schema_version": row.schema_version,
                    "request_id": row.request_id,
                    "user_id": row.user_id,
                    "product_id": row.product_id,
                    "action": row.action,
                    "context": row.context or {},
                    "timestamp": row.occurred_at.timestamp(),
                    "occurred_at": row.occurred_at.timestamp(),
                }
            )
        return interactions

    async def get_user_training_sequences(
        self,
        *,
        max_users: int = 10000,
        max_events_per_user: int = 200,
        since: Optional[Any] = None,
        min_sequence_length: int = 2,
        actions: Optional[Iterable[str]] = None,
    ) -> Dict[str, List[Dict[str, Any]]]:
        """Return bounded positive chronological interaction sequences per user."""
        if not self.enabled or max_users <= 0 or max_events_per_user <= 0:
            return {}

        selected_actions = tuple(actions or POSITIVE_SEQUENCE_ACTIONS)
        if not selected_actions:
            return {}

        conditions = [InteractionEvent.action.in_(selected_actions)]
        since_dt = _coerce_datetime(since)
        if since_dt is not None:
            conditions.append(InteractionEvent.occurred_at >= since_dt)

        min_sequence_length = max(1, int(min_sequence_length))
        eligible_users = (
            select(InteractionEvent.user_id)
            .where(*conditions)
            .group_by(InteractionEvent.user_id)
            .having(func.count(InteractionEvent.event_id) >= min_sequence_length)
            .order_by(
                func.max(InteractionEvent.occurred_at).desc(),
                InteractionEvent.user_id.asc(),
            )
            .limit(max_users)
            .subquery()
        )
        event_rank = (
            func.row_number()
            .over(
                partition_by=InteractionEvent.user_id,
                order_by=(
                    InteractionEvent.occurred_at.desc(),
                    InteractionEvent.event_id.desc(),
                ),
            )
            .label("event_rank")
        )
        ranked_events = (
            select(
                InteractionEvent.event_id,
                InteractionEvent.schema_version,
                InteractionEvent.request_id,
                InteractionEvent.user_id,
                InteractionEvent.product_id,
                InteractionEvent.action,
                InteractionEvent.context,
                InteractionEvent.occurred_at,
                event_rank,
            )
            .where(
                InteractionEvent.user_id.in_(select(eligible_users.c.user_id)),
                *conditions,
            )
            .subquery()
        )
        stmt = (
            select(ranked_events)
            .where(ranked_events.c.event_rank <= max_events_per_user)
            .order_by(
                ranked_events.c.user_id.asc(),
                ranked_events.c.occurred_at.asc(),
                ranked_events.c.event_id.asc(),
            )
        )

        async with self.session_factory() as session:
            result = await session.execute(stmt)
            rows = result.mappings().all()
        self._update_pool_metrics()

        return build_chronological_user_sequences(
            rows,
            max_events_per_user=max_events_per_user,
            min_sequence_length=min_sequence_length,
        )

    async def get_analytics_summary(self) -> Dict[str, Any]:
        if not self.enabled:
            return {
                "total_interactions": 0,
                "unique_users": 0,
                "unique_products": 0,
                "action_counts": {},
                "ctr": 0.0,
                "conversion_rate": 0.0,
                "timestamp": time.time(),
                "source": "postgres",
            }

        window_hours = max(1, int(self.config.analytics_window_hours))
        ttl_seconds = max(0, int(self.config.analytics_summary_cache_ttl_seconds))
        now = time.time()
        if ttl_seconds > 0:
            cached = self._analytics_summary_cache.get(window_hours)
            if cached is not None:
                cached_at, cached_summary = cached
                if now - cached_at < ttl_seconds:
                    return _copy_analytics_summary(cached_summary)

        cutoff = _utc_now() - timedelta(hours=window_hours)

        async with self.session_factory() as session:
            totals_result = await session.execute(
                select(
                    func.count(InteractionEvent.event_id),
                    func.count(func.distinct(InteractionEvent.user_id)),
                    func.count(func.distinct(InteractionEvent.product_id)),
                ).where(InteractionEvent.occurred_at >= cutoff)
            )
            total_interactions, unique_users, unique_products = totals_result.one()

            action_rows = await session.execute(
                select(InteractionEvent.action, func.count(InteractionEvent.event_id))
                .where(InteractionEvent.occurred_at >= cutoff)
                .group_by(InteractionEvent.action)
            )

        action_counts = Counter({action: count for action, count in action_rows.all()})
        self._update_pool_metrics()
        clicks = action_counts.get("click", 0)
        purchases = action_counts.get("purchase", 0)
        views = action_counts.get("view", 0)
        ctr = clicks / max(views, 1)
        conversion_rate = purchases / max(clicks, 1)

        summary = {
            "total_interactions": int(total_interactions or 0),
            "unique_users": int(unique_users or 0),
            "unique_products": int(unique_products or 0),
            "action_counts": dict(action_counts),
            "ctr": round(ctr, 4),
            "conversion_rate": round(conversion_rate, 4),
            "timestamp": now,
            "source": "postgres",
            "window_hours": window_hours,
        }
        if ttl_seconds > 0:
            self._analytics_summary_cache[window_hours] = (
                now,
                _copy_analytics_summary(summary),
            )
        return summary

    async def upsert_content_job(
        self,
        content_id: str,
        filename: Optional[str],
        storage_path: Optional[str],
        user_id: Optional[str],
        priority: str,
        status: str,
        payload: Optional[Dict[str, Any]] = None,
        error_message: Optional[str] = None,
    ) -> None:
        if not self.enabled:
            return

        stmt = pg_insert(ContentJob).values(
            content_id=content_id,
            filename=filename,
            storage_path=storage_path,
            user_id=user_id,
            priority=priority,
            status=status,
            error_message=error_message,
            payload=payload or {},
            updated_at=_utc_now(),
        )
        stmt = stmt.on_conflict_do_update(
            index_elements=[ContentJob.content_id],
            set_={
                "filename": filename,
                "storage_path": storage_path,
                "user_id": user_id,
                "priority": priority,
                "status": status,
                "error_message": error_message,
                "payload": payload or {},
                "updated_at": _utc_now(),
            },
        )
        async with self.session_factory.begin() as session:
            await session.execute(stmt)
        self._update_pool_metrics()

    async def stage_content_task(
        self,
        task: PreparedContentTask,
        *,
        filename: Optional[str],
        storage_path: str,
        user_id: Optional[str],
        priority: str,
        request_id: Optional[str],
        idempotency_key: Optional[str] = None,
        request_fingerprint: Optional[str] = None,
    ) -> str:
        """Atomically persist the current content job and its Kafka outbox row.

        Raises ``ContentIdempotencyKeyInUse`` when another job already owns the
        (user_id, idempotency_key) pair; nothing is committed in that case.
        """
        if not self.enabled:
            raise RuntimeError("content task outbox requires Postgres")
        now = _utc_now()
        job_values = {
            "filename": filename,
            "storage_path": storage_path,
            "user_id": user_id,
            "priority": priority,
            "status": "pending_publish",
            "error_message": None,
            "payload": {"request_id": request_id},
            "pipeline_version": task.pipeline_version,
            "task_event_id": task.event_id,
            "updated_at": now,
        }
        if idempotency_key is not None:
            job_values["idempotency_key"] = idempotency_key
            job_values["request_fingerprint"] = request_fingerprint
        job_stmt = pg_insert(ContentJob).values(
            content_id=task.content_id, **job_values
        )
        job_stmt = job_stmt.on_conflict_do_update(
            index_elements=[ContentJob.content_id],
            set_=job_values,
        )
        outbox_stmt = (
            pg_insert(ContentTaskOutbox)
            .values(
                event_id=task.event_id,
                content_id=task.content_id,
                pipeline_version=task.pipeline_version,
                payload_hash=task.payload_hash,
                event_payload=task.payload,
                priority_rank=task.priority_rank,
                next_attempt_at=now,
            )
            .on_conflict_do_nothing(index_elements=[ContentTaskOutbox.event_id])
        )
        try:
            async with self.session_factory.begin() as session:
                existing = await session.get(ContentTaskOutbox, task.event_id)
                if (
                    existing is not None
                    and existing.payload_hash != task.payload_hash
                ):
                    raise ValueError("content task outbox event_id payload collision")
                await session.execute(job_stmt)
                await session.execute(outbox_stmt)
        except IntegrityError as exc:
            if CONTENT_UPLOAD_IDEMPOTENCY_INDEX in str(exc.orig or exc):
                raise ContentIdempotencyKeyInUse(str(idempotency_key)) from exc
            raise
        self._update_pool_metrics()
        return "duplicate" if existing is not None else "inserted"

    async def reserve_direct_upload(
        self,
        *,
        content_id: str,
        filename: str,
        user_id: str,
        priority: str,
        request_id: Optional[str],
        incoming_uri: str,
        declared_size_bytes: int,
        declared_content_type: str,
        upload_expires_at: float,
        max_pending_per_user: int,
        complete_grace_seconds: int,
        idempotency_key: Optional[str] = None,
        request_fingerprint: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Insert an ``awaiting_upload`` job for a direct upload.

        The job has no storage_path and no outbox row until
        ``finalize_direct_upload``. Raises ``ContentUploadReservationLimit`` when
        the user already has ``max_pending_per_user`` reservations that can
        still be completed (URL expiry plus ``complete_grace_seconds`` not yet
        passed), and ``ContentIdempotencyKeyInUse`` when another job owns the key.
        """
        if not self.enabled:
            raise RuntimeError("direct uploads require Postgres")
        if not user_id:
            raise ValueError("direct uploads require a user_id")
        now = _utc_now()
        row = ContentJob(
            content_id=content_id,
            filename=filename,
            storage_path=None,
            user_id=user_id,
            priority=priority,
            status=CONTENT_AWAITING_UPLOAD_STATUS,
            error_message=None,
            payload={"request_id": request_id, "incoming_uri": incoming_uri},
            pipeline_version=None,
            task_event_id=None,
            idempotency_key=idempotency_key,
            request_fingerprint=request_fingerprint if idempotency_key else None,
            declared_size_bytes=int(declared_size_bytes),
            declared_content_type=declared_content_type,
            upload_expires_at=datetime.fromtimestamp(
                float(upload_expires_at), tz=timezone.utc
            ),
            created_at=now,
            updated_at=now,
        )
        try:
            async with self.session_factory.begin() as session:
                # One reservation at a time per user, so concurrent requests
                # cannot both pass the cap. Released at commit.
                await session.execute(
                    select(
                        func.pg_advisory_xact_lock(
                            func.hashtextextended(
                                f"content-direct-upload:{user_id}", 0
                            )
                        )
                    )
                )
                pending = (
                    await session.execute(
                        select(func.count())
                        .select_from(ContentJob)
                        .where(
                            ContentJob.user_id == user_id,
                            ContentJob.status == CONTENT_AWAITING_UPLOAD_STATUS,
                            # /complete accepts a reservation until its URL
                            # expiry plus the grace period, so count it until then.
                            ContentJob.upload_expires_at
                            > func.now()
                            - timedelta(seconds=max(0, int(complete_grace_seconds))),
                        )
                    )
                ).scalar_one()
                if int(pending) >= int(max_pending_per_user):
                    raise ContentUploadReservationLimit(user_id)
                session.add(row)
                await session.flush()
        except IntegrityError as exc:
            if CONTENT_UPLOAD_IDEMPOTENCY_INDEX in str(exc.orig or exc):
                raise ContentIdempotencyKeyInUse(str(idempotency_key)) from exc
            raise
        self._update_pool_metrics()
        return _content_job_dict(row)

    async def finalize_direct_upload(
        self,
        task: PreparedContentTask,
        *,
        storage_path: str,
    ) -> Tuple[bool, Optional[Dict[str, Any]]]:
        """Stage a reserved direct upload: ``awaiting_upload`` -> ``pending_publish``.

        Writes storage_path and the outbox row in one transaction, like
        ``stage_content_task``. Returns ``(True, job)`` when this call staged
        it, ``(False, job)`` with the current job when it was no longer
        awaiting upload (another /complete won, or it expired), and
        ``(False, None)`` when the job does not exist.
        """
        if not self.enabled:
            raise RuntimeError("content task outbox requires Postgres")
        now = _utc_now()
        outbox_stmt = (
            pg_insert(ContentTaskOutbox)
            .values(
                event_id=task.event_id,
                content_id=task.content_id,
                pipeline_version=task.pipeline_version,
                payload_hash=task.payload_hash,
                event_payload=task.payload,
                priority_rank=task.priority_rank,
                next_attempt_at=now,
            )
            .on_conflict_do_nothing(index_elements=[ContentTaskOutbox.event_id])
        )
        async with self.session_factory.begin() as session:
            row = await session.get(ContentJob, task.content_id, with_for_update=True)
            if row is None:
                return False, None
            if row.status != CONTENT_AWAITING_UPLOAD_STATUS:
                return False, _content_job_dict(row)
            existing = await session.get(ContentTaskOutbox, task.event_id)
            if existing is not None and existing.payload_hash != task.payload_hash:
                raise ValueError("content task outbox event_id payload collision")
            row.status = "pending_publish"
            row.storage_path = storage_path
            row.pipeline_version = task.pipeline_version
            row.task_event_id = task.event_id
            row.error_message = None
            row.updated_at = now
            await session.flush()
            await session.execute(outbox_stmt)
            job = _content_job_dict(row)
        self._update_pool_metrics()
        return True, job

    async def expire_direct_uploads(
        self, *, grace_seconds: int, batch_size: int = 100
    ) -> int:
        """Mark reservations not completed within their URL TTL plus grace as expired.

        Uses the database clock and SKIP LOCKED, so it never waits on a
        concurrent /complete; that row is retried on the next pass.
        """
        if not self.enabled:
            return 0
        cutoff = func.now() - timedelta(seconds=max(0, int(grace_seconds)))
        candidates = (
            select(ContentJob.content_id)
            .where(
                ContentJob.status == CONTENT_AWAITING_UPLOAD_STATUS,
                ContentJob.upload_expires_at < cutoff,
            )
            .order_by(ContentJob.upload_expires_at)
            .limit(max(1, int(batch_size)))
            .with_for_update(skip_locked=True)
        )
        async with self.session_factory.begin() as session:
            content_ids = (await session.execute(candidates)).scalars().all()
            if not content_ids:
                return 0
            result = await session.execute(
                update(ContentJob)
                .where(
                    ContentJob.content_id.in_(content_ids),
                    ContentJob.status == CONTENT_AWAITING_UPLOAD_STATUS,
                )
                .values(
                    status=CONTENT_UPLOAD_EXPIRED_STATUS,
                    error_message="Direct upload was not completed before it expired",
                    updated_at=_utc_now(),
                )
            )
        self._update_pool_metrics()
        return int(result.rowcount or 0)

    async def claim_content_task_outbox(
        self, *, worker_id: str, batch_size: int, lease_seconds: int
    ) -> List[Dict[str, Any]]:
        if not self.enabled:
            return []
        now = _utc_now()
        lease_until = now + timedelta(seconds=max(1, int(lease_seconds)))
        statement = (
            select(ContentTaskOutbox)
            .where(
                ContentTaskOutbox.published_at.is_(None),
                ContentTaskOutbox.terminal_at.is_(None),
                ContentTaskOutbox.next_attempt_at <= now,
                or_(
                    ContentTaskOutbox.claim_expires_at.is_(None),
                    ContentTaskOutbox.claim_expires_at < now,
                ),
            )
            # Higher-priority tasks first, then oldest first.
            .order_by(
                ContentTaskOutbox.priority_rank,
                ContentTaskOutbox.created_at,
                ContentTaskOutbox.event_id,
            )
            .limit(max(1, int(batch_size)))
            .with_for_update(skip_locked=True)
        )
        async with self.session_factory.begin() as session:
            rows = (await session.execute(statement)).scalars().all()
            events = []
            for row in rows:
                row.claimed_by = worker_id
                row.claim_expires_at = lease_until
                row.attempts = int(row.attempts or 0) + 1
                events.append(dict(row.event_payload or {}))
        self._update_pool_metrics()
        return events

    async def claim_content_task_outbox_event(
        self, event_id: str, *, worker_id: str, lease_seconds: int
    ) -> Optional[Dict[str, Any]]:
        if not self.enabled:
            return None
        now = _utc_now()
        async with self.session_factory.begin() as session:
            row = await session.get(ContentTaskOutbox, event_id, with_for_update=True)
            if (
                row is None
                or row.published_at is not None
                or row.terminal_at is not None
                or (
                    row.claim_expires_at is not None
                    and row.claim_expires_at >= now
                    and row.claimed_by != worker_id
                )
            ):
                return None
            row.claimed_by = worker_id
            row.claim_expires_at = now + timedelta(seconds=max(1, int(lease_seconds)))
            row.attempts = int(row.attempts or 0) + 1
            return dict(row.event_payload or {})

    async def mark_content_task_outbox_published(
        self, event_id: str, *, worker_id: str
    ) -> bool:
        if not self.enabled:
            return False
        now = _utc_now()
        async with self.session_factory.begin() as session:
            result = await session.execute(
                update(ContentTaskOutbox)
                .where(
                    ContentTaskOutbox.event_id == event_id,
                    ContentTaskOutbox.published_at.is_(None),
                    ContentTaskOutbox.claimed_by == worker_id,
                    ContentTaskOutbox.claim_expires_at >= now,
                )
                .values(
                    published_at=now,
                    claimed_by=None,
                    claim_expires_at=None,
                    last_error=None,
                )
                .returning(ContentTaskOutbox.content_id)
            )
            content_id = result.scalar_one_or_none()
            if content_id is not None:
                # Only a job still waiting for this publish becomes queued: a
                # worker may already have claimed it (the publish was acked
                # before this mark), or a re-publish after a lost mark may
                # find it finished. Neither must go back to queued.
                await session.execute(
                    update(ContentJob)
                    .where(
                        ContentJob.content_id == content_id,
                        ContentJob.task_event_id == event_id,
                        ContentJob.status == "pending_publish",
                    )
                    .values(status="queued", error_message=None, updated_at=now)
                )
        self._update_pool_metrics()
        return content_id is not None

    async def mark_content_task_outbox_failed(
        self, event_id: str, error: str, *, worker_id: str
    ) -> bool:
        if not self.enabled:
            return False
        now = _utc_now()
        async with self.session_factory.begin() as session:
            row = await session.get(ContentTaskOutbox, event_id, with_for_update=True)
            if (
                row is None
                or row.claimed_by != worker_id
                or row.published_at is not None
            ):
                return False
            delay = min(300, 2 ** min(max(0, int(row.attempts or 1) - 1), 8))
            row.last_error = str(error)[:4000]
            row.claimed_by = None
            row.claim_expires_at = None
            row.next_attempt_at = now + timedelta(seconds=delay)
        self._update_pool_metrics()
        return True

    async def get_content_task_outbox_stats(self) -> Dict[str, Any]:
        if not self.enabled:
            return {"pending": 0, "oldest_age_seconds": 0.0}
        now = _utc_now()
        async with self.session_factory() as session:
            pending, oldest = (
                await session.execute(
                    select(
                        func.count(ContentTaskOutbox.event_id),
                        func.min(ContentTaskOutbox.created_at),
                    ).where(
                        ContentTaskOutbox.published_at.is_(None),
                        ContentTaskOutbox.terminal_at.is_(None),
                    )
                )
            ).one()
        age = max(0.0, (now - oldest).total_seconds()) if oldest else 0.0
        return {"pending": int(pending or 0), "oldest_age_seconds": age}

    async def get_content_oldest_queued_seconds(self) -> Dict[str, float]:
        """How long the oldest ``queued`` job of each priority has waited.

        A job is ``queued`` from its Kafka publish (which sets ``updated_at``)
        until a worker claims it, so this is time spent waiting for a worker.
        A queued job whose run already completed is left out: it is not
        waiting, and its next delivery marks it completed. Every priority is
        reported, with 0 when none is queued.
        """
        ages = {priority: 0.0 for priority in CONTENT_PRIORITIES}
        if not self.enabled:
            return ages
        now = _utc_now()
        run_completed = (
            select(ContentProcessingRun.content_id)
            .where(
                ContentProcessingRun.content_id == ContentJob.content_id,
                ContentProcessingRun.task_event_id == ContentJob.task_event_id,
                ContentProcessingRun.status == "completed",
            )
            .exists()
        )
        async with self.session_factory() as session:
            rows = (
                await session.execute(
                    select(ContentJob.priority, func.min(ContentJob.updated_at))
                    .where(ContentJob.status == "queued", ~run_completed)
                    .group_by(ContentJob.priority)
                )
            ).all()
        self._update_pool_metrics()
        for priority, oldest in rows:
            if oldest is None:
                continue
            key = normalize_content_priority(priority)
            ages[key] = max(ages[key], (now - oldest).total_seconds())
        return ages

    async def mark_content_task_missing_object(
        self, event_id: str, *, worker_id: str
    ) -> bool:
        now = _utc_now()
        async with self.session_factory.begin() as session:
            result = await session.execute(
                update(ContentTaskOutbox)
                .where(
                    ContentTaskOutbox.event_id == event_id,
                    ContentTaskOutbox.published_at.is_(None),
                    ContentTaskOutbox.terminal_at.is_(None),
                    ContentTaskOutbox.claimed_by == worker_id,
                )
                .values(
                    terminal_at=now,
                    terminal_reason="missing_object",
                    last_error="Uploaded object is missing before Kafka publish",
                    claimed_by=None,
                    claim_expires_at=None,
                )
                .returning(ContentTaskOutbox.content_id)
            )
            content_id = result.scalar_one_or_none()
            if content_id:
                await session.execute(
                    update(ContentJob)
                    .where(ContentJob.content_id == content_id)
                    .values(
                        status="failed_missing_object",
                        error_message="Uploaded object is missing",
                        updated_at=now,
                    )
                )
        return content_id is not None

    async def prune_content_task_outbox(self, *, retention_days: int = 7) -> int:
        if not self.enabled:
            return 0
        cutoff = _utc_now() - timedelta(days=max(1, int(retention_days)))
        async with self.session_factory.begin() as session:
            result = await session.execute(
                delete(ContentTaskOutbox).where(
                    ContentTaskOutbox.published_at.is_not(None),
                    ContentTaskOutbox.published_at < cutoff,
                )
            )
        return int(result.rowcount or 0)

    async def claim_content_processing_run(
        self,
        *,
        content_id: str,
        pipeline_version: str,
        task_event_id: str,
        worker_id: str,
        lease_seconds: int,
    ) -> Dict[str, Any]:
        if not self.enabled:
            raise RuntimeError("content processing lease requires Postgres")
        async with self.session_factory.begin() as session:
            # Leases use the database clock, the same clock the reaper compares
            # against, so app/DB clock skew cannot expire a live lease.
            now = await _database_now(session)
            lease_until = now + timedelta(seconds=max(30, int(lease_seconds)))
            job = await session.get(ContentJob, content_id, with_for_update=True)
            if job is not None and (
                (
                    job.pipeline_version is not None
                    and job.pipeline_version != pipeline_version
                )
                or (
                    job.task_event_id is not None and job.task_event_id != task_event_id
                )
            ):
                return {
                    "outcome": "superseded",
                    "current_pipeline_version": job.pipeline_version,
                    "current_task_event_id": job.task_event_id,
                }
            row = await session.get(
                ContentProcessingRun,
                (content_id, pipeline_version),
                with_for_update=True,
            )
            if row is not None and row.status == "completed":
                # A redelivery of a finished task. Its job can still say it is
                # waiting: marked queued by a publish acknowledged before the
                # run finished (before that mark was fixed), or republished by
                # hand. Finish it too.
                if job is not None and job.status in (
                    "pending_publish",
                    "queued",
                    "processing",
                ):
                    job.status = "completed"
                    job.error_message = None
                    job.updated_at = now
                return {
                    "outcome": "completed",
                    "artifact_uri": row.artifact_uri,
                    "artifact_sha256": row.artifact_sha256,
                }
            if (
                row is not None
                and row.status == "processing"
                and row.lease_expires_at is not None
                and row.lease_expires_at >= now
                and row.lease_owner != worker_id
            ):
                return {
                    "outcome": "lease_held",
                    "lease_expires_at": row.lease_expires_at,
                }
            if row is None:
                row = ContentProcessingRun(
                    content_id=content_id,
                    pipeline_version=pipeline_version,
                    task_event_id=task_event_id,
                    status="processing",
                    attempts=1,
                    lease_owner=worker_id,
                    lease_expires_at=lease_until,
                    updated_at=now,
                )
                session.add(row)
            else:
                if row.task_event_id != task_event_id:
                    raise ValueError("content processing task_event_id collision")
                row.status = "processing"
                row.attempts = int(row.attempts or 0) + 1
                row.last_error = None
                row.lease_owner = worker_id
                row.lease_expires_at = lease_until
                row.updated_at = now
            attempts = int(row.attempts)
            await session.execute(
                update(ContentJob)
                .where(
                    ContentJob.content_id == content_id,
                    or_(
                        ContentJob.pipeline_version == pipeline_version,
                        ContentJob.pipeline_version.is_(None),
                    ),
                    or_(
                        ContentJob.task_event_id == task_event_id,
                        ContentJob.task_event_id.is_(None),
                    ),
                )
                .values(
                    status="processing",
                    error_message=None,
                    pipeline_version=pipeline_version,
                    task_event_id=task_event_id,
                    updated_at=now,
                )
            )
        self._update_pool_metrics()
        # attempts == 1: no worker has started this task before.
        return {
            "outcome": "acquired",
            "lease_expires_at": lease_until,
            "attempts": attempts,
        }

    async def renew_content_processing_lease(
        self,
        *,
        content_id: str,
        pipeline_version: str,
        worker_id: str,
        lease_seconds: int,
    ) -> bool:
        if not self.enabled:
            return False
        result = None
        async with self.session_factory.begin() as session:
            result = await session.execute(
                update(ContentProcessingRun)
                .where(
                    ContentProcessingRun.content_id == content_id,
                    ContentProcessingRun.pipeline_version == pipeline_version,
                    ContentProcessingRun.status == "processing",
                    ContentProcessingRun.lease_owner == worker_id,
                    ContentProcessingRun.lease_expires_at >= func.now(),
                )
                .values(
                    lease_expires_at=func.now()
                    + timedelta(seconds=max(30, int(lease_seconds))),
                    updated_at=func.now(),
                )
            )
        return bool(result.rowcount)

    async def assert_content_processing_lease(
        self, *, content_id: str, pipeline_version: str, worker_id: str
    ) -> bool:
        if not self.enabled:
            return False
        async with self.session_factory() as session:
            now = await _database_now(session)
            row = await session.get(
                ContentProcessingRun, (content_id, pipeline_version)
            )
        return bool(
            row is not None
            and row.status == "processing"
            and row.lease_owner == worker_id
            and row.lease_expires_at is not None
            and row.lease_expires_at >= now
        )

    async def fail_content_processing_run(
        self,
        *,
        content_id: str,
        pipeline_version: str,
        worker_id: str,
        error: str,
    ) -> bool:
        if not self.enabled:
            return False
        now = _utc_now()
        async with self.session_factory.begin() as session:
            result = await session.execute(
                update(ContentProcessingRun)
                .where(
                    ContentProcessingRun.content_id == content_id,
                    ContentProcessingRun.pipeline_version == pipeline_version,
                    ContentProcessingRun.status == "processing",
                    ContentProcessingRun.lease_owner == worker_id,
                )
                .values(
                    status="failed",
                    last_error=str(error)[:4000],
                    lease_owner=None,
                    lease_expires_at=None,
                    updated_at=now,
                )
            )
            if result.rowcount:
                await session.execute(
                    update(ContentJob)
                    .where(
                        ContentJob.content_id == content_id,
                        ContentJob.pipeline_version == pipeline_version,
                    )
                    .values(
                        status="failed",
                        error_message=str(error)[:4000],
                        updated_at=now,
                    )
                )
        self._update_pool_metrics()
        return bool(result.rowcount)

    async def complete_content_processing_run(
        self,
        *,
        content_id: str,
        pipeline_version: str,
        worker_id: str,
        features: Dict[str, Any],
        schema_version: str,
        artifact_uri: Optional[str],
        artifact_sha256: Optional[str],
    ) -> bool:
        """Atomically activate durable features and complete the owned run.

        Features with a v4 artifact are stored as a serving view.
        """
        if not self.enabled:
            return False
        features = content_serving_view_fields(features)
        async with self.session_factory.begin() as session:
            now = await _database_now(session)
            result = await session.execute(
                update(ContentProcessingRun)
                .where(
                    ContentProcessingRun.content_id == content_id,
                    ContentProcessingRun.pipeline_version == pipeline_version,
                    ContentProcessingRun.status == "processing",
                    ContentProcessingRun.lease_owner == worker_id,
                    ContentProcessingRun.lease_expires_at >= now,
                )
                .values(
                    status="completed",
                    lease_owner=None,
                    lease_expires_at=None,
                    artifact_uri=artifact_uri,
                    artifact_sha256=artifact_sha256,
                    completed_at=now,
                    updated_at=now,
                )
            )
            if not result.rowcount:
                return False
            artifact_stmt = pg_insert(ContentFeatureArtifact).values(
                content_id=content_id,
                schema_version=schema_version,
                features=features,
                updated_at=now,
            )
            artifact_stmt = artifact_stmt.on_conflict_do_update(
                index_elements=[ContentFeatureArtifact.content_id],
                set_={
                    "schema_version": schema_version,
                    "features": features,
                    "updated_at": now,
                },
            )
            await session.execute(artifact_stmt)
            job_result = await session.execute(
                update(ContentJob)
                .where(
                    ContentJob.content_id == content_id,
                    ContentJob.pipeline_version == pipeline_version,
                )
                .values(status="completed", error_message=None, updated_at=now)
            )
            if not job_result.rowcount:
                raise RuntimeError(
                    "content job pipeline version changed during processing"
                )
        self._update_pool_metrics()
        return True

    async def upsert_content_feature_artifact(
        self,
        content_id: str,
        features: Dict[str, Any],
        *,
        schema_version: str,
    ) -> None:
        """Store durable features; features with a v4 artifact as a serving view."""
        if not self.enabled:
            return
        features = content_serving_view_fields(features)
        stmt = pg_insert(ContentFeatureArtifact).values(
            content_id=content_id,
            schema_version=schema_version,
            features=features,
            updated_at=_utc_now(),
        )
        stmt = stmt.on_conflict_do_update(
            index_elements=[ContentFeatureArtifact.content_id],
            set_={
                "schema_version": schema_version,
                "features": features,
                "updated_at": _utc_now(),
            },
        )
        async with self.session_factory.begin() as session:
            await session.execute(stmt)
        self._update_pool_metrics()

    async def get_content_feature_artifact(
        self, content_id: str, *, hot_path: bool = False
    ) -> Optional[Dict[str, Any]]:
        """Durable content features; ``hot_path`` bounds the statement time."""
        if not self.enabled:
            return None
        session_scope = (
            self._hot_path_session() if hot_path else self.session_factory()
        )
        async with session_scope as session:
            row = await session.get(ContentFeatureArtifact, content_id)
        self._update_pool_metrics()
        return dict(row.features) if row is not None else None

    async def replace_content_feature_artifact(
        self,
        content_id: str,
        features: Dict[str, Any],
        *,
        schema_version: str,
        expected_artifact_sha256: str,
    ) -> bool:
        """Store features in place of a row that still references the artifact
        ``expected_artifact_sha256``. False when the row is gone or now
        references another artifact, e.g. because the content was reprocessed.

        Like ``upsert_content_feature_artifact``, features with a v4 artifact
        are stored as a serving view.
        """
        if not expected_artifact_sha256:
            raise ValueError("expected_artifact_sha256 is required")
        if not self.enabled:
            return False
        features = content_serving_view_fields(features)
        statement = (
            update(ContentFeatureArtifact)
            .where(
                ContentFeatureArtifact.content_id == content_id,
                ContentFeatureArtifact.features["artifact_sha256"].as_string()
                == expected_artifact_sha256,
            )
            .values(
                schema_version=schema_version,
                features=features,
                updated_at=_utc_now(),
            )
        )
        async with self.session_factory.begin() as session:
            result = await session.execute(statement)
        self._update_pool_metrics()
        return bool(result.rowcount)

    async def list_whole_content_feature_ids(
        self, *, after: Optional[str] = None, limit: int = 100
    ) -> List[str]:
        """Ids of content whose durable features are stored whole, in id order.

        Every row that is not a serving view, starting after ``after``. Paging
        by id moves past rows a caller cannot slim, so they never fill a page
        again.
        """
        if not self.enabled:
            return []
        externalized = ContentFeatureArtifact.features[
            "heavy_fields_externalized"
        ].as_boolean()
        statement = (
            select(ContentFeatureArtifact.content_id)
            .where(or_(externalized.is_(None), externalized.is_(False)))
            .order_by(ContentFeatureArtifact.content_id)
            .limit(max(1, int(limit)))
        )
        if after is not None:
            statement = statement.where(ContentFeatureArtifact.content_id > after)
        async with self.session_factory() as session:
            content_ids = (await session.execute(statement)).scalars().all()
        self._update_pool_metrics()
        return list(content_ids)

    async def list_content_jobs_missing_feature_artifact(
        self,
        *,
        limit: int = 100,
        current_schema_versions: Sequence[str] = (
            "temporal_multimodal_v2",
            "temporal_multimodal_v3",
        ),
    ) -> List[Dict[str, Any]]:
        """Completed durable uploads whose features are missing or outdated.

        ``current_schema_versions`` are the content schemas that need no
        backfill. A newer schema includes the older one's fields (v3 adds the
        retrieval embedding to v2), so a backfill for v2 lists both.
        """
        if isinstance(current_schema_versions, str):
            current_schema_versions = (current_schema_versions,)
        versions = sorted({str(version) for version in current_schema_versions})
        if not versions:
            raise ValueError("current_schema_versions must not be empty")
        if not self.enabled:
            return []
        statement = (
            select(ContentJob)
            .outerjoin(
                ContentFeatureArtifact,
                ContentFeatureArtifact.content_id == ContentJob.content_id,
            )
            .where(
                ContentJob.status == "completed",
                ContentJob.storage_path.is_not(None),
                or_(
                    ContentFeatureArtifact.content_id.is_(None),
                    ContentFeatureArtifact.schema_version.not_in(versions),
                ),
            )
            .order_by(ContentJob.created_at, ContentJob.content_id)
            .limit(max(1, int(limit)))
        )
        async with self.session_factory() as session:
            rows = (await session.execute(statement)).scalars().all()
        self._update_pool_metrics()
        return [
            {
                "content_id": row.content_id,
                "filename": row.filename,
                "storage_path": row.storage_path,
                "user_id": row.user_id,
                "priority": row.priority,
            }
            for row in rows
        ]

    async def list_content_jobs_with_feature_artifact_schema(
        self,
        schema_versions: Sequence[str],
        *,
        limit: int = 100,
    ) -> List[Dict[str, Any]]:
        """Completed content whose features have one of ``schema_versions``
        and point at an immutable artifact: what an upgrade backfill can read.

        Rows it could not upgrade (no artifact row, no artifact reference) are
        left out, so they cannot fill every ``limit`` and stall the backfill.
        """
        if isinstance(schema_versions, str):
            schema_versions = (schema_versions,)
        versions = sorted({str(version) for version in schema_versions})
        if not versions:
            raise ValueError("schema_versions must not be empty")
        if not self.enabled:
            return []
        artifact_sha256 = ContentFeatureArtifact.features["artifact_sha256"].as_string()
        statement = (
            select(ContentJob.content_id, ContentFeatureArtifact.schema_version)
            .join(
                ContentFeatureArtifact,
                ContentFeatureArtifact.content_id == ContentJob.content_id,
            )
            .where(
                ContentJob.status == "completed",
                ContentFeatureArtifact.schema_version.in_(versions),
                artifact_sha256.is_not(None),
                artifact_sha256 != "",
            )
            .order_by(ContentJob.created_at, ContentJob.content_id)
            .limit(max(1, int(limit)))
        )
        async with self.session_factory() as session:
            rows = (await session.execute(statement)).all()
        self._update_pool_metrics()
        return [
            {"content_id": content_id, "schema_version": schema_version}
            for content_id, schema_version in rows
        ]

    async def update_content_job_status(
        self,
        content_id: str,
        status: str,
        *,
        error_message: Optional[str] = None,
        storage_path: Optional[str] = None,
        payload: Optional[Dict[str, Any]] = None,
    ) -> None:
        if not self.enabled:
            return

        updated_at = _utc_now()
        stmt = pg_insert(ContentJob).values(
            content_id=content_id,
            filename=None,
            storage_path=storage_path,
            user_id=None,
            priority="normal",
            status=status,
            error_message=error_message,
            payload=payload or {},
            updated_at=updated_at,
        )
        update_values = {
            "status": status,
            "error_message": error_message,
            "updated_at": updated_at,
        }
        if storage_path is not None:
            update_values["storage_path"] = storage_path
        if payload is not None:
            update_values["payload"] = payload
        stmt = stmt.on_conflict_do_update(
            index_elements=[ContentJob.content_id],
            set_=update_values,
        )
        async with self.session_factory.begin() as session:
            await session.execute(stmt)
        self._update_pool_metrics()

    async def get_content_job(self, content_id: str) -> Optional[Dict[str, Any]]:
        if not self.enabled:
            return None

        async with self.session_factory() as session:
            row = await session.get(ContentJob, content_id)
        self._update_pool_metrics()
        return _content_job_dict(row) if row is not None else None

    async def get_content_job_by_idempotency_key(
        self, *, user_id: Optional[str], idempotency_key: str
    ) -> Optional[Dict[str, Any]]:
        """Return the job that owns an upload Idempotency-Key for this user."""
        if not self.enabled:
            return None
        statement = select(ContentJob).where(
            func.coalesce(ContentJob.user_id, "") == (user_id or ""),
            ContentJob.idempotency_key == idempotency_key,
        )
        async with self.session_factory() as session:
            row = (await session.execute(statement)).scalars().first()
        self._update_pool_metrics()
        return _content_job_dict(row) if row is not None else None

    async def filter_referenced_storage_paths(
        self, storage_paths: Iterable[str]
    ) -> Set[str]:
        """Return the subset of storage paths still referenced by a content job.

        Raises when the store is disabled: an empty answer would mark every
        upload as an orphan and the reconciler would delete it.
        """
        if not self.enabled:
            raise RuntimeError(
                "cannot check upload references: the system store is disabled "
                "(DATABASE_ENABLE=false)"
            )
        candidates = sorted({str(path) for path in storage_paths if path})
        if not candidates:
            return set()
        async with self.session_factory() as session:
            rows = (
                (
                    await session.execute(
                        select(ContentJob.storage_path).where(
                            ContentJob.storage_path.in_(candidates)
                        )
                    )
                )
                .scalars()
                .all()
            )
        self._update_pool_metrics()
        return {str(path) for path in rows if path}

    async def redrive_expired_content_processing_runs(
        self,
        *,
        grace_seconds: int,
        max_redrives: int,
        batch_size: int = 100,
    ) -> Dict[str, int]:
        """Re-publish the outbox row of runs whose processing lease expired.

        A run stays ``processing`` with an expired lease when its worker died
        mid-run (duplicate deliveries saw ``lease_held`` and committed their
        offsets). Resetting the existing outbox row republishes the same event_id,
        so the next claim takes over the expired lease. ``published_at <
        lease_expires_at`` ensures a run is redriven at most once per lease: the
        republished row is newer than the dead lease until a worker claims it.
        Uses the database clock and SKIP LOCKED so concurrent reapers are safe.
        """
        counts = {"redriven": 0, "exhausted": 0, "superseded": 0}
        if not self.enabled:
            return counts
        expired_before = func.now() - timedelta(seconds=max(0, int(grace_seconds)))
        expired_run = (
            ContentProcessingRun.status == "processing",
            ContentProcessingRun.lease_expires_at.is_not(None),
            ContentProcessingRun.lease_expires_at < expired_before,
        )
        candidates_statement = (
            select(
                ContentProcessingRun.content_id,
                ContentProcessingRun.pipeline_version,
            )
            .join(
                ContentTaskOutbox,
                ContentTaskOutbox.event_id == ContentProcessingRun.task_event_id,
            )
            .where(
                *expired_run,
                ContentTaskOutbox.terminal_at.is_(None),
                ContentTaskOutbox.published_at.is_not(None),
                ContentTaskOutbox.published_at < ContentProcessingRun.lease_expires_at,
            )
            .order_by(ContentProcessingRun.lease_expires_at)
            .limit(max(1, int(batch_size)))
        )
        async with self.session_factory.begin() as session:
            candidates = (await session.execute(candidates_statement)).all()
            rows = []
            # Lock in the claim path's order (job, then run, then outbox) and
            # never wait (SKIP LOCKED), so the reaper cannot deadlock with
            # claims or publishes; a busy row is simply retried next pass.
            for candidate in candidates:
                job = (
                    await session.execute(
                        select(ContentJob.task_event_id)
                        .where(ContentJob.content_id == candidate.content_id)
                        .with_for_update(skip_locked=True)
                    )
                ).one_or_none()
                if job is None:
                    continue
                run = (
                    await session.execute(
                        select(
                            ContentProcessingRun.task_event_id,
                            ContentProcessingRun.redrive_count,
                            ContentProcessingRun.lease_expires_at,
                        )
                        .where(
                            ContentProcessingRun.content_id == candidate.content_id,
                            ContentProcessingRun.pipeline_version
                            == candidate.pipeline_version,
                            *expired_run,
                        )
                        .with_for_update(skip_locked=True)
                    )
                ).one_or_none()
                if run is None:
                    continue
                outbox = (
                    await session.execute(
                        select(ContentTaskOutbox.event_id)
                        .where(
                            ContentTaskOutbox.event_id == run.task_event_id,
                            ContentTaskOutbox.terminal_at.is_(None),
                            ContentTaskOutbox.published_at.is_not(None),
                            ContentTaskOutbox.published_at < run.lease_expires_at,
                        )
                        .with_for_update(skip_locked=True)
                    )
                ).one_or_none()
                if outbox is None:
                    continue
                rows.append(
                    SimpleNamespace(
                        content_id=candidate.content_id,
                        pipeline_version=candidate.pipeline_version,
                        task_event_id=run.task_event_id,
                        redrive_count=run.redrive_count,
                        job_task_event_id=job.task_event_id,
                    )
                )
            for row in rows:
                run_filter = (
                    ContentProcessingRun.content_id == row.content_id,
                    ContentProcessingRun.pipeline_version == row.pipeline_version,
                )
                if (
                    row.job_task_event_id is not None
                    and row.job_task_event_id != row.task_event_id
                ):
                    await session.execute(
                        update(ContentProcessingRun)
                        .where(*run_filter)
                        .values(
                            status="failed",
                            last_error="superseded by a newer content task",
                            lease_owner=None,
                            lease_expires_at=None,
                            updated_at=func.now(),
                        )
                    )
                    counts["superseded"] += 1
                    continue
                redrives = int(row.redrive_count or 0)
                if redrives >= max(0, int(max_redrives)):
                    reason = "processing_attempts_exhausted"
                    message = (
                        f"{reason}: processing lease expired after {redrives} redrives"
                    )
                    await session.execute(
                        update(ContentProcessingRun)
                        .where(*run_filter)
                        .values(
                            status="failed",
                            last_error=message,
                            lease_owner=None,
                            lease_expires_at=None,
                            updated_at=func.now(),
                        )
                    )
                    await session.execute(
                        update(ContentTaskOutbox)
                        .where(ContentTaskOutbox.event_id == row.task_event_id)
                        .values(
                            terminal_at=func.now(),
                            terminal_reason=reason,
                            last_error=message,
                            claimed_by=None,
                            claim_expires_at=None,
                        )
                    )
                    await session.execute(
                        update(ContentJob)
                        .where(
                            ContentJob.content_id == row.content_id,
                            ContentJob.task_event_id == row.task_event_id,
                        )
                        .values(
                            status="failed",
                            error_message=message,
                            updated_at=func.now(),
                        )
                    )
                    counts["exhausted"] += 1
                    continue
                message = (
                    f"processing lease expired; redrive {redrives + 1}/"
                    f"{int(max_redrives)}"
                )
                await session.execute(
                    update(ContentProcessingRun)
                    .where(*run_filter)
                    .values(
                        redrive_count=redrives + 1,
                        last_error=message,
                        updated_at=func.now(),
                    )
                )
                await session.execute(
                    update(ContentTaskOutbox)
                    .where(ContentTaskOutbox.event_id == row.task_event_id)
                    .values(
                        published_at=None,
                        next_attempt_at=func.now(),
                        claimed_by=None,
                        claim_expires_at=None,
                        last_error=message,
                    )
                )
                await session.execute(
                    update(ContentJob)
                    .where(
                        ContentJob.content_id == row.content_id,
                        ContentJob.task_event_id == row.task_event_id,
                    )
                    .values(status="pending_publish", updated_at=func.now())
                )
                counts["redriven"] += 1
        self._update_pool_metrics()
        return counts

    async def store_product_catalog_snapshot_batch(
        self,
        metadata_map: Dict[str, Dict[str, Any]],
    ) -> None:
        if not self.enabled or not metadata_map:
            return

        rows = [
            {
                "product_id": product_id,
                "snapshot": metadata,
                "updated_at": _utc_now(),
            }
            for product_id, metadata in metadata_map.items()
        ]
        stmt = pg_insert(ProductCatalogSnapshot).values(rows)
        stmt = stmt.on_conflict_do_update(
            index_elements=[ProductCatalogSnapshot.product_id],
            set_={
                "snapshot": stmt.excluded.snapshot,
                "updated_at": _utc_now(),
            },
        )
        async with self.session_factory.begin() as session:
            await session.execute(stmt)
        self._update_pool_metrics()

    async def activate_product_catalog(
        self,
        source_version: str,
        metadata_map: Mapping[str, Mapping[str, Any]],
        *,
        event_time: Optional[float] = None,
        available_at: Optional[float] = None,
        batch_size: int = 500,
    ) -> str:
        """Atomically stage each catalog batch with its durable Kafka outbox rows."""
        if not self.enabled:
            raise RuntimeError("catalog activation requires Postgres system store")
        if not metadata_map:
            raise ValueError("catalog activation requires at least one product")
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")

        activation_time = float(
            available_at if available_at is not None else time.time()
        )
        prepared = prepare_catalog_activation(
            source_version=source_version,
            metadata_map=metadata_map,
            event_time=float(event_time if event_time is not None else activation_time),
            available_at=activation_time,
        )
        activation_insert = (
            pg_insert(CatalogActivation)
            .values(
                activation_id=prepared.activation_id,
                source_version=prepared.source_version,
                expected_count=prepared.expected_count,
                manifest_hash=prepared.manifest_hash,
                actual_count=0,
                status="staging",
            )
            .on_conflict_do_nothing(index_elements=[CatalogActivation.activation_id])
        )
        async with self.session_factory.begin() as session:
            await session.execute(activation_insert)

        async with self.session_factory() as session:
            activation = await session.get(CatalogActivation, prepared.activation_id)
        if activation is None:
            raise RuntimeError("catalog activation row was not persisted")
        if (
            activation.source_version != prepared.source_version
            or activation.expected_count != prepared.expected_count
            or activation.manifest_hash != prepared.manifest_hash
        ):
            raise RuntimeError(
                "catalog activation retry does not match staged activation"
            )
        if activation.status == "complete":
            return prepared.activation_id

        for offset in range(0, prepared.expected_count, batch_size):
            snapshot_rows = [
                {
                    **row,
                    "activation_id": prepared.activation_id,
                    "source_version": prepared.source_version,
                }
                for row in prepared.snapshot_rows[offset : offset + batch_size]
            ]
            outbox_rows = prepared.outbox_rows[offset : offset + batch_size]
            snapshot_stmt = pg_insert(ProductCatalogSnapshot).values(snapshot_rows)
            snapshot_stmt = snapshot_stmt.on_conflict_do_update(
                index_elements=[ProductCatalogSnapshot.product_id],
                set_={
                    "snapshot": snapshot_stmt.excluded.snapshot,
                    "activation_id": snapshot_stmt.excluded.activation_id,
                    "source_version": snapshot_stmt.excluded.source_version,
                    "updated_at": snapshot_stmt.excluded.updated_at,
                },
            )
            outbox_stmt = (
                pg_insert(CatalogFeatureOutbox)
                .values(outbox_rows)
                .on_conflict_do_nothing(index_elements=[CatalogFeatureOutbox.event_id])
            )
            async with self.session_factory.begin() as session:
                await session.execute(snapshot_stmt)
                await session.execute(outbox_stmt)

        async with self.session_factory.begin() as session:
            result = await session.execute(
                select(
                    CatalogFeatureOutbox.event_id, CatalogFeatureOutbox.payload_hash
                ).where(CatalogFeatureOutbox.activation_id == prepared.activation_id)
            )
            actual_hashes = {
                event_id: payload_hash for event_id, payload_hash in result.all()
            }
            expected_hashes = {
                row["event_id"]: row["payload_hash"] for row in prepared.outbox_rows
            }
            if actual_hashes != expected_hashes:
                await session.execute(
                    update(CatalogActivation)
                    .where(CatalogActivation.activation_id == prepared.activation_id)
                    .values(actual_count=len(actual_hashes), updated_at=_utc_now())
                )
                raise RuntimeError("catalog activation outbox reconciliation failed")
            completed_at = _utc_now()
            await session.execute(
                update(CatalogActivation)
                .where(
                    CatalogActivation.activation_id == prepared.activation_id,
                    CatalogActivation.status == "staging",
                )
                .values(
                    actual_count=len(actual_hashes),
                    status="complete",
                    completed_at=completed_at,
                    updated_at=completed_at,
                )
            )
        self._update_pool_metrics()
        return prepared.activation_id

    async def claim_catalog_outbox(
        self,
        *,
        worker_id: str,
        batch_size: int,
        lease_seconds: int,
    ) -> List[Dict[str, Any]]:
        """Lease unpublished rows from completed activations without worker contention."""
        if not self.enabled:
            return []
        now = _utc_now()
        lease_until = now + timedelta(seconds=max(1, int(lease_seconds)))
        statement = (
            select(CatalogFeatureOutbox)
            .join(
                CatalogActivation,
                CatalogActivation.activation_id == CatalogFeatureOutbox.activation_id,
            )
            .where(
                CatalogActivation.status == "complete",
                CatalogFeatureOutbox.published_at.is_(None),
                CatalogFeatureOutbox.terminal_at.is_(None),
                CatalogFeatureOutbox.next_attempt_at <= now,
                or_(
                    CatalogFeatureOutbox.claim_expires_at.is_(None),
                    CatalogFeatureOutbox.claim_expires_at < now,
                ),
            )
            .order_by(CatalogFeatureOutbox.created_at, CatalogFeatureOutbox.event_id)
            .limit(max(1, int(batch_size)))
            .with_for_update(skip_locked=True, of=CatalogFeatureOutbox)
        )
        async with self.session_factory.begin() as session:
            result = await session.execute(statement)
            rows = list(result.scalars().all())
            for row in rows:
                row.claimed_by = worker_id
                row.claim_expires_at = lease_until
            events = [dict(row.event_payload or {}) for row in rows]
        self._update_pool_metrics()
        return events

    async def mark_catalog_outbox_published(
        self,
        event_id: str,
        *,
        worker_id: str,
    ) -> None:
        if not self.enabled:
            return
        async with self.session_factory.begin() as session:
            await session.execute(
                update(CatalogFeatureOutbox)
                .where(
                    CatalogFeatureOutbox.event_id == event_id,
                    CatalogFeatureOutbox.claimed_by == worker_id,
                    CatalogFeatureOutbox.published_at.is_(None),
                )
                .values(
                    published_at=_utc_now(),
                    attempts=CatalogFeatureOutbox.attempts + 1,
                    last_error=None,
                    claimed_by=None,
                    claim_expires_at=None,
                )
            )
        self._update_pool_metrics()

    async def mark_catalog_outbox_failed(
        self,
        event_id: str,
        error: str,
        *,
        worker_id: str,
        retryable: bool = True,
        terminal_reason: Optional[str] = None,
        max_attempts: Optional[int] = None,
        counts_toward_max_attempts: bool = True,
    ) -> Optional[str]:
        """Back off a failed catalog publish, or stop it; return the terminal reason."""
        if not self.enabled:
            return None
        now = _utc_now()
        terminal: Optional[str] = None
        async with self.session_factory.begin() as session:
            row = await session.get(CatalogFeatureOutbox, event_id, with_for_update=True)
            if (
                row is None
                or row.claimed_by != worker_id
                or row.published_at is not None
                or row.terminal_at is not None
            ):
                return None
            attempts = int(row.attempts or 0) + 1
            row.attempts = attempts
            row.last_error = str(error)[:4096]
            row.claimed_by = None
            row.claim_expires_at = None
            if not retryable:
                terminal = terminal_reason or "non_retryable"
            elif (
                counts_toward_max_attempts
                and max_attempts is not None
                and attempts >= int(max_attempts)
            ):
                terminal = "max_attempts"
            if terminal is not None:
                row.terminal_at = now
                row.terminal_reason = terminal
            else:
                row.next_attempt_at = now + timedelta(
                    seconds=outbox_retry_delay_seconds(attempts)
                )
        self._update_pool_metrics()
        return terminal

    async def prune_catalog_outbox(self, *, retention_days: int = 7) -> int:
        if not self.enabled:
            return 0
        cutoff = _utc_now() - timedelta(days=max(1, int(retention_days)))
        async with self.session_factory.begin() as session:
            result = await session.execute(
                delete(CatalogFeatureOutbox).where(
                    or_(
                        and_(
                            CatalogFeatureOutbox.published_at.is_not(None),
                            CatalogFeatureOutbox.published_at < cutoff,
                        ),
                        and_(
                            CatalogFeatureOutbox.terminal_at.is_not(None),
                            CatalogFeatureOutbox.terminal_at < cutoff,
                        ),
                    )
                )
            )
        self._update_pool_metrics()
        return int(result.rowcount or 0)

    async def get_catalog_outbox_stats(self) -> Dict[str, Any]:
        if not self.enabled:
            return {"pending": 0, "oldest_age_seconds": 0.0}
        async with self.session_factory() as session:
            result = await session.execute(
                select(
                    func.count(CatalogFeatureOutbox.event_id),
                    func.min(CatalogFeatureOutbox.created_at),
                )
                .join(
                    CatalogActivation,
                    CatalogActivation.activation_id
                    == CatalogFeatureOutbox.activation_id,
                )
                .where(
                    CatalogActivation.status == "complete",
                    CatalogFeatureOutbox.published_at.is_(None),
                    CatalogFeatureOutbox.terminal_at.is_(None),
                )
            )
            pending, oldest = result.one()
        oldest_age = max(0.0, (_utc_now() - oldest).total_seconds()) if oldest else 0.0
        return {"pending": int(pending or 0), "oldest_age_seconds": oldest_age}

    @staticmethod
    def _pit_materialization_run_dict(
        row: PitMaterializationRun, *, claimed: bool
    ) -> Dict[str, Any]:
        return {
            "run_id": row.run_id,
            "cutoff_ts": row.cutoff_at.timestamp(),
            "status": row.status,
            "phase": row.phase,
            "attempts": row.attempts,
            "export_attempt": row.export_attempt,
            "flink_job_id": row.flink_job_id,
            "worker_id": row.worker_id,
            "lease_expires_at": (
                row.lease_expires_at.timestamp() if row.lease_expires_at else None
            ),
            "snapshot_id": row.snapshot_id,
            "manifest_uri": row.manifest_uri,
            "row_count": row.row_count,
            "quarantine_count": row.quarantine_count,
            "last_error": row.last_error,
            "claimed": claimed,
        }

    async def claim_pit_materialization_run(
        self,
        *,
        run_id: str,
        cutoff_ts: float,
        worker_id: str,
        lease_seconds: int,
    ) -> Dict[str, Any]:
        if not self.enabled:
            raise RuntimeError("PIT materialization orchestration requires Postgres")
        cutoff_at = _coerce_datetime(cutoff_ts)
        if cutoff_at is None:
            raise ValueError("PIT materialization cutoff must be a Unix timestamp")
        now = _utc_now()
        lease_until = now + timedelta(seconds=max(60, int(lease_seconds)))
        async with self.session_factory.begin() as session:
            await session.execute(select(func.pg_advisory_xact_lock(1_947_420_117)))
            # Resume the oldest unfinished run first: an expired lease, or a run
            # parked until the feature-history materializer passed its cutoff.
            active_result = await session.execute(
                select(PitMaterializationRun)
                .where(
                    PitMaterializationRun.run_id != run_id,
                    PitMaterializationRun.status.in_(
                        ("running", "waiting_for_materializer")
                    ),
                )
                .order_by(PitMaterializationRun.cutoff_at)
                .with_for_update()
            )
            active_rows = list(active_result.scalars().all())
            # At most one row may be running (uq_pit_single_running_materialization),
            # so a running run always wins; a parked run is only promoted when no
            # other run, including the requested one, is still marked running.
            active = next((row for row in active_rows if row.status == "running"), None)
            if active is None and active_rows:
                requested_running = await session.scalar(
                    select(func.count())
                    .select_from(PitMaterializationRun)
                    .where(
                        PitMaterializationRun.run_id == run_id,
                        PitMaterializationRun.status == "running",
                    )
                )
                if not requested_running:
                    active = active_rows[0]
            if active is not None:
                lease_valid = (
                    active.lease_expires_at is not None
                    and active.lease_expires_at >= now
                )
                if lease_valid:
                    return self._pit_materialization_run_dict(active, claimed=False)
                active.status = "running"
                active.attempts += 1
                active.worker_id = worker_id
                active.lease_expires_at = lease_until
                active.last_error = None
                active.completed_at = None
                active.updated_at = now
                await session.flush()
                return self._pit_materialization_run_dict(active, claimed=True)
            await session.execute(
                pg_insert(PitMaterializationRun)
                .values(
                    run_id=run_id,
                    cutoff_at=cutoff_at,
                    status="pending",
                    phase="export",
                    attempts=0,
                )
                .on_conflict_do_nothing(index_elements=[PitMaterializationRun.run_id])
            )
            result = await session.execute(
                select(PitMaterializationRun)
                .where(PitMaterializationRun.run_id == run_id)
                .with_for_update()
            )
            row = result.scalar_one()
            if row.cutoff_at != cutoff_at:
                raise RuntimeError(
                    "PIT materialization run_id already exists with a different cutoff"
                )
            terminal = row.status in {"completed", "waiting_for_eligible_rows"}
            lease_held = (
                row.status == "running"
                and row.lease_expires_at is not None
                and row.lease_expires_at >= now
                and row.worker_id != worker_id
            )
            if terminal or lease_held:
                return self._pit_materialization_run_dict(row, claimed=False)
            row.status = "running"
            row.attempts += 1
            row.worker_id = worker_id
            row.lease_expires_at = lease_until
            row.last_error = None
            row.completed_at = None
            row.updated_at = now
            await session.flush()
            return self._pit_materialization_run_dict(row, claimed=True)

    async def mark_pit_materialization_phase(
        self,
        run_id: str,
        *,
        phase: str,
        worker_id: str,
        export_attempt: Optional[int] = None,
        flink_job_id: Optional[str] = None,
        lease_seconds: Optional[int] = None,
    ) -> None:
        if phase not in {"export", "flink", "manifest"}:
            raise ValueError(
                "PIT materialization phase must be export, flink, or manifest"
            )
        now = _utc_now()
        updates: Dict[str, Any] = {"phase": phase, "updated_at": now}
        if export_attempt is not None:
            updates["export_attempt"] = max(1, int(export_attempt))
        if flink_job_id is not None:
            normalized_job_id = str(flink_job_id).strip().lower()
            if len(normalized_job_id) != 32:
                raise ValueError("Flink job ID must be 32 hexadecimal characters")
            int(normalized_job_id, 16)
            updates["flink_job_id"] = normalized_job_id
        if lease_seconds is not None:
            updates["lease_expires_at"] = now + timedelta(
                seconds=max(60, int(lease_seconds))
            )
        async with self.session_factory.begin() as session:
            result = await session.execute(
                update(PitMaterializationRun)
                .where(
                    PitMaterializationRun.run_id == run_id,
                    PitMaterializationRun.status == "running",
                    PitMaterializationRun.worker_id == worker_id,
                    PitMaterializationRun.lease_expires_at >= now,
                )
                .values(**updates)
            )
            if int(result.rowcount or 0) != 1:
                raise RuntimeError("PIT materialization phase update lost its lease")

    async def renew_pit_materialization_lease(
        self, run_id: str, *, worker_id: str, lease_seconds: int
    ) -> None:
        now = _utc_now()
        async with self.session_factory.begin() as session:
            result = await session.execute(
                update(PitMaterializationRun)
                .where(
                    PitMaterializationRun.run_id == run_id,
                    PitMaterializationRun.status == "running",
                    PitMaterializationRun.worker_id == worker_id,
                    PitMaterializationRun.lease_expires_at >= now,
                )
                .values(
                    lease_expires_at=now
                    + timedelta(seconds=max(60, int(lease_seconds))),
                    updated_at=now,
                )
            )
            if int(result.rowcount or 0) != 1:
                raise RuntimeError("PIT materialization lease renewal lost ownership")

    async def complete_pit_materialization_run(
        self,
        run_id: str,
        *,
        worker_id: str,
        snapshot_id: str,
        manifest_uri: str,
        row_count: int,
        quarantine_count: int,
    ) -> None:
        now = _utc_now()
        async with self.session_factory.begin() as session:
            result = await session.execute(
                update(PitMaterializationRun)
                .where(
                    PitMaterializationRun.run_id == run_id,
                    PitMaterializationRun.status == "running",
                    PitMaterializationRun.worker_id == worker_id,
                    PitMaterializationRun.lease_expires_at >= now,
                )
                .values(
                    status="completed",
                    phase="manifest",
                    snapshot_id=str(snapshot_id),
                    manifest_uri=str(manifest_uri),
                    row_count=max(0, int(row_count)),
                    quarantine_count=max(0, int(quarantine_count)),
                    worker_id=None,
                    lease_expires_at=None,
                    last_error=None,
                    completed_at=now,
                    updated_at=now,
                )
            )
            if int(result.rowcount or 0) != 1:
                raise RuntimeError("PIT materialization completion lost its lease")

    async def mark_pit_materialization_waiting(
        self, run_id: str, *, worker_id: str
    ) -> None:
        now = _utc_now()
        async with self.session_factory.begin() as session:
            result = await session.execute(
                update(PitMaterializationRun)
                .where(
                    PitMaterializationRun.run_id == run_id,
                    PitMaterializationRun.status == "running",
                    PitMaterializationRun.worker_id == worker_id,
                    PitMaterializationRun.lease_expires_at >= now,
                )
                .values(
                    status="waiting_for_eligible_rows",
                    phase="export",
                    export_attempt=None,
                    flink_job_id=None,
                    worker_id=None,
                    lease_expires_at=None,
                    completed_at=now,
                    updated_at=now,
                )
            )
            if int(result.rowcount or 0) != 1:
                raise RuntimeError("PIT materialization waiting update lost its lease")

    async def mark_pit_materialization_waiting_for_materializer(
        self, run_id: str, *, worker_id: str, reason: str
    ) -> None:
        """Release a run whose cutoff the history materializer has not yet passed.

        Unlike ``waiting_for_eligible_rows`` this is not terminal: the next claim
        (same day or a later daily run) resumes it before starting a newer cutoff.
        """
        now = _utc_now()
        async with self.session_factory.begin() as session:
            result = await session.execute(
                update(PitMaterializationRun)
                .where(
                    PitMaterializationRun.run_id == run_id,
                    PitMaterializationRun.status == "running",
                    PitMaterializationRun.worker_id == worker_id,
                    PitMaterializationRun.lease_expires_at >= now,
                )
                .values(
                    status="waiting_for_materializer",
                    phase="export",
                    export_attempt=None,
                    flink_job_id=None,
                    worker_id=None,
                    lease_expires_at=None,
                    last_error=str(reason)[:4096],
                    updated_at=now,
                )
            )
            if int(result.rowcount or 0) != 1:
                raise RuntimeError(
                    "PIT materialization materializer-wait update lost its lease"
                )

    async def fail_pit_materialization_run(
        self, run_id: str, *, worker_id: str, error: str
    ) -> None:
        now = _utc_now()
        async with self.session_factory.begin() as session:
            await session.execute(
                update(PitMaterializationRun)
                .where(
                    PitMaterializationRun.run_id == run_id,
                    PitMaterializationRun.status == "running",
                    PitMaterializationRun.worker_id == worker_id,
                )
                .values(
                    status="failed",
                    worker_id=None,
                    lease_expires_at=None,
                    last_error=str(error)[:4096],
                    updated_at=now,
                )
            )

    async def claim_pit_training_run(
        self, *, run_id: str, worker_id: str, lease_seconds: int
    ) -> Dict[str, Any]:
        now = _utc_now()
        lease_until = now + timedelta(seconds=max(300, int(lease_seconds)))
        async with self.session_factory.begin() as session:
            result = await session.execute(
                select(PitMaterializationRun)
                .where(PitMaterializationRun.run_id == run_id)
                .with_for_update()
            )
            row = result.scalar_one_or_none()
            if row is None or row.status != "completed":
                raise RuntimeError(
                    "PIT training requires a completed materialization run"
                )
            completed = row.training_status == "completed"
            held = (
                row.training_status == "running"
                and row.training_lease_expires_at is not None
                and row.training_lease_expires_at >= now
                and row.training_worker_id != worker_id
            )
            if completed or held:
                return {
                    "claimed": False,
                    "status": row.training_status,
                    "model_version": row.trained_model_version,
                }
            row.training_status = "running"
            row.training_worker_id = worker_id
            row.training_lease_expires_at = lease_until
            row.updated_at = now
            return {"claimed": True, "status": "running"}

    async def get_pit_operational_metrics(self) -> Dict[str, Any]:
        now = _utc_now()
        async with self.session_factory() as session:
            latest_result = await session.execute(
                select(PitMaterializationRun)
                .order_by(desc(PitMaterializationRun.cutoff_at))
                .limit(1)
            )
            latest = latest_result.scalar_one_or_none()
            running_result = await session.execute(
                select(PitMaterializationRun)
                .where(PitMaterializationRun.status == "running")
                .limit(1)
            )
            running = running_result.scalar_one_or_none()
            success_result = await session.execute(
                select(func.max(PitMaterializationRun.completed_at)).where(
                    PitMaterializationRun.status == "completed"
                )
            )
            last_success = success_result.scalar_one_or_none()
            waiting_cutoff = await session.scalar(
                select(func.min(PitMaterializationRun.cutoff_at)).where(
                    PitMaterializationRun.status == "waiting_for_materializer"
                )
            )
        waiting_cutoff = _coerce_datetime(waiting_cutoff)
        return {
            "last_success_timestamp": (
                last_success.timestamp() if last_success is not None else 0.0
            ),
            "waiting_for_materializer_age_seconds": (
                max(0.0, (now - waiting_cutoff).total_seconds())
                if waiting_cutoff is not None
                else 0.0
            ),
            "waiting_for_rows": bool(
                latest is not None and latest.status == "waiting_for_eligible_rows"
            ),
            "run_in_progress": running is not None,
            "lease_expired": bool(
                running is not None
                and running.lease_expires_at is not None
                and running.lease_expires_at < now
            ),
        }

    async def get_model_release_operational_metrics(
        self, *, model_name: str, environment: str
    ) -> Dict[str, Any]:
        now = _utc_now()
        async with self.session_factory() as session:
            registered_result = await session.execute(
                select(func.count(ModelRelease.release_id)).where(
                    ModelRelease.model_name == str(model_name),
                    ModelRelease.lifecycle_state == "registered",
                )
            )
            staging_result = await session.execute(
                select(func.min(ModelRelease.updated_at)).where(
                    ModelRelease.model_name == str(model_name),
                    ModelRelease.lifecycle_state == "staging",
                )
            )
            pointer_result = await session.execute(
                select(ModelReleasePointer.generation).where(
                    ModelReleasePointer.model_name == str(model_name),
                    ModelReleasePointer.environment == str(environment),
                    ModelReleasePointer.slot == "active",
                )
            )
            registered = int(registered_result.scalar_one() or 0)
            staging_since = staging_result.scalar_one_or_none()
            generation = pointer_result.scalar_one_or_none()
        return {
            "registered_backlog": registered,
            "staging_age_seconds": (
                max(0.0, (now - staging_since).total_seconds())
                if staging_since is not None
                else 0.0
            ),
            "active_generation": int(generation or 0),
        }

    async def record_model_release_instance_observation(
        self,
        *,
        model_name: str,
        environment: str,
        service_name: str,
        instance_id: str,
        desired_release_id: Optional[str],
        desired_generation: int,
        desired_bundle_digest: Optional[str],
        observed_release_id: Optional[str],
        observed_generation: Optional[int],
        observed_model_version: Optional[str],
        bundle_digest: Optional[str],
        state: str,
        last_error: Optional[str] = None,
    ) -> None:
        if not self.enabled:
            return
        normalized_state = str(state or "").strip().lower()
        if normalized_state not in {"loading", "ready", "failed", "draining"}:
            raise ValueError("model release observation state is invalid")
        now = _utc_now()
        identity = (
            str(model_name),
            str(environment),
            str(service_name),
            str(instance_id),
        )
        async with self.session_factory.begin() as session:
            result = await session.execute(
                select(ModelReleaseInstanceObservation)
                .where(
                    ModelReleaseInstanceObservation.model_name == identity[0],
                    ModelReleaseInstanceObservation.environment == identity[1],
                    ModelReleaseInstanceObservation.service_name == identity[2],
                    ModelReleaseInstanceObservation.instance_id == identity[3],
                )
                .with_for_update()
            )
            observation = result.scalar_one_or_none()
            values = {
                "desired_release_id": desired_release_id,
                "desired_generation": int(desired_generation),
                "desired_bundle_digest": desired_bundle_digest,
                "observed_release_id": observed_release_id,
                "observed_generation": observed_generation,
                "observed_model_version": observed_model_version,
                "bundle_digest": bundle_digest,
                "state": normalized_state,
                "last_error": last_error,
                "heartbeat_at": now,
                "updated_at": now,
            }
            if normalized_state == "ready":
                values["activated_at"] = now
            if observation is None:
                observation = ModelReleaseInstanceObservation(
                    model_name=identity[0],
                    environment=identity[1],
                    service_name=identity[2],
                    instance_id=identity[3],
                    **values,
                )
                session.add(observation)
            else:
                for key, value in values.items():
                    setattr(observation, key, value)

    async def list_model_release_instance_observations(
        self, *, model_name: str, environment: str
    ) -> List[Dict[str, Any]]:
        if not self.enabled:
            return []
        async with self.session_factory() as session:
            result = await session.execute(
                select(ModelReleaseInstanceObservation)
                .where(
                    ModelReleaseInstanceObservation.model_name == str(model_name),
                    ModelReleaseInstanceObservation.environment == str(environment),
                )
                .order_by(
                    ModelReleaseInstanceObservation.service_name,
                    ModelReleaseInstanceObservation.instance_id,
                )
            )
            rows = result.scalars().all()
        return [
            {
                "model_name": row.model_name,
                "environment": row.environment,
                "service_name": row.service_name,
                "instance_id": row.instance_id,
                "desired_release_id": row.desired_release_id,
                "desired_generation": int(row.desired_generation),
                "desired_bundle_digest": row.desired_bundle_digest,
                "observed_release_id": row.observed_release_id,
                "observed_generation": (
                    int(row.observed_generation)
                    if row.observed_generation is not None
                    else None
                ),
                "observed_model_version": row.observed_model_version,
                "bundle_digest": row.bundle_digest,
                "state": row.state,
                "last_error": row.last_error,
                "activated_at": (
                    row.activated_at.timestamp() if row.activated_at else None
                ),
                "heartbeat_at": row.heartbeat_at.timestamp(),
            }
            for row in rows
        ]

    async def list_model_release_pointer_identities(
        self, *, model_name: str, environment: str
    ) -> Set[tuple[str, int]]:
        if not self.enabled:
            return set()
        async with self.session_factory() as session:
            result = await session.execute(
                select(
                    ModelReleasePointer.release_id, ModelReleasePointer.generation
                ).where(
                    ModelReleasePointer.model_name == str(model_name),
                    ModelReleasePointer.environment == str(environment),
                )
            )
            return {
                (str(release_id), int(generation))
                for release_id, generation in result.all()
            }

    async def save_iceberg_maintenance_plan(
        self,
        *,
        run_id: str,
        table_name: str,
        mode: str,
        plan_sha256: str,
        head_snapshot_id: str,
        plan: Dict[str, Any],
        before_counts: Dict[str, Any],
    ) -> None:
        if not self.enabled:
            return
        now = _utc_now()
        async with self.session_factory.begin() as session:
            session.add(
                IcebergMaintenanceRun(
                    run_id=str(run_id),
                    table_name=str(table_name),
                    mode=str(mode),
                    status="planned",
                    plan_sha256=str(plan_sha256),
                    head_snapshot_id=str(head_snapshot_id),
                    plan=dict(plan),
                    before_counts=dict(before_counts),
                    after_counts={},
                    deleted_counts={},
                    created_at=now,
                    updated_at=now,
                )
            )

    async def get_iceberg_maintenance_run(
        self, run_id: str
    ) -> Optional[Dict[str, Any]]:
        if not self.enabled:
            return None
        async with self.session_factory() as session:
            row = await session.get(IcebergMaintenanceRun, str(run_id))
        if row is None:
            return None
        return {
            "run_id": row.run_id,
            "table_name": row.table_name,
            "mode": row.mode,
            "status": row.status,
            "plan_sha256": row.plan_sha256,
            "head_snapshot_id": row.head_snapshot_id,
            "plan": dict(row.plan or {}),
            "before_counts": dict(row.before_counts or {}),
            "after_counts": dict(row.after_counts or {}),
            "deleted_counts": dict(row.deleted_counts or {}),
            "last_error": row.last_error,
        }

    async def get_iceberg_maintenance_metrics(
        self, *, lookback_days: int = 7
    ) -> Dict[str, Dict[str, int]]:
        if not self.enabled:
            return {}
        cutoff = _utc_now() - timedelta(days=max(1, int(lookback_days)))
        async with self.session_factory() as session:
            result = await session.execute(
                select(IcebergMaintenanceRun)
                .where(IcebergMaintenanceRun.created_at >= cutoff)
                .order_by(
                    IcebergMaintenanceRun.table_name,
                    desc(IcebergMaintenanceRun.created_at),
                )
            )
            rows = result.scalars().all()
        metrics: Dict[str, Dict[str, int]] = {}
        latest_seen: Set[str] = set()
        for row in rows:
            table = str(row.table_name)
            values = metrics.setdefault(
                table,
                {
                    "failed_runs": 0,
                    "snapshot_candidates": 0,
                    "orphan_candidates": 0,
                },
            )
            if row.status == "failed":
                values["failed_runs"] += 1
            if table not in latest_seen:
                plan = dict(row.plan or {})
                values["snapshot_candidates"] = len(
                    plan.get("expire_snapshot_ids") or []
                )
                values["orphan_candidates"] = len(plan.get("delete_orphan_files") or [])
                latest_seen.add(table)
        return metrics

    async def update_iceberg_maintenance_run(
        self,
        *,
        run_id: str,
        status: str,
        after_counts: Optional[Dict[str, Any]] = None,
        deleted_counts: Optional[Dict[str, Any]] = None,
        last_error: Optional[str] = None,
    ) -> None:
        if not self.enabled:
            return
        normalized = str(status).strip().lower()
        if normalized not in {"planned", "running", "completed", "failed", "rejected"}:
            raise ValueError("Iceberg maintenance run status is invalid")
        values: Dict[str, Any] = {
            "status": normalized,
            "last_error": last_error,
            "updated_at": _utc_now(),
        }
        if after_counts is not None:
            values["after_counts"] = dict(after_counts)
        if deleted_counts is not None:
            values["deleted_counts"] = dict(deleted_counts)
        if normalized in {"completed", "failed", "rejected"}:
            values["completed_at"] = _utc_now()
            values["owner_token"] = None
            values["lease_expires_at"] = None
        async with self.session_factory.begin() as session:
            result = await session.execute(
                update(IcebergMaintenanceRun)
                .where(IcebergMaintenanceRun.run_id == str(run_id))
                .values(**values)
            )
            if int(result.rowcount or 0) != 1:
                raise RuntimeError("Iceberg maintenance run does not exist")

    async def claim_iceberg_maintenance_run(
        self, *, run_id: str, owner_token: str, lease_seconds: int
    ) -> bool:
        if not self.enabled:
            return False
        now = _utc_now()
        async with self.session_factory.begin() as session:
            result = await session.execute(
                update(IcebergMaintenanceRun)
                .where(
                    IcebergMaintenanceRun.run_id == str(run_id),
                    or_(
                        IcebergMaintenanceRun.status == "planned",
                        (
                            (IcebergMaintenanceRun.status == "running")
                            & (IcebergMaintenanceRun.lease_expires_at < now)
                        ),
                    ),
                )
                .values(
                    status="running",
                    owner_token=str(owner_token),
                    lease_expires_at=now
                    + timedelta(seconds=max(60, int(lease_seconds))),
                    updated_at=now,
                )
            )
            return int(result.rowcount or 0) == 1

    async def list_protected_iceberg_snapshots(
        self, *, rollback_horizon_days: int = 30
    ) -> Dict[str, Set[int]]:
        """Return snapshots referenced by live or rollback-eligible lineage."""
        from video_commerce.ml.iceberg_maintenance import collect_snapshot_references

        if not self.enabled:
            return {}
        cutoff = _utc_now() - timedelta(days=max(1, int(rollback_horizon_days)))
        payloads: List[Dict[str, Any]] = []
        async with self.session_factory() as session:
            releases = await session.execute(
                select(ModelRelease.bundle_manifest).where(
                    or_(
                        ModelRelease.lifecycle_state.in_(("active", "staging")),
                        (ModelRelease.lifecycle_state == "retired")
                        & (ModelRelease.updated_at >= cutoff),
                    )
                )
            )
            payloads.extend(dict(value or {}) for value in releases.scalars().all())
            runs = await session.execute(
                select(PitMaterializationRun).where(
                    or_(
                        PitMaterializationRun.status.in_(
                            (
                                "pending",
                                "running",
                                "waiting_for_eligible_rows",
                                "waiting_for_materializer",
                            )
                        ),
                        PitMaterializationRun.completed_at >= cutoff,
                    )
                )
            )
            for run in runs.scalars().all():
                if run.snapshot_id:
                    payloads.append(
                        {
                            "iceberg_table_id": "ranking_training_pit",
                            "iceberg_snapshot_id": run.snapshot_id,
                        }
                    )
        protected: Dict[str, Set[int]] = {}
        for payload in payloads:
            for table, snapshot_ids in collect_snapshot_references(payload).items():
                protected.setdefault(table, set()).update(snapshot_ids)
        return protected

    async def renew_pit_training_lease(
        self, *, run_id: str, worker_id: str, lease_seconds: int
    ) -> None:
        now = _utc_now()
        async with self.session_factory.begin() as session:
            result = await session.execute(
                update(PitMaterializationRun)
                .where(
                    PitMaterializationRun.run_id == run_id,
                    PitMaterializationRun.training_status == "running",
                    PitMaterializationRun.training_worker_id == worker_id,
                    PitMaterializationRun.training_lease_expires_at >= now,
                )
                .values(
                    training_lease_expires_at=now
                    + timedelta(seconds=max(300, int(lease_seconds))),
                    updated_at=now,
                )
            )
            if int(result.rowcount or 0) != 1:
                raise RuntimeError("PIT training lease renewal lost ownership")

    async def complete_pit_training_run(
        self, *, run_id: str, worker_id: str, model_version: str
    ) -> None:
        now = _utc_now()
        async with self.session_factory.begin() as session:
            result = await session.execute(
                update(PitMaterializationRun)
                .where(
                    PitMaterializationRun.run_id == run_id,
                    PitMaterializationRun.training_status == "running",
                    PitMaterializationRun.training_worker_id == worker_id,
                    PitMaterializationRun.training_lease_expires_at >= now,
                )
                .values(
                    training_status="completed",
                    training_worker_id=None,
                    training_lease_expires_at=None,
                    trained_model_version=str(model_version),
                    updated_at=now,
                )
            )
            if int(result.rowcount or 0) != 1:
                raise RuntimeError("PIT training completion lost its lease")

    async def fail_pit_training_run(self, *, run_id: str, worker_id: str) -> None:
        async with self.session_factory.begin() as session:
            await session.execute(
                update(PitMaterializationRun)
                .where(
                    PitMaterializationRun.run_id == run_id,
                    PitMaterializationRun.training_status == "running",
                    PitMaterializationRun.training_worker_id == worker_id,
                )
                .values(
                    training_status="failed",
                    training_worker_id=None,
                    training_lease_expires_at=None,
                    updated_at=_utc_now(),
                )
            )

    async def start_feature_history_backfill(
        self,
        *,
        run_id: str,
        range_start: float,
        range_end: float,
    ) -> Dict[str, Any]:
        if not self.enabled:
            raise RuntimeError("feature history backfill requires Postgres")
        start_at = _coerce_datetime(range_start)
        end_at = _coerce_datetime(range_end)
        if start_at is None or end_at is None or start_at >= end_at:
            raise ValueError("backfill range must have range_start < range_end")
        stmt = (
            pg_insert(FeatureHistoryBackfillRun)
            .values(
                run_id=run_id,
                range_start=start_at,
                range_end=end_at,
                status="active",
                phase="catalog",
                counts={},
                reconciliation={},
            )
            .on_conflict_do_nothing()
        )
        async with self.session_factory.begin() as session:
            await session.execute(stmt)
        run = await self.get_feature_history_backfill_run(run_id)
        if run is None:
            raise RuntimeError("another active backfill already owns this range")
        if (
            run["range_start"] != start_at.timestamp()
            or run["range_end"] != end_at.timestamp()
        ):
            raise RuntimeError("backfill run_id already exists with a different range")
        return run

    async def get_feature_history_backfill_run(
        self, run_id: str
    ) -> Optional[Dict[str, Any]]:
        if not self.enabled:
            return None
        async with self.session_factory() as session:
            row = await session.get(FeatureHistoryBackfillRun, run_id)
        if row is None:
            return None
        return {
            "run_id": row.run_id,
            "range_start": row.range_start.timestamp(),
            "range_end": row.range_end.timestamp(),
            "status": row.status,
            "phase": row.phase,
            "cursor_time": row.cursor_time.timestamp() if row.cursor_time else None,
            "cursor_id": row.cursor_id,
            "counts": dict(row.counts or {}),
            "reconciliation": dict(row.reconciliation or {}),
            "last_error": row.last_error,
        }

    async def checkpoint_feature_history_backfill(
        self,
        run_id: str,
        *,
        phase: Optional[str] = None,
        cursor_time: Optional[float] = None,
        cursor_id: Optional[str] = None,
        counts: Optional[Mapping[str, Any]] = None,
        status: Optional[str] = None,
        reconciliation: Optional[Mapping[str, Any]] = None,
        last_error: Optional[str] = None,
    ) -> None:
        values: Dict[str, Any] = {"updated_at": _utc_now(), "last_error": last_error}
        if phase is not None:
            values["phase"] = phase
        if cursor_time is not None:
            values["cursor_time"] = _coerce_datetime(cursor_time)
        elif phase is not None:
            values["cursor_time"] = None
        if cursor_id is not None:
            values["cursor_id"] = cursor_id
        elif phase is not None:
            values["cursor_id"] = None
        if counts is not None:
            values["counts"] = dict(counts)
        if reconciliation is not None:
            values["reconciliation"] = dict(reconciliation)
        if status is not None:
            values["status"] = status
            if status == "complete":
                values["completed_at"] = _utc_now()
        async with self.session_factory.begin() as session:
            result = await session.execute(
                update(FeatureHistoryBackfillRun)
                .where(FeatureHistoryBackfillRun.run_id == run_id)
                .values(**values)
            )
        if not result.rowcount:
            raise RuntimeError(f"unknown feature history backfill run {run_id}")
        self._update_pool_metrics()

    async def get_backfill_interactions_page(
        self,
        *,
        range_start: Optional[float] = None,
        range_end: float,
        cursor_time: Optional[float],
        cursor_id: Optional[str],
        limit: int,
    ) -> List[Dict[str, Any]]:
        start_at = _coerce_datetime(range_start) if range_start is not None else None
        end_at = _coerce_datetime(range_end)
        statement = select(InteractionEvent).where(
            InteractionEvent.occurred_at < end_at
        )
        if start_at is not None:
            statement = statement.where(InteractionEvent.occurred_at >= start_at)
        cursor_at = _coerce_datetime(cursor_time)
        if cursor_at is not None:
            statement = statement.where(
                or_(
                    InteractionEvent.occurred_at > cursor_at,
                    (
                        (InteractionEvent.occurred_at == cursor_at)
                        & (InteractionEvent.event_id > str(cursor_id or ""))
                    ),
                )
            )
        statement = statement.order_by(
            InteractionEvent.occurred_at, InteractionEvent.event_id
        ).limit(max(1, int(limit)))
        async with self.session_factory() as session:
            result = await session.execute(statement)
            rows = result.scalars().all()
        return [
            {
                "event_id": row.event_id,
                "request_id": row.request_id,
                "user_id": row.user_id,
                "product_id": row.product_id,
                "action": row.action,
                "context": dict(row.context or {}),
                "occurred_at": row.occurred_at,
                "created_at": row.created_at,
            }
            for row in rows
        ]

    async def get_backfill_catalog_snapshot(self) -> List[Dict[str, Any]]:
        async with self.session_factory() as session:
            latest_activation = (
                select(CatalogActivation.activation_id)
                .where(CatalogActivation.status == "complete")
                .order_by(CatalogActivation.completed_at.desc())
                .limit(1)
                .scalar_subquery()
            )
            result = await session.execute(
                select(ProductCatalogSnapshot)
                .where(ProductCatalogSnapshot.activation_id == latest_activation)
                .order_by(ProductCatalogSnapshot.product_id)
            )
            rows = result.scalars().all()
        return [
            {
                "product_id": row.product_id,
                "snapshot": dict(row.snapshot or {}),
                "source_version": row.source_version,
                "updated_at": row.updated_at,
            }
            for row in rows
        ]

    async def get_backfill_impressions_page(
        self,
        *,
        range_start: Optional[float] = None,
        range_end: float,
        cursor_time: Optional[float],
        cursor_id: Optional[str],
        limit: int,
    ) -> List[Dict[str, Any]]:
        start_at = _coerce_datetime(range_start) if range_start is not None else None
        end_at = _coerce_datetime(range_end)
        statement = select(RecommendationImpression).where(
            RecommendationImpression.created_at < end_at
        )
        if start_at is not None:
            statement = statement.where(RecommendationImpression.created_at >= start_at)
        cursor_at = _coerce_datetime(cursor_time)
        if cursor_at is not None:
            statement = statement.where(
                or_(
                    RecommendationImpression.created_at > cursor_at,
                    (
                        (RecommendationImpression.created_at == cursor_at)
                        & (
                            RecommendationImpression.impression_id
                            > str(cursor_id or "")
                        )
                    ),
                )
            )
        statement = statement.order_by(
            RecommendationImpression.created_at,
            RecommendationImpression.impression_id,
        ).limit(max(1, int(limit)))
        async with self.session_factory() as session:
            impression_result = await session.execute(statement)
            impressions = list(impression_result.scalars().all())
            impression_ids = [row.impression_id for row in impressions]
            items_by_impression: Dict[str, List[Dict[str, Any]]] = {
                impression_id: [] for impression_id in impression_ids
            }
            if impression_ids:
                item_result = await session.execute(
                    select(RecommendationImpressionItem)
                    .where(
                        RecommendationImpressionItem.impression_id.in_(impression_ids)
                    )
                    .order_by(
                        RecommendationImpressionItem.impression_id,
                        RecommendationImpressionItem.position,
                        RecommendationImpressionItem.id,
                    )
                )
                for item in item_result.scalars().all():
                    items_by_impression[item.impression_id].append(
                        {
                            "product_id": item.product_id,
                            "position": item.position,
                            "source": item.source,
                            "feature_snapshot": dict(item.feature_snapshot or {}),
                            "scores": dict(item.scores or {}),
                        }
                    )
        return [
            {
                "impression_id": row.impression_id,
                "request_id": row.request_id,
                "user_id": row.user_id,
                "session_id": row.session_id,
                "content_id": row.content_id,
                "model_version": row.model_version,
                "ranking_model_version": row.ranking_model_version,
                "context": dict(row.context or {}),
                "created_at": row.created_at,
                "displayed_items": items_by_impression.get(row.impression_id, []),
            }
            for row in impressions
        ]

    async def record_model_checkpoint(
        self,
        model_name: str,
        model_version: str,
        checkpoint_path: str,
        payload: Optional[Dict[str, Any]] = None,
    ) -> bool:
        if not self.enabled:
            return False

        record_payload = payload or {}
        materialization_run_id = (
            str(record_payload.get("feature_lake_materialization_run_id") or "").strip()
            or None
        )
        async with self.session_factory.begin() as session:
            result = await session.execute(
                pg_insert(ModelCheckpoint)
                .values(
                    model_name=model_name,
                    model_version=model_version,
                    checkpoint_path=checkpoint_path,
                    materialization_run_id=materialization_run_id,
                    payload=record_payload,
                )
                .on_conflict_do_nothing(
                    index_elements=[
                        ModelCheckpoint.model_name,
                        ModelCheckpoint.materialization_run_id,
                    ],
                    index_where=ModelCheckpoint.materialization_run_id.is_not(None),
                )
            )
        self._update_pool_metrics()
        return int(result.rowcount or 0) == 1

    async def register_model_release(
        self,
        *,
        model_name: str,
        model_version: str,
        bundle_manifest: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Idempotently register an immutable checkpoint without activating it."""
        if not self.enabled:
            raise RuntimeError("model release registry requires Postgres")
        async with self.session_factory.begin() as session:
            checkpoint_result = await session.execute(
                select(ModelCheckpoint)
                .where(
                    ModelCheckpoint.model_name == str(model_name),
                    ModelCheckpoint.model_version == str(model_version),
                )
                .order_by(desc(ModelCheckpoint.created_at), desc(ModelCheckpoint.id))
                .limit(1)
            )
            checkpoint = checkpoint_result.scalar_one_or_none()
            if checkpoint is None:
                raise ValueError(
                    "model checkpoint must exist before release registration"
                )
            release_id = str(uuid.uuid4())
            release_manifest = {
                **dict(bundle_manifest),
                "release_id": release_id,
            }
            inserted = await session.execute(
                pg_insert(ModelRelease)
                .values(
                    release_id=release_id,
                    checkpoint_id=checkpoint.id,
                    model_name=str(model_name),
                    model_version=str(model_version),
                    lifecycle_state="registered",
                    validation_status="pending",
                    bundle_manifest=release_manifest,
                    bootstrap_uncompared=False,
                )
                .on_conflict_do_nothing(
                    index_elements=[ModelRelease.model_name, ModelRelease.model_version]
                )
            )
            result = await session.execute(
                select(ModelRelease).where(
                    ModelRelease.model_name == str(model_name),
                    ModelRelease.model_version == str(model_version),
                )
            )
            release = result.scalar_one()
            if int(inserted.rowcount or 0) == 1:
                session.add(
                    ModelReleaseTransition(
                        release_id=release.release_id,
                        from_state=None,
                        to_state="registered",
                        actor="model-trainer",
                        reason="artifact persisted",
                    )
                )
        self._update_pool_metrics()
        return self._model_release_dict(release)

    async def get_model_release(
        self, model_name: str, model_version: str
    ) -> Optional[Dict[str, Any]]:
        if not self.enabled:
            return None
        async with self.session_factory() as session:
            result = await session.execute(
                select(ModelRelease).where(
                    ModelRelease.model_name == str(model_name),
                    ModelRelease.model_version == str(model_version),
                )
            )
            release = result.scalar_one_or_none()
        self._update_pool_metrics()
        return self._model_release_dict(release) if release else None

    async def record_model_release_evaluation(
        self,
        *,
        release_id: str,
        champion_release_id: Optional[str],
        dataset_manifest_uri: str,
        dataset_manifest_sha256: str,
        holdout_start: float,
        holdout_end: float,
        policy_version: str,
        decision: str,
        metrics: Dict[str, Any],
        slice_metrics: Dict[str, Any],
        bootstrap: Dict[str, Any],
        gate_config: Dict[str, Any],
    ) -> Dict[str, Any]:
        normalized_decision = str(decision)
        if normalized_decision not in {"passed", "failed", "insufficient_evidence"}:
            raise ValueError("unsupported model release evaluation decision")
        async with self.session_factory.begin() as session:
            result = await session.execute(
                select(ModelRelease)
                .where(ModelRelease.release_id == str(release_id))
                .with_for_update()
            )
            release = result.scalar_one_or_none()
            if release is None:
                raise ValueError("model release does not exist")
            evaluation_result = await session.execute(
                select(ModelReleaseEvaluation).where(
                    ModelReleaseEvaluation.release_id == str(release_id),
                    ModelReleaseEvaluation.champion_release_id
                    == (str(champion_release_id) if champion_release_id else None),
                    ModelReleaseEvaluation.dataset_manifest_sha256
                    == str(dataset_manifest_sha256),
                    ModelReleaseEvaluation.policy_version == str(policy_version),
                )
            )
            evaluation = evaluation_result.scalar_one_or_none()
            evaluation_was_existing = evaluation is not None
            if evaluation is None:
                evaluation = ModelReleaseEvaluation(
                    evaluation_id=str(uuid.uuid4()),
                    release_id=str(release_id),
                    champion_release_id=(
                        str(champion_release_id) if champion_release_id else None
                    ),
                    dataset_manifest_uri=str(dataset_manifest_uri),
                    dataset_manifest_sha256=str(dataset_manifest_sha256),
                    holdout_start=datetime.fromtimestamp(
                        float(holdout_start), tz=timezone.utc
                    ),
                    holdout_end=datetime.fromtimestamp(
                        float(holdout_end), tz=timezone.utc
                    ),
                    policy_version=str(policy_version),
                    decision=normalized_decision,
                    metrics=dict(metrics),
                    slice_metrics=dict(slice_metrics),
                    bootstrap=dict(bootstrap),
                    gate_config=dict(gate_config),
                )
                session.add(evaluation)
                await session.flush()
            previous_state = release.lifecycle_state
            if evaluation_was_existing:
                self._update_pool_metrics()
                return {
                    "evaluation_id": evaluation.evaluation_id,
                    "release_id": evaluation.release_id,
                    "decision": evaluation.decision,
                    "policy_version": evaluation.policy_version,
                }
            release.validation_status = normalized_decision
            if normalized_decision == "passed":
                if previous_state != "registered":
                    raise RuntimeError("only registered releases can be validated")
                release.lifecycle_state = "validated"
                session.add(
                    ModelReleaseTransition(
                        release_id=release.release_id,
                        evaluation_id=evaluation.evaluation_id,
                        from_state=previous_state,
                        to_state="validated",
                        actor="model-quality-evaluator",
                        reason="offline quality gate passed",
                    )
                )
        self._update_pool_metrics()
        return {
            "evaluation_id": evaluation.evaluation_id,
            "release_id": evaluation.release_id,
            "decision": evaluation.decision,
            "policy_version": evaluation.policy_version,
        }

    async def stage_model_release(
        self,
        *,
        release_id: str,
        actor: str,
        environment: str = "production",
    ) -> bool:
        async with self.session_factory.begin() as session:
            result = await session.execute(
                select(ModelRelease)
                .where(ModelRelease.release_id == str(release_id))
                .with_for_update()
            )
            release = result.scalar_one_or_none()
            if (
                release is None
                or release.lifecycle_state != "validated"
                or release.validation_status != "passed"
            ):
                return False
            release.lifecycle_state = "staging"
            pointer_result = await session.execute(
                select(ModelReleasePointer)
                .where(
                    ModelReleasePointer.model_name == release.model_name,
                    ModelReleasePointer.environment == str(environment),
                    ModelReleasePointer.slot == "staging",
                )
                .with_for_update()
            )
            pointer = pointer_result.scalar_one_or_none()
            generation = 1 if pointer is None else int(pointer.generation) + 1
            if pointer is None:
                session.add(
                    ModelReleasePointer(
                        model_name=release.model_name,
                        environment=str(environment),
                        slot="staging",
                        release_id=release.release_id,
                        generation=generation,
                        updated_by=str(actor),
                        reason="bundle staging verification passed",
                    )
                )
            else:
                pointer.release_id = release.release_id
                pointer.generation = generation
                pointer.updated_by = str(actor)
                pointer.reason = "bundle staging verification passed"
            session.add(
                ModelReleaseTransition(
                    release_id=release.release_id,
                    from_state="validated",
                    to_state="staging",
                    actor=str(actor),
                    reason="bundle staging verification passed",
                    pointer_generation=generation,
                )
            )
        self._update_pool_metrics()
        return True

    async def activate_model_release(
        self,
        *,
        model_name: str,
        model_version: str,
        environment: str,
        expected_generation: int,
        actor: str,
        reason: str,
        bootstrap: bool,
        rollback: bool,
        performance_evidence: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        """Atomically update the active pointer with generation fencing."""
        async with self.session_factory.begin() as session:
            pointer_result = await session.execute(
                select(ModelReleasePointer)
                .where(
                    ModelReleasePointer.model_name == str(model_name),
                    ModelReleasePointer.environment == str(environment),
                    ModelReleasePointer.slot == "active",
                )
                .with_for_update()
            )
            pointer = pointer_result.scalar_one_or_none()
            current_generation = int(pointer.generation) if pointer else 0
            if current_generation != int(expected_generation):
                return None
            target_result = await session.execute(
                select(ModelRelease)
                .where(
                    ModelRelease.model_name == str(model_name),
                    ModelRelease.model_version == str(model_version),
                )
                .with_for_update()
            )
            target = target_result.scalar_one_or_none()
            if target is None:
                return None
            from video_commerce.ml.model_release_compatibility import (
                model_release_compatibility,
            )

            target_manifest = dict(target.bundle_manifest or {})
            target_compatibility = model_release_compatibility(
                str(model_name), target_manifest
            )
            if not target_compatibility.compatible:
                return None
            if bootstrap:
                if pointer is not None or target.lifecycle_state != "registered":
                    return None
            elif rollback:
                if (
                    target.lifecycle_state != "retired"
                    or target.validation_status != "passed"
                ):
                    return None
            elif (
                target.lifecycle_state != "staging"
                or target.validation_status != "passed"
            ):
                return None
            if not bootstrap:
                evaluation_result = await session.execute(
                    select(ModelReleaseEvaluation)
                    .where(
                        ModelReleaseEvaluation.release_id == target.release_id,
                        ModelReleaseEvaluation.decision == "passed",
                        ModelReleaseEvaluation.policy_version
                        == target_compatibility.policy_version,
                    )
                    .order_by(desc(ModelReleaseEvaluation.created_at))
                    .limit(1)
                )
                evaluation = evaluation_result.scalar_one_or_none()
                max_age_hours = max(
                    1, int(os.getenv("MODEL_RELEASE_EVALUATION_MAX_AGE_HOURS", "168"))
                )
                if evaluation is None or evaluation.created_at < _utc_now() - timedelta(
                    hours=max_age_hours
                ):
                    return None
                # A promotion is only meaningful against the release it would
                # replace: an evaluation made against an older or different
                # champion does not prove the target beats what is serving.
                if (
                    not rollback
                    and pointer is not None
                    and str(evaluation.champion_release_id or "")
                    != str(pointer.release_id)
                ):
                    logger.warning(
                        "model_release_activation_rejected",
                        extra={
                            "reason": "champion_not_active",
                            "release_id": str(target.release_id),
                            "evaluation_champion_release_id": str(
                                evaluation.champion_release_id or ""
                            ),
                            "active_release_id": str(pointer.release_id),
                        },
                    )
                    return None
                from video_commerce.ml.model_release_quality import (
                    PHASE_C_QUALITY_GATE_POLICY_VERSIONS,
                )

                if (
                    target_compatibility.policy_version
                    in PHASE_C_QUALITY_GATE_POLICY_VERSIONS
                ):
                    from video_commerce.ml.phase_c_evidence import (
                        performance_evidence_valid,
                        quality_gate_snapshot_valid,
                    )

                    if (
                        not quality_gate_snapshot_valid(
                            dict(evaluation.gate_config or {})
                        )
                        or dict(evaluation.metrics or {}).get("onnx_holdout_parity")
                        is not True
                    ):
                        return None
                    gate_snapshot = dict(evaluation.gate_config or {})
                    prerequisites = dict(
                        gate_snapshot.get("prerequisite_evaluations") or {}
                    )
                    catalog_sha = dict(
                        gate_snapshot.get("candidate_recall_evidence") or {}
                    ).get("catalog_manifest_sha256")
                    if (
                        set(prerequisites) != {"features", "fusion", "calibration"}
                        or not catalog_sha
                    ):
                        return None
                    for kind, prerequisite_id in prerequisites.items():
                        prerequisite_result = await session.execute(
                            select(ModelReleaseEvaluation).where(
                                ModelReleaseEvaluation.evaluation_id
                                == str(prerequisite_id),
                                ModelReleaseEvaluation.policy_version
                                == target_compatibility.policy_version,
                                ModelReleaseEvaluation.decision == "passed",
                                ModelReleaseEvaluation.champion_release_id
                                == evaluation.champion_release_id,
                                ModelReleaseEvaluation.dataset_manifest_sha256
                                == evaluation.dataset_manifest_sha256,
                            )
                        )
                        prerequisite = prerequisite_result.scalar_one_or_none()
                        if (
                            prerequisite is None
                            or not quality_gate_snapshot_valid(
                                dict(prerequisite.gate_config or {}),
                                experiment_kind=kind,
                            )
                            or dict(prerequisite.metrics or {}).get(
                                "onnx_holdout_parity"
                            )
                            is not True
                        ):
                            return None
                        prerequisite_catalog = dict(
                            dict(prerequisite.gate_config or {}).get(
                                "candidate_recall_evidence"
                            )
                            or {}
                        ).get("catalog_manifest_sha256")
                        if prerequisite_catalog != catalog_sha:
                            return None

                    if rollback and performance_evidence is None:
                        previous_activation = await session.execute(
                            select(ModelReleaseTransition)
                            .where(
                                ModelReleaseTransition.release_id == target.release_id,
                                ModelReleaseTransition.to_state == "active",
                            )
                            .order_by(desc(ModelReleaseTransition.created_at))
                            .limit(1)
                        )
                        previous_audit = previous_activation.scalar_one_or_none()
                        if previous_audit is not None:
                            try:
                                audit_payload = json.loads(previous_audit.reason)
                            except (TypeError, ValueError):
                                audit_payload = {}
                            if isinstance(audit_payload, dict):
                                performance_evidence = audit_payload.get(
                                    "performance_evidence"
                                )

                    if not performance_evidence_valid(
                        performance_evidence
                        or dict(evaluation.metrics or {}).get("performance_evidence"),
                        release_id=target.release_id,
                        manifest=target_manifest,
                    ):
                        return None
            elif (
                target_manifest.get("feature_definition_version")
                == "ranking_ltr_v3_categorical_sources"
            ):
                # Bootstrap cannot bypass the new feature and performance gates.
                return None

            next_generation = current_generation + 1
            if pointer is not None:
                current_result = await session.execute(
                    select(ModelRelease)
                    .where(ModelRelease.release_id == pointer.release_id)
                    .with_for_update()
                )
                current = current_result.scalar_one_or_none()
                if current is not None and current.release_id != target.release_id:
                    current_manifest = dict(current.bundle_manifest or {})
                    for compatibility_key in target_compatibility.compatibility_keys:
                        if current_manifest.get(
                            compatibility_key
                        ) != target_manifest.get(compatibility_key):
                            return None
                    previous_state = current.lifecycle_state
                    current.lifecycle_state = "retired"
                    session.add(
                        ModelReleaseTransition(
                            release_id=current.release_id,
                            from_state=previous_state,
                            to_state="retired",
                            actor=str(actor),
                            reason=str(reason),
                            pointer_generation=next_generation,
                        )
                    )
                pointer.release_id = target.release_id
                pointer.generation = next_generation
                pointer.updated_by = str(actor)
                pointer.reason = str(reason)
            else:
                pointer = ModelReleasePointer(
                    model_name=str(model_name),
                    environment=str(environment),
                    slot="active",
                    release_id=target.release_id,
                    generation=next_generation,
                    updated_by=str(actor),
                    reason=str(reason),
                )
                session.add(pointer)
            previous_target_state = target.lifecycle_state
            target.lifecycle_state = "active"
            if bootstrap:
                target.bootstrap_uncompared = True
            session.add(
                ModelReleaseTransition(
                    release_id=target.release_id,
                    from_state=previous_target_state,
                    to_state="active",
                    actor=str(actor),
                    reason=(
                        json.dumps(
                            {
                                "reason": str(reason),
                                "performance_evidence": performance_evidence,
                            },
                            sort_keys=True,
                        )
                        if performance_evidence
                        else str(reason)
                    ),
                    pointer_generation=next_generation,
                )
            )
        self._update_pool_metrics()
        return {
            "release_id": target.release_id,
            "model_name": target.model_name,
            "model_version": target.model_version,
            "generation": next_generation,
        }

    async def get_model_release_pointer(
        self, model_name: str, *, environment: str, slot: str
    ) -> Optional[Dict[str, Any]]:
        if not self.enabled:
            return None
        async with self.session_factory() as session:
            result = await session.execute(
                select(ModelReleasePointer, ModelRelease)
                .join(
                    ModelRelease,
                    ModelRelease.release_id == ModelReleasePointer.release_id,
                )
                .where(
                    ModelReleasePointer.model_name == str(model_name),
                    ModelReleasePointer.environment == str(environment),
                    ModelReleasePointer.slot == str(slot),
                )
            )
            row = result.first()
        self._update_pool_metrics()
        if row is None:
            return None
        pointer, release = row
        return {
            **self._model_release_dict(release),
            "environment": pointer.environment,
            "slot": pointer.slot,
            "generation": int(pointer.generation),
            "updated_by": pointer.updated_by,
            "reason": pointer.reason,
            "updated_at": pointer.updated_at.timestamp()
            if pointer.updated_at
            else None,
        }

    async def list_model_releases(
        self, model_name: str, *, limit: int = 50
    ) -> List[Dict[str, Any]]:
        if not self.enabled:
            return []
        async with self.session_factory() as session:
            result = await session.execute(
                select(ModelRelease)
                .where(ModelRelease.model_name == str(model_name))
                .order_by(desc(ModelRelease.created_at))
                .limit(max(1, min(int(limit), 500)))
            )
            releases = result.scalars().all()
        self._update_pool_metrics()
        return [self._model_release_dict(release) for release in releases]

    async def get_active_model_checkpoint(
        self, model_name: str, *, environment: str
    ) -> Optional[Dict[str, Any]]:
        """Return only the checkpoint authorized by the active release pointer."""
        if not self.enabled:
            return None
        async with self.session_factory() as session:
            result = await session.execute(
                select(ModelReleasePointer, ModelRelease, ModelCheckpoint)
                .join(
                    ModelRelease,
                    ModelRelease.release_id == ModelReleasePointer.release_id,
                )
                .join(
                    ModelCheckpoint,
                    ModelCheckpoint.id == ModelRelease.checkpoint_id,
                )
                .where(
                    ModelReleasePointer.model_name == str(model_name),
                    ModelReleasePointer.environment == str(environment),
                    ModelReleasePointer.slot == "active",
                    ModelRelease.lifecycle_state == "active",
                )
            )
            row = result.first()
        self._update_pool_metrics()
        if row is None:
            return None
        pointer, release, checkpoint = row
        payload = dict(checkpoint.payload or {})
        payload.update(
            {
                "model_release_id": release.release_id,
                "active_generation": int(pointer.generation),
                "quality_gate_policy_version": (release.bundle_manifest or {}).get(
                    "quality_gate_policy_version"
                ),
            }
        )
        return {
            "id": checkpoint.id,
            "model_name": checkpoint.model_name,
            "model_version": checkpoint.model_version,
            "checkpoint_path": checkpoint.checkpoint_path,
            "payload": payload,
            "created_at": (
                checkpoint.created_at.timestamp() if checkpoint.created_at else None
            ),
            "release_id": release.release_id,
            "generation": int(pointer.generation),
        }

    @staticmethod
    def _model_release_dict(release: ModelRelease) -> Dict[str, Any]:
        return {
            "release_id": release.release_id,
            "checkpoint_id": release.checkpoint_id,
            "model_name": release.model_name,
            "model_version": release.model_version,
            "lifecycle_state": release.lifecycle_state,
            "validation_status": release.validation_status,
            "bundle_manifest": dict(release.bundle_manifest or {}),
            "bootstrap_uncompared": bool(release.bootstrap_uncompared),
            "created_at": release.created_at.timestamp()
            if release.created_at
            else None,
            "updated_at": release.updated_at.timestamp()
            if release.updated_at
            else None,
        }

    async def get_latest_model_checkpoint(
        self, model_name: str
    ) -> Optional[Dict[str, Any]]:
        if not self.enabled:
            return None

        async with self.session_factory() as session:
            result = await session.execute(
                select(ModelCheckpoint)
                .where(ModelCheckpoint.model_name == model_name)
                .order_by(desc(ModelCheckpoint.created_at), desc(ModelCheckpoint.id))
                .limit(1)
            )
            row = result.scalar_one_or_none()
        self._update_pool_metrics()

        if row is None:
            return None

        return {
            "id": row.id,
            "model_name": row.model_name,
            "model_version": row.model_version,
            "checkpoint_path": row.checkpoint_path,
            "payload": row.payload or {},
            "created_at": row.created_at.timestamp() if row.created_at else None,
        }

    async def get_model_checkpoint_by_version(
        self, model_name: str, model_version: str
    ) -> Optional[Dict[str, Any]]:
        """Return the newest exact business version; never fall back to latest."""
        if not self.enabled:
            return None
        async with self.session_factory() as session:
            result = await session.execute(
                select(ModelCheckpoint)
                .where(
                    ModelCheckpoint.model_name == str(model_name),
                    ModelCheckpoint.model_version == str(model_version),
                )
                .order_by(desc(ModelCheckpoint.created_at), desc(ModelCheckpoint.id))
                .limit(1)
            )
            row = result.scalar_one_or_none()
        self._update_pool_metrics()
        if row is None:
            return None
        return {
            "id": row.id,
            "model_name": row.model_name,
            "model_version": row.model_version,
            "checkpoint_path": row.checkpoint_path,
            "payload": row.payload or {},
            "created_at": row.created_at.timestamp() if row.created_at else None,
        }

    async def get_model_checkpoint_for_materialization_run(
        self, model_name: str, materialization_run_id: str
    ) -> Optional[Dict[str, Any]]:
        if not self.enabled:
            return None
        async with self.session_factory() as session:
            result = await session.execute(
                select(ModelCheckpoint).where(
                    ModelCheckpoint.model_name == model_name,
                    ModelCheckpoint.materialization_run_id
                    == str(materialization_run_id),
                )
            )
            row = result.scalar_one_or_none()
        if row is None:
            return None
        return {
            "id": row.id,
            "model_name": row.model_name,
            "model_version": row.model_version,
            "checkpoint_path": row.checkpoint_path,
            "payload": row.payload or {},
            "created_at": row.created_at.timestamp() if row.created_at else None,
        }


def _sql_operation(statement: Optional[str]) -> str:
    if not statement:
        return "unknown"
    return statement.strip().split(None, 1)[0].lower() or "unknown"


def _copy_analytics_summary(summary: Dict[str, Any]) -> Dict[str, Any]:
    copied = dict(summary)
    copied["action_counts"] = dict(summary.get("action_counts") or {})
    return copied
