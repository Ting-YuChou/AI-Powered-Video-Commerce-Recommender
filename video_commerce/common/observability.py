"""
Observability utilities for request tracing, structured logging, and metrics.
"""

from __future__ import annotations

import contextvars
import fcntl
import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Dict, Optional

import psutil
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
    multiprocess,
    start_http_server,
)

from video_commerce.common.content_priority import (
    CONTENT_PRIORITIES,
    normalize_content_priority,
)


request_id_ctx_var: contextvars.ContextVar[str] = contextvars.ContextVar(
    "request_id", default="-"
)

_STANDARD_LOG_FIELDS = {
    "args",
    "asctime",
    "created",
    "exc_info",
    "exc_text",
    "filename",
    "funcName",
    "levelname",
    "levelno",
    "lineno",
    "module",
    "msecs",
    "message",
    "msg",
    "name",
    "pathname",
    "process",
    "processName",
    "relativeCreated",
    "stack_info",
    "thread",
    "threadName",
}


class RequestContextFilter(logging.Filter):
    """Inject request context into every log record."""

    def filter(self, record: logging.LogRecord) -> bool:
        if not hasattr(record, "request_id"):
            record.request_id = request_id_ctx_var.get()
        if not hasattr(record, "service"):
            record.service = "video-commerce-api"
        trace_context = get_current_trace_context()
        if trace_context:
            record.trace_id = trace_context["trace_id"]
            record.span_id = trace_context["span_id"]
        return True


class JsonFormatter(logging.Formatter):
    """Minimal JSON formatter for structured logs."""

    def format(self, record: logging.LogRecord) -> str:
        payload: Dict[str, Any] = {
            "timestamp": self.formatTime(record, "%Y-%m-%dT%H:%M:%S"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "request_id": getattr(record, "request_id", request_id_ctx_var.get()),
            "service": getattr(record, "service", "video-commerce-api"),
        }
        if getattr(record, "trace_id", None):
            payload["trace_id"] = record.trace_id
        if getattr(record, "span_id", None):
            payload["span_id"] = record.span_id

        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)

        for key, value in record.__dict__.items():
            if key in _STANDARD_LOG_FIELDS or key in payload:
                continue
            if value is None:
                continue
            if isinstance(value, (str, int, float, bool, list, dict)):
                payload[key] = value
            else:
                payload[key] = str(value)

        return json.dumps(payload, ensure_ascii=True)


def get_current_trace_context() -> Optional[Dict[str, str]]:
    """Return active OpenTelemetry trace identifiers when tracing is enabled."""
    try:
        from opentelemetry import trace
        from opentelemetry.trace import INVALID_SPAN_CONTEXT
    except Exception:
        return None

    span = trace.get_current_span()
    if not span:
        return None
    context = span.get_span_context()
    if not context or context == INVALID_SPAN_CONTEXT or not context.is_valid:
        return None
    return {
        "trace_id": format(context.trace_id, "032x"),
        "span_id": format(context.span_id, "016x"),
    }


def prometheus_multiprocess_dir() -> Optional[str]:
    """Return the prometheus_client multiprocess directory, if enabled.

    prometheus_client picks mmap-backed values at import time from the same
    variables, so this must already be set in the environment of every worker.
    """
    return (
        os.environ.get("PROMETHEUS_MULTIPROC_DIR")
        or os.environ.get("prometheus_multiproc_dir")
        or None
    )


def prepare_prometheus_multiprocess_dir(path: Optional[str] = None) -> int:
    """Create the multiprocess directory and remove stale ``*.db`` files.

    Run once per container start, before uvicorn forks its workers: the
    directory (a tmpfs or Memory emptyDir) survives in-pod container restarts,
    and files left by a previous container would otherwise be merged into the
    new process' counters. The flock keeps two concurrent invocations from
    racing; it is never held while workers run. Returns the removed file count.
    """
    directory = path or prometheus_multiprocess_dir()
    if not directory:
        return 0
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    removed = 0
    with open(root / ".prepare.lock", "w") as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX)
        try:
            for stale in root.glob("*.db"):
                stale.unlink(missing_ok=True)
                removed += 1
        finally:
            fcntl.flock(lock_file, fcntl.LOCK_UN)
    return removed


def configure_logging(monitoring_config) -> None:
    """Configure root logging according to monitoring settings."""
    root_logger = logging.getLogger()
    log_level_name = getattr(monitoring_config, "log_level", "INFO").upper()
    log_level = getattr(logging, log_level_name, logging.INFO)
    formatter: logging.Formatter

    if getattr(monitoring_config, "structured_logging", True):
        formatter = JsonFormatter()
    else:
        formatter = logging.Formatter(
            getattr(
                monitoring_config,
                "log_format",
                "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
            )
        )

    handler = logging.StreamHandler()
    handler.setFormatter(formatter)
    handler.addFilter(RequestContextFilter())

    root_logger.handlers.clear()
    root_logger.addHandler(handler)
    root_logger.setLevel(log_level)

    for logger_name in ("uvicorn", "uvicorn.error"):
        logger = logging.getLogger(logger_name)
        logger.handlers.clear()
        logger.propagate = True
        logger.setLevel(log_level)
    access_logger = logging.getLogger("uvicorn.access")
    access_logger.handlers.clear()
    access_logger.propagate = True
    access_logger.setLevel(logging.WARNING)

    third_party_level = logging.WARNING if log_level <= logging.INFO else log_level
    for logger_name in ("httpcore", "httpx", "aiokafka", "opentelemetry"):
        logging.getLogger(logger_name).setLevel(third_party_level)


class ObservabilityManager:
    """Prometheus metrics collector and request instrumentation.

    Every Gauge declares ``multiprocess_mode`` so ``/metrics`` stays correct when
    uvicorn runs several workers with ``PROMETHEUS_MULTIPROC_DIR`` set:
    per-process counts use ``livesum``, per-process health flags ``livemin`` or
    ``livemax``, observations of shared external state ``mostrecent``, and
    versions, peaks and timestamps ``max``. Single-process exporters ignore it.
    """

    _PROCESS_METRICS_REFRESH_SECONDS = 15.0

    def __init__(self) -> None:
        self.registry = CollectorRegistry(auto_describe=True)
        self.multiprocess_dir = prometheus_multiprocess_dir()
        self._multiprocess_registry: Optional[CollectorRegistry] = None
        self._process_metrics_refreshed_at = 0.0
        self.http_requests_total = Counter(
            "video_commerce_http_requests_total",
            "HTTP requests processed by the API",
            ["method", "path", "status"],
            registry=self.registry,
        )
        self.http_request_duration_seconds = Histogram(
            "video_commerce_http_request_duration_seconds",
            "HTTP request latency in seconds",
            ["method", "path"],
            buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 30),
            registry=self.registry,
        )
        self.http_requests_in_progress = Gauge(
            "video_commerce_http_requests_in_progress",
            "HTTP requests currently being processed",
            registry=self.registry,
            multiprocess_mode="livesum",
        )
        self.http_request_exceptions_total = Counter(
            "video_commerce_http_request_exceptions_total",
            "Unhandled HTTP request exceptions",
            ["method", "path", "exception_type"],
            registry=self.registry,
        )
        self.process_cpu_percent = Gauge(
            "video_commerce_process_cpu_percent",
            "Process CPU utilization percentage",
            registry=self.registry,
            multiprocess_mode="livesum",
        )
        self.process_resident_memory_bytes = Gauge(
            "video_commerce_process_resident_memory_bytes",
            "Resident memory size in bytes",
            registry=self.registry,
            multiprocess_mode="livesum",
        )
        self.redis_ops_per_sec = Gauge(
            "video_commerce_redis_ops_per_sec",
            "Redis instantaneous operations per second",
            ["role"],
            registry=self.registry,
            multiprocess_mode="mostrecent",
        )
        self.redis_connected_clients = Gauge(
            "video_commerce_redis_connected_clients",
            "Redis connected clients",
            ["role"],
            registry=self.registry,
            multiprocess_mode="mostrecent",
        )
        self.redis_used_memory_bytes = Gauge(
            "video_commerce_redis_used_memory_bytes",
            "Redis used memory in bytes",
            ["role"],
            registry=self.registry,
            multiprocess_mode="mostrecent",
        )
        self.redis_maxmemory_bytes = Gauge(
            "video_commerce_redis_maxmemory_bytes",
            "Redis configured max memory in bytes",
            ["role"],
            registry=self.registry,
            multiprocess_mode="mostrecent",
        )
        self.redis_memory_fragmentation_ratio = Gauge(
            "video_commerce_redis_memory_fragmentation_ratio",
            "Redis memory fragmentation ratio",
            ["role"],
            registry=self.registry,
            multiprocess_mode="mostrecent",
        )
        self.kafka_producer_connected = Gauge(
            "video_commerce_kafka_producer_connected",
            "Kafka producer connection status",
            registry=self.registry,
            multiprocess_mode="mostrecent",
        )
        self.kafka_messages_produced_total = Counter(
            "video_commerce_kafka_messages_produced_total",
            "Kafka messages produced by topic and status",
            ["topic", "status"],
            registry=self.registry,
        )
        self.kafka_messages_consumed_total = Counter(
            "video_commerce_kafka_messages_consumed_total",
            "Kafka messages consumed by topic, group, and status",
            ["topic", "group_id", "status"],
            registry=self.registry,
        )
        self.kafka_message_processing_seconds = Histogram(
            "video_commerce_kafka_message_processing_seconds",
            "Kafka message processing latency in seconds",
            ["topic", "group_id"],
            buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 30, 60),
            registry=self.registry,
        )
        self.kafka_message_retries_total = Counter(
            "video_commerce_kafka_message_retries_total",
            "Kafka message handler retry attempts",
            ["topic", "group_id"],
            registry=self.registry,
        )
        self.kafka_dead_letter_messages_total = Counter(
            "video_commerce_kafka_dead_letter_messages_total",
            "Kafka messages published to the dead-letter topic",
            ["source_topic", "dead_letter_topic"],
            registry=self.registry,
        )
        self.kafka_consumer_lag = Gauge(
            "video_commerce_kafka_consumer_lag",
            "Kafka consumer lag by consumer group (-1 when unavailable)",
            ["group_id"],
            registry=self.registry,
            multiprocess_mode="mostrecent",
        )
        self.worker_live_instances = Gauge(
            "video_commerce_worker_live_instances",
            "Number of live worker instances observed via Redis heartbeats",
            ["service"],
            registry=self.registry,
            multiprocess_mode="mostrecent",
        )
        self.worker_status = Gauge(
            "video_commerce_worker_status",
            "Worker health status observed via Redis heartbeats (1=healthy, 0=unhealthy)",
            ["service"],
            registry=self.registry,
            multiprocess_mode="mostrecent",
        )
        self.worker_heartbeat_timestamp_seconds = Gauge(
            "video_commerce_worker_heartbeat_timestamp_seconds",
            "Unix timestamp of the latest worker heartbeat observed by the worker itself",
            ["service", "instance_id"],
            registry=self.registry,
            multiprocess_mode="max",
        )
        self.worker_messages_processed_total = Counter(
            "video_commerce_worker_messages_processed_total",
            "Messages processed by background workers",
            ["service", "topic", "status"],
            registry=self.registry,
        )
        self.worker_message_processing_seconds = Histogram(
            "video_commerce_worker_message_processing_seconds",
            "Worker message processing latency in seconds",
            ["service", "topic"],
            buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 30, 60, 120, 300),
            registry=self.registry,
        )
        self.asr_transcriptions_total = Counter(
            "video_commerce_asr_transcriptions_total",
            "Uploaded content ASR attempts by outcome",
            ["status"],
            registry=self.registry,
        )
        self.asr_transcription_duration_seconds = Histogram(
            "video_commerce_asr_transcription_duration_seconds",
            "Audio extraction and ASR latency in seconds",
            ["status"],
            buckets=(0.1, 0.25, 0.5, 1, 2, 5, 10, 30, 60, 120, 300),
            registry=self.registry,
        )
        self.asr_alignment_total = Counter(
            "video_commerce_asr_alignment_total",
            "Forced alignment attempts by outcome",
            ["status"],
            registry=self.registry,
        )
        self.asr_alignment_duration_seconds = Histogram(
            "video_commerce_asr_alignment_duration_seconds",
            "ASR plus forced-alignment latency in seconds",
            ["status"],
            buckets=(0.1, 0.25, 0.5, 1, 2, 5, 10, 30, 60, 120, 300),
            registry=self.registry,
        )
        self.asr_segment_count = Histogram(
            "video_commerce_asr_segment_count",
            "Timestamped ASR segments emitted per content item",
            buckets=(0, 1, 2, 4, 8, 16, 32, 64),
            registry=self.registry,
        )
        self.worker_training_runs_total = Counter(
            "video_commerce_worker_training_runs_total",
            "Model trainer runs by trigger and status",
            ["trigger", "status"],
            registry=self.registry,
        )
        self.worker_training_duration_seconds = Histogram(
            "video_commerce_worker_training_duration_seconds",
            "Model trainer run duration in seconds",
            ["trigger"],
            buckets=(1, 5, 10, 30, 60, 120, 300, 600, 1200, 3600),
            registry=self.registry,
        )
        self.database_query_duration_seconds = Histogram(
            "video_commerce_database_query_duration_seconds",
            "Postgres operation latency in seconds",
            ["operation", "status"],
            buckets=(0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10),
            registry=self.registry,
        )
        self.database_queries_total = Counter(
            "video_commerce_database_queries_total",
            "Postgres operations by operation and status",
            ["operation", "status"],
            registry=self.registry,
        )
        self.database_pool_connections = Gauge(
            "video_commerce_database_pool_connections",
            "SQLAlchemy pool connection counts",
            ["state"],
            registry=self.registry,
            multiprocess_mode="livesum",
        )
        self.recommendation_requests_total = Counter(
            "video_commerce_recommendation_requests_total",
            "Recommendation requests by outcome, cache state, and serving path",
            ["result", "cache_hit", "serving_path"],
            registry=self.registry,
        )
        self.recommendation_candidates = Histogram(
            "video_commerce_recommendation_candidates",
            "Candidate counts seen by recommendation serving",
            ["stage"],
            buckets=(0, 1, 5, 10, 25, 50, 100, 250, 500, 1000),
            registry=self.registry,
        )
        self.ranking_batch_queue_depth = Gauge(
            "video_commerce_ranking_batch_queue_depth",
            "Queued ranking requests in the local micro-batcher",
            registry=self.registry,
            multiprocess_mode="livesum",
        )
        self.ranking_batch_size = Histogram(
            "video_commerce_ranking_batch_size",
            "Ranking requests combined per micro-batch",
            ["path"],
            buckets=(1, 2, 4, 8, 16, 32, 64),
            registry=self.registry,
        )
        self.ranking_batch_candidates = Histogram(
            "video_commerce_ranking_batch_candidates",
            "Candidate products processed per ranking batch",
            ["path"],
            buckets=(1, 10, 25, 50, 100, 250, 500, 1000, 2500, 5000),
            registry=self.registry,
        )
        self.ranking_batch_queue_wait_seconds = Histogram(
            "video_commerce_ranking_batch_queue_wait_seconds",
            "Maximum request queue wait before a ranking batch dispatches",
            ["path"],
            buckets=(
                0.0005,
                0.001,
                0.0025,
                0.005,
                0.01,
                0.025,
                0.05,
                0.1,
                0.25,
                0.5,
                1,
            ),
            registry=self.registry,
        )
        self.ranking_batch_fill_ratio = Histogram(
            "video_commerce_ranking_batch_fill_ratio",
            "Fraction of configured maximum batch size used by each ranking batch",
            ["path"],
            buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 1.0),
            registry=self.registry,
        )
        self.ranking_batch_target_fill_ratio = Histogram(
            "video_commerce_ranking_batch_target_fill_ratio",
            "Fraction of configured target batch size used by each ranking batch",
            ["path"],
            buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 1.0, 2.0),
            registry=self.registry,
        )
        self.ranking_batch_stage_seconds = Histogram(
            "video_commerce_ranking_batch_stage_seconds",
            "Ranking micro-batch execution time by stage",
            ["path", "stage"],
            buckets=(
                0.0005,
                0.001,
                0.0025,
                0.005,
                0.01,
                0.025,
                0.05,
                0.1,
                0.25,
                0.5,
                1,
                2,
                5,
            ),
            registry=self.registry,
        )
        self.ranking_active_batches = Gauge(
            "video_commerce_ranking_active_batches",
            "Ranking batches currently executing",
            registry=self.registry,
            multiprocess_mode="livesum",
        )
        self.ranking_effective_runner_capacity = Gauge(
            "video_commerce_ranking_effective_runner_capacity",
            "Dispatchable ranking runner batch slots known to the coordinator",
            registry=self.registry,
            multiprocess_mode="mostrecent",
        )
        self.ranking_healthy_runners = Gauge(
            "video_commerce_ranking_healthy_runners",
            "Protocol-ready ranking runners with verified trained models",
            registry=self.registry,
            multiprocess_mode="mostrecent",
        )
        self.ranking_draining_runners = Gauge(
            "video_commerce_ranking_draining_runners",
            "Ranking runners draining and excluded from new dispatch",
            registry=self.registry,
            multiprocess_mode="mostrecent",
        )
        self.ranking_admission_rejections_total = Counter(
            "video_commerce_ranking_admission_rejections_total",
            "Ranking requests rejected before dispatch by admission reason",
            ["reason"],
            registry=self.registry,
        )
        self.ranking_cancelled_total = Counter(
            "video_commerce_ranking_cancelled_total",
            "Ranking requests cancelled or expired before inference",
            ["reason"],
            registry=self.registry,
        )
        self.ranking_direct_total = Counter(
            "video_commerce_ranking_direct_total",
            "Ranking requests handled outside normal micro-batch execution",
            ["reason"],
            registry=self.registry,
        )
        self.ranking_runner_queue_depth = Gauge(
            "video_commerce_ranking_runner_queue_depth",
            "Queued ranking micro-batches inside each ranking runner",
            registry=self.registry,
            multiprocess_mode="livesum",
        )
        self.ranking_runner_batches_total = Counter(
            "video_commerce_ranking_runner_batches_total",
            "Ranking runner micro-batches by outcome",
            ["status"],
            registry=self.registry,
        )
        self.ranking_runner_endpoint_inflight = Gauge(
            "video_commerce_ranking_runner_endpoint_inflight_batches",
            "Coordinator in-flight ranking batches by runner endpoint",
            ["endpoint"],
            registry=self.registry,
            multiprocess_mode="livesum",
        )
        self.ranking_runner_endpoint_available_connections = Gauge(
            "video_commerce_ranking_runner_endpoint_available_connections",
            "Coordinator available ranking-runner persistent connections by endpoint",
            ["endpoint"],
            registry=self.registry,
            multiprocess_mode="livesum",
        )
        self.ranking_runner_endpoint_events_total = Counter(
            "video_commerce_ranking_runner_endpoint_events_total",
            "Coordinator runner endpoint events",
            ["endpoint", "event"],
            registry=self.registry,
        )
        self.ranking_runtime_auth_total = Counter(
            "video_commerce_ranking_runtime_auth_total",
            "Ranking TCP protocol connection auth outcomes by server role",
            ["role", "result"],
            registry=self.registry,
        )
        self.ranking_runner_endpoint_state = Gauge(
            "video_commerce_ranking_runner_endpoint_state",
            "Coordinator runner endpoint state as a one-hot gauge",
            ["endpoint", "state"],
            registry=self.registry,
            multiprocess_mode="mostrecent",
        )
        self.ranking_runner_endpoint_missing_refreshes = Gauge(
            "video_commerce_ranking_runner_endpoint_missing_refreshes",
            "Consecutive DNS refreshes missing a known runner endpoint",
            ["endpoint"],
            registry=self.registry,
            multiprocess_mode="livemax",
        )
        self.ranking_runner_endpoint_removed_total = Counter(
            "video_commerce_ranking_runner_endpoint_removed_total",
            "Coordinator runner endpoint removals by reason",
            ["endpoint", "reason"],
            registry=self.registry,
        )
        self.ranking_runner_late_writes_total = Counter(
            "video_commerce_ranking_runner_late_writes_total",
            "Ranking runner responses that could not be written because the client disconnected",
            ["exception_type"],
            registry=self.registry,
        )
        self.ranking_wait_for_runner_slot_seconds = Histogram(
            "video_commerce_ranking_wait_for_runner_slot_seconds",
            "Time spent waiting for a ranking-runner dispatch slot",
            buckets=(
                0.0005,
                0.001,
                0.0025,
                0.005,
                0.01,
                0.025,
                0.05,
                0.1,
                0.25,
                0.5,
                1,
                2,
                5,
            ),
            registry=self.registry,
        )
        self.ranking_runner_payload_bytes = Histogram(
            "video_commerce_ranking_runner_payload_bytes",
            "Encoded ranking-runner request payload bytes by internal payload version",
            ["payload_version"],
            buckets=(
                1024,
                4096,
                16384,
                65536,
                262144,
                1048576,
                4194304,
                16777216,
                33554432,
            ),
            registry=self.registry,
        )
        self.ranking_trimodal_presence_total = Counter(
            "video_commerce_ranking_trimodal_presence_total",
            "Trimodal ranking inputs by modality and presence",
            ["modality", "present"],
            registry=self.registry,
        )
        self.ranking_trimodal_context_skipped_total = Counter(
            "video_commerce_ranking_trimodal_context_skipped_total",
            "Ranking requests sent without the temporal multimodal context",
            ["reason"],
            registry=self.registry,
        )
        self.ranking_trimodal_gate = Histogram(
            "video_commerce_ranking_trimodal_gate",
            "Candidate modality gate values",
            ["modality"],
            buckets=(0, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 1),
            registry=self.registry,
        )
        self.user_features_missing_known_user_total = Counter(
            "video_commerce_user_features_missing_known_user_total",
            "Serving reads where a known user had no official uf: feature key",
            registry=self.registry,
        )
        self.ranking_candidate_sidecar_miss_total = Counter(
            "video_commerce_ranking_candidate_sidecar_miss_total",
            "Candidate IDs absent from the checkpoint-locked embedding sidecar",
            registry=self.registry,
        )
        self.ranking_trimodal_packed_payload_bytes = Histogram(
            "video_commerce_ranking_trimodal_packed_payload_bytes",
            "Bytes in one packed temporal multimodal ranking context",
            buckets=(1024, 4096, 16384, 32768, 65536, 131072, 262144),
            registry=self.registry,
        )
        self.ranking_trimodal_inference_seconds = Histogram(
            "video_commerce_ranking_trimodal_inference_seconds",
            "Trimodal ranking model forward latency",
            buckets=(0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1),
            registry=self.registry,
        )
        self.ranking_coordinator_client_errors_total = Counter(
            "video_commerce_ranking_coordinator_client_errors_total",
            "Ranking-service coordinator client errors by reason",
            ["reason"],
            registry=self.registry,
        )
        self.ranking_adapter_requests_total = Counter(
            "video_commerce_ranking_adapter_requests_total",
            "Ranking adapter requests by terminal outcome",
            ["outcome"],
            registry=self.registry,
        )
        self.ranking_adapter_stage_seconds = Histogram(
            "video_commerce_ranking_adapter_stage_seconds",
            "Ranking adapter feature, Triton, and post-processing latency",
            ["stage"],
            buckets=(0.0005, 0.001, 0.002, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1),
            registry=self.registry,
        )
        self.ranking_adapter_inflight = Gauge(
            "video_commerce_ranking_adapter_inflight",
            "Ranking adapter requests currently admitted",
            registry=self.registry,
            multiprocess_mode="livesum",
        )
        self.ranking_triton_model_ready = Gauge(
            "video_commerce_ranking_triton_model_ready",
            "Whether the exact required Triton model version is ready",
            registry=self.registry,
            multiprocess_mode="mostrecent",
        )
        self.upstream_requests_total = Counter(
            "video_commerce_upstream_requests_total",
            "Internal upstream HTTP requests by target and status",
            ["target", "status"],
            registry=self.registry,
        )
        self.upstream_inflight = Gauge(
            "video_commerce_upstream_inflight",
            "Internal upstream HTTP requests currently in flight",
            ["target"],
            registry=self.registry,
            multiprocess_mode="livesum",
        )
        self.rate_limiter_errors_total = Counter(
            "video_commerce_rate_limiter_errors_total",
            "Rate-limit decisions that failed open because Redis was slow or unavailable",
            ["reason"],
            registry=self.registry,
        )
        self.dependency_status = Gauge(
            "video_commerce_dependency_status",
            "Last readiness probe result per dependency: 1 healthy, 0.5 degraded, 0 unhealthy",
            ["service", "dependency"],
            registry=self.registry,
            multiprocess_mode="mostrecent",
        )
        self.feature_pipeline_mode = Gauge(
            "video_commerce_feature_pipeline_mode",
            "Configured interaction feature pipeline mode (1 for the active mode)",
            ["mode"],
            registry=self.registry,
            multiprocess_mode="max",
        )
        self.best_effort_tasks_total = Counter(
            "video_commerce_best_effort_tasks_total",
            "Best-effort background tasks by task name and outcome",
            ["task", "status"],
            registry=self.registry,
        )
        self.best_effort_queue_depth = Gauge(
            "video_commerce_best_effort_queue_depth",
            "Queued best-effort background tasks in this worker",
            registry=self.registry,
            multiprocess_mode="livesum",
        )
        self.interactions_ingested_total = Counter(
            "video_commerce_interactions_ingested_total",
            "Interaction ingest events by action and status",
            ["action", "status"],
            registry=self.registry,
        )
        self.public_event_clock_skew_seconds = Histogram(
            "video_commerce_public_event_clock_skew_seconds",
            "Client event time minus server receive time for public events "
            "(negative values include delivery delay)",
            ["kind"],
            buckets=(-300, -60, -10, -1, 0, 1, 10, 60, 300),
            registry=self.registry,
        )
        self.public_event_time_clamped_total = Counter(
            "video_commerce_public_event_time_clamped_total",
            "Public events whose client time was clamped to a server bound",
            ["kind", "bound"],
            registry=self.registry,
        )
        self.recommendation_impression_events_total = Counter(
            "video_commerce_recommendation_impression_events_total",
            "Recommendation impression lifecycle events by stage and status",
            ["stage", "status"],
            registry=self.registry,
        )
        self.recommendation_impression_untracked_total = Counter(
            "video_commerce_recommendation_impression_untracked_total",
            "Served slates returned without an impression_id, by cause",
            ["reason"],
            registry=self.registry,
        )
        self.recommendation_impression_outbox_write_age_seconds = Gauge(
            "video_commerce_recommendation_impression_outbox_write_age_seconds",
            "Age of the longest-running served-impression outbox write, sampled "
            "when an impression is staged; a growing value means a stuck write",
            registry=self.registry,
            multiprocess_mode="livemax",
        )
        self.recommendation_outbox_pending = Gauge(
            "video_commerce_recommendation_outbox_pending",
            "Unpublished served-impression outbox rows",
            registry=self.registry,
            multiprocess_mode="mostrecent",
        )
        self.recommendation_outbox_oldest_age_seconds = Gauge(
            "video_commerce_recommendation_outbox_oldest_age_seconds",
            "Age of the oldest unpublished served-impression outbox row",
            registry=self.registry,
            multiprocess_mode="mostrecent",
        )
        self.recommendation_outbox_terminal_total = Counter(
            "video_commerce_recommendation_outbox_terminal_total",
            "Served-impression outbox rows retired without publishing, by reason",
            ["reason"],
            registry=self.registry,
        )
        self.content_uploads_total = Counter(
            "video_commerce_content_uploads_total",
            "Content upload enqueue outcomes by priority and status",
            ["priority", "status"],
            registry=self.registry,
        )
        self.feature_lake_materialization_lag_seconds = Gauge(
            "feature_lake_materialization_lag_seconds",
            "Latest observed feature-lake materialization lag",
            ["record_type"],
            registry=self.registry,
            multiprocess_mode="mostrecent",
        )
        self.feature_lake_records_total = Counter(
            "feature_lake_records_total",
            "Feature-lake records by type and status",
            ["record_type", "status"],
            registry=self.registry,
        )
        self.feature_lake_dlq_total = Counter(
            "feature_lake_dlq_total",
            "Feature-lake records routed to DLQ",
            ["source_topic"],
            registry=self.registry,
        )
        self.catalog_outbox_pending = Gauge(
            "catalog_outbox_pending",
            "Unpublished catalog outbox rows from completed activations",
            registry=self.registry,
            multiprocess_mode="mostrecent",
        )
        self.catalog_outbox_oldest_age_seconds = Gauge(
            "catalog_outbox_oldest_age_seconds",
            "Age of the oldest unpublished catalog outbox row",
            registry=self.registry,
            multiprocess_mode="mostrecent",
        )
        self.catalog_outbox_terminal_total = Counter(
            "catalog_outbox_terminal_total",
            "Catalog outbox rows retired without publishing, by reason",
            ["reason"],
            registry=self.registry,
        )
        self.content_task_outbox_pending = Gauge(
            "content_task_outbox_pending",
            "Unpublished durable content processing tasks",
            registry=self.registry,
            multiprocess_mode="mostrecent",
        )
        self.content_task_outbox_oldest_age_seconds = Gauge(
            "content_task_outbox_oldest_age_seconds",
            "Age of the oldest unpublished content processing task",
            registry=self.registry,
            multiprocess_mode="mostrecent",
        )
        self.content_task_publish_retries_total = Counter(
            "content_task_publish_retries_total",
            "Content task outbox publish retries",
            ["reason"],
            registry=self.registry,
        )
        self.content_queue_wait_seconds = Histogram(
            "video_commerce_content_queue_wait_seconds",
            "Time from staging a content task to a worker first starting it, "
            "by priority",
            ["priority"],
            buckets=(1, 5, 15, 30, 60, 120, 300, 600, 1800, 3600, 7200),
            registry=self.registry,
        )
        self.content_oldest_queued_seconds = Gauge(
            "video_commerce_content_oldest_queued_seconds",
            "How long the oldest queued content task has waited for a worker, "
            "by priority (0 when none is queued)",
            ["priority"],
            registry=self.registry,
            multiprocess_mode="mostrecent",
        )
        self.content_orphan_objects = Gauge(
            "content_orphan_objects",
            "Managed upload objects without a durable content job",
            registry=self.registry,
            multiprocess_mode="mostrecent",
        )
        self.content_orphan_objects_deleted_total = Counter(
            "content_orphan_objects_deleted_total",
            "Orphan upload objects removed after the grace period",
            registry=self.registry,
        )
        self.content_processing_events_total = Counter(
            "content_processing_events_total",
            "Content processing lease and projection outcomes",
            ["outcome"],
            registry=self.registry,
        )
        self.content_processing_redrives_total = Counter(
            "video_commerce_content_processing_redrives_total",
            "Expired content processing leases handled by the reaper "
            "(redriven, exhausted, superseded)",
            ["outcome"],
            registry=self.registry,
        )
        self.content_modality_status_total = Counter(
            "video_commerce_content_modality_status_total",
            "Per-modality content extraction outcomes",
            ["modality", "status"],
            registry=self.registry,
        )
        self.content_zero_norm_embeddings_total = Counter(
            "video_commerce_content_zero_norm_embeddings_total",
            "Content visual embeddings with (near) zero L2 norm",
            registry=self.registry,
        )
        self.content_feature_rehydrations_total = Counter(
            "video_commerce_content_feature_rehydrations_total",
            "Serving-path Redis content-feature misses resolved from Postgres "
            "(rehydrated, not_found, negative_cached, invalid, error, shed)",
            ["outcome"],
            registry=self.registry,
        )
        self.content_multimodal_context_rebuilds_total = Counter(
            "video_commerce_content_multimodal_context_rebuilds_total",
            "Serving-view cfmm multimodal contexts rebuilt from the content "
            "artifact on a miss (rebuilt, empty, error, negative_cached, shed)",
            ["outcome"],
            registry=self.registry,
        )
        self.content_task_publisher_errors_total = Counter(
            "video_commerce_content_task_publisher_errors_total",
            "Content task publisher loop iterations that raised, by stage",
            ["stage"],
            registry=self.registry,
        )
        self.pit_export_rows = Gauge(
            "pit_export_rows",
            "Rows in the latest PIT Parquet export",
            registry=self.registry,
            multiprocess_mode="mostrecent",
        )
        self.pit_manifest_validation_failures_total = Counter(
            "pit_manifest_validation_failures_total",
            "Fail-closed PIT manifest or shard validation failures",
            ["reason"],
            registry=self.registry,
        )
        self.pit_online_offline_parity_ratio = Gauge(
            "pit_online_offline_parity_ratio",
            "Finalized online/offline feature bundle parity ratio",
            registry=self.registry,
            multiprocess_mode="mostrecent",
        )
        self.pit_leakage_rows = Gauge(
            "pit_leakage_rows",
            "Rows violating PIT event-time or availability constraints",
            registry=self.registry,
            multiprocess_mode="mostrecent",
        )
        self.pit_assembler_vector_parity_ratio = Gauge(
            "pit_assembler_vector_parity_ratio",
            "Exact shared-assembler vector parity for identical bundles",
            registry=self.registry,
            multiprocess_mode="mostrecent",
        )
        self.pit_label_reconciliation_ratio = Gauge(
            "pit_label_reconciliation_ratio",
            "Typed labels reconciled with finalized attribution facts",
            registry=self.registry,
            multiprocess_mode="mostrecent",
        )
        self.pit_current_state_calls = Gauge(
            "pit_current_state_calls",
            "Forbidden current Redis/catalog calls observed during PIT training",
            registry=self.registry,
            multiprocess_mode="mostrecent",
        )
        self.pit_invalid_feature_or_label_rows = Gauge(
            "pit_invalid_feature_or_label_rows",
            "PIT rows containing invalid feature or label tensors",
            registry=self.registry,
            multiprocess_mode="mostrecent",
        )
        self.pit_value_mask_coverage_ratio = Gauge(
            "pit_value_mask_coverage_ratio",
            "Purchase rows containing an actual attributed business value",
            registry=self.registry,
            multiprocess_mode="mostrecent",
        )
        self.pit_stream_validation_seconds = Histogram(
            "pit_stream_validation_seconds",
            "Time spent validating and staging one immutable PIT generation",
            ["kind"],
            registry=self.registry,
        )
        self.pit_stream_rows_per_second = Gauge(
            "pit_stream_rows_per_second",
            "Verified PIT rows processed per second",
            ["kind"],
            registry=self.registry,
            multiprocess_mode="mostrecent",
        )
        self.pit_stream_staging_bytes = Gauge(
            "pit_stream_staging_bytes",
            "Bytes occupied by the active verified PIT generation",
            ["kind"],
            registry=self.registry,
            multiprocess_mode="mostrecent",
        )
        self.pit_stream_batch_rows = Histogram(
            "pit_stream_batch_rows",
            "Rows emitted in one group-preserving PIT batch",
            ["kind"],
            registry=self.registry,
        )
        self.pit_stream_largest_group_rows = Gauge(
            "pit_stream_largest_group_rows",
            "Largest verified PIT group in rows",
            ["kind"],
            registry=self.registry,
            multiprocess_mode="mostrecent",
        )
        self.pit_stream_peak_rss_bytes = Gauge(
            "pit_stream_peak_rss_bytes",
            "Peak resident bytes observed during PIT validation or training",
            ["kind"],
            registry=self.registry,
            multiprocess_mode="max",
        )
        self.pit_stream_content_cache_total = Counter(
            "pit_stream_content_cache_total",
            "Bounded content artifact cache outcomes",
            ["result"],
            registry=self.registry,
        )
        self.pit_stream_failures_total = Counter(
            "pit_stream_failures_total",
            "PIT stream validation, capacity, and cleanup failures",
            ["reason"],
            registry=self.registry,
        )
        self.din_sequence_coverage_ratio = Gauge(
            "din_sequence_coverage_ratio",
            "Training rows containing at least one DIN event",
            registry=self.registry,
            multiprocess_mode="mostrecent",
        )
        self.din_embedding_coverage_ratio = Gauge(
            "din_embedding_coverage_ratio",
            "DIN sequence item references found in the frozen sidecar",
            registry=self.registry,
            multiprocess_mode="mostrecent",
        )
        self.din_unknown_item_ratio = Gauge(
            "din_unknown_item_ratio",
            "DIN candidate and history item references missing from the sidecar",
            registry=self.registry,
            multiprocess_mode="mostrecent",
        )
        self.din_attention_entropy = Gauge(
            "din_attention_entropy",
            "Mean masked DIN attention entropy from the latest training pass",
            registry=self.registry,
            multiprocess_mode="mostrecent",
        )
        self.pit_orchestrator_runs_total = Counter(
            "pit_orchestrator_runs_total",
            "Daily PIT orchestration outcomes",
            ["status"],
            registry=self.registry,
        )
        self.pit_orchestrator_last_success_timestamp = Gauge(
            "pit_orchestrator_last_success_timestamp",
            "Unix timestamp of the latest completed PIT orchestration run",
            registry=self.registry,
            multiprocess_mode="max",
        )
        self.pit_orchestrator_start_timestamp = Gauge(
            "pit_orchestrator_start_timestamp",
            "Unix timestamp when this PIT orchestrator process started",
            registry=self.registry,
            multiprocess_mode="max",
        )
        self.pit_orchestrator_start_timestamp.set(time.time())
        self.pit_orchestrator_run_in_progress = Gauge(
            "pit_orchestrator_run_in_progress",
            "Whether a PIT run currently holds the orchestration lease",
            registry=self.registry,
            multiprocess_mode="livemax",
        )
        self.pit_orchestrator_lease_expired = Gauge(
            "pit_orchestrator_lease_expired",
            "Whether a durable PIT run has an expired active lease",
            registry=self.registry,
            multiprocess_mode="mostrecent",
        )
        self.pit_orchestrator_waiting_for_rows = Gauge(
            "pit_orchestrator_waiting_for_rows",
            "Whether the PIT orchestrator is waiting for eligible observations",
            registry=self.registry,
            multiprocess_mode="mostrecent",
        )
        self.pit_orchestrator_waiting_for_materializer_age_seconds = Gauge(
            "pit_orchestrator_waiting_for_materializer_age_seconds",
            "Seconds since the cutoff of the oldest PIT run parked in waiting_for_materializer (0 when none)",
            registry=self.registry,
            multiprocess_mode="mostrecent",
        )
        self.pit_trainer_waiting_for_manifest = Gauge(
            "pit_trainer_waiting_for_manifest",
            "Whether the PIT trainer is waiting for the first complete manifest",
            registry=self.registry,
            multiprocess_mode="mostrecent",
        )
        self.pit_training_duplicate_manifest_skips_total = Counter(
            "pit_training_duplicate_manifest_skips_total",
            "Completed PIT manifests skipped because they were already trained",
            registry=self.registry,
        )
        self.ranking_untrained_fallback_total = Counter(
            "ranking_untrained_fallback_total",
            "Ranking requests served by combined-score fallback before a valid artifact",
            registry=self.registry,
        )
        self.ranking_value_label_rejections_total = Counter(
            "ranking_value_label_rejections_total",
            "Purchase value labels masked by the gross revenue contract",
            ["reason"],
            registry=self.registry,
        )
        self.model_release_evaluations_total = Counter(
            "model_release_evaluations_total",
            "Offline ranking release quality-gate decisions",
            ["decision"],
            registry=self.registry,
        )
        self.model_release_active_generation = Gauge(
            "model_release_active_generation",
            "Active ranking release pointer generation observed by this process",
            registry=self.registry,
            multiprocess_mode="max",
        )
        self.model_release_registered_backlog = Gauge(
            "model_release_registered_backlog",
            "Ranking releases still waiting for a conclusive quality evaluation",
            registry=self.registry,
            multiprocess_mode="mostrecent",
        )
        self.model_release_staging_age_seconds = Gauge(
            "model_release_staging_age_seconds",
            "Age of the oldest ranking release still in staging",
            registry=self.registry,
            multiprocess_mode="mostrecent",
        )
        self.model_release_runner_generation_mismatch = Gauge(
            "model_release_runner_generation_mismatch",
            "Whether desired and locally observed ranking generations differ",
            registry=self.registry,
            multiprocess_mode="livemax",
        )
        self.model_release_transition_failures_total = Counter(
            "model_release_transition_failures_total",
            "Ranking release activation or rollback failures",
            ["operation"],
            registry=self.registry,
        )
        self.model_artifact_activation_seconds = Histogram(
            "model_artifact_activation_seconds",
            "Time spent installing, validating, and activating a model generation",
            ["model_name", "status"],
            registry=self.registry,
        )
        self.model_artifact_activation_failures_total = Counter(
            "model_artifact_activation_failures_total",
            "Model artifact generation activation failures",
            ["model_name", "reason"],
            registry=self.registry,
        )
        self.model_artifact_local_generation_count = Gauge(
            "model_artifact_local_generation_count",
            "Verified local artifact generations",
            ["model_name"],
            registry=self.registry,
            multiprocess_mode="mostrecent",
        )
        self.model_artifact_local_generation_bytes = Gauge(
            "model_artifact_local_generation_bytes",
            "Bytes occupied by verified local artifact generations",
            ["model_name"],
            registry=self.registry,
            multiprocess_mode="mostrecent",
        )
        self.model_artifact_generation_cleanup_failures_total = Counter(
            "model_artifact_generation_cleanup_failures_total",
            "Failures while pruning unreferenced local generations",
            ["model_name"],
            registry=self.registry,
        )
        self.iceberg_maintenance_runs_total = Counter(
            "iceberg_maintenance_runs_total",
            "Iceberg maintenance runs by table, mode, and result",
            ["table", "mode", "status"],
            registry=self.registry,
        )
        self.iceberg_maintenance_candidates = Gauge(
            "iceberg_maintenance_candidates",
            "Planned Iceberg maintenance candidates",
            ["table", "kind"],
            registry=self.registry,
            multiprocess_mode="mostrecent",
        )
        self.iceberg_maintenance_failed_runs = Gauge(
            "iceberg_maintenance_failed_runs",
            "Failed Iceberg maintenance runs during the operational lookback",
            ["table"],
            registry=self.registry,
            multiprocess_mode="mostrecent",
        )
        self.retrieval_release_active_generation = Gauge(
            "retrieval_release_active_generation",
            "Active Two-Tower retrieval release pointer generation",
            registry=self.registry,
            multiprocess_mode="max",
        )
        self.retrieval_release_registered_backlog = Gauge(
            "retrieval_release_registered_backlog",
            "Two-Tower releases waiting for a conclusive quality evaluation",
            registry=self.registry,
            multiprocess_mode="mostrecent",
        )
        self.retrieval_release_staging_age_seconds = Gauge(
            "retrieval_release_staging_age_seconds",
            "Age of the oldest Two-Tower release still in staging",
            registry=self.registry,
            multiprocess_mode="mostrecent",
        )
        self._process = psutil.Process()
        self._precreate_alerted_series()

    # Label values that alert rules select with increase()/rate(). A labelled
    # counter series only appears with its first event, and increase() needs a
    # prior sample, so that first event would never alert. tests/
    # test_alert_metric_contract.py keeps this table in step with the rules.
    ALERTED_LABEL_VALUES: Dict[str, tuple] = {
        "rate_limiter_errors_total": tuple(
            {"reason": reason} for reason in ("timeout", "error", "cooldown")
        ),
        "content_task_publish_retries_total": ({"reason": "missing_object"},),
        "content_processing_events_total": ({"outcome": "lease_lost"},),
        "ranking_coordinator_client_errors_total": ({"reason": "timeout"},),
        "recommendation_impression_events_total": tuple(
            {"stage": "served", "status": status}
            for status in ("inserted", "duplicate", "unavailable", "timeout")
        ),
        "recommendation_outbox_terminal_total": tuple(
            {"reason": reason}
            for reason in (
                "message_too_large",
                "publish_failed",
                "non_retryable",
                "max_attempts",
                "not_exposed",
            )
        ),
        "catalog_outbox_terminal_total": tuple(
            {"reason": reason}
            for reason in (
                "message_too_large",
                "publish_failed",
                "non_retryable",
                "max_attempts",
            )
        ),
        "content_processing_redrives_total": ({"outcome": "exhausted"},),
        "ranking_runtime_auth_total": tuple(
            {"role": role, "result": result}
            for role in ("coordinator", "runner")
            for result in (
                "unauthenticated",
                "rejected",
                "invalid_mac",
                "expired",
                "replayed",
                "malformed",
                "unsupported_version",
                "wrong_role",
                "unconfigured",
            )
        ),
    }

    def _precreate_alerted_series(self) -> None:
        for attribute, label_sets in self.ALERTED_LABEL_VALUES.items():
            metric = getattr(self, attribute)
            for labels in label_sets:
                metric.labels(**labels)

    def observe_model_artifact_activation(
        self, *, model_name: str, status: str, duration_seconds: float
    ) -> None:
        self.model_artifact_activation_seconds.labels(
            model_name=model_name, status=status
        ).observe(max(0.0, float(duration_seconds)))

    def record_model_artifact_activation_failure(
        self, *, model_name: str, reason: str
    ) -> None:
        self.model_artifact_activation_failures_total.labels(
            model_name=model_name, reason=reason
        ).inc()

    def update_model_artifact_generations(
        self, *, model_name: str, count: int, size_bytes: int
    ) -> None:
        self.model_artifact_local_generation_count.labels(model_name=model_name).set(
            count
        )
        self.model_artifact_local_generation_bytes.labels(model_name=model_name).set(
            size_bytes
        )

    def record_iceberg_maintenance(
        self, *, table: str, mode: str, status: str, snapshots: int, orphan_files: int
    ) -> None:
        self.iceberg_maintenance_runs_total.labels(
            table=table, mode=mode, status=status
        ).inc()
        self.iceberg_maintenance_candidates.labels(table=table, kind="snapshots").set(
            snapshots
        )
        self.iceberg_maintenance_candidates.labels(
            table=table, kind="orphan_files"
        ).set(orphan_files)

    def record_request(
        self, method: str, path: str, status_code: int, duration: float
    ) -> None:
        status = str(status_code)
        self.http_requests_total.labels(method=method, path=path, status=status).inc()
        self.http_request_duration_seconds.labels(method=method, path=path).observe(
            duration
        )
        if self.multiprocess_dir:
            # Each scrape lands on an arbitrary worker (uvicorn's 5s keep-alive
            # is shorter than the scrape interval), so a gauge refreshed only at
            # scrape time is stale in the others. Refresh this worker's own
            # CPU/RSS from the request path to keep the livesum current.
            now = time.monotonic()
            if now - self._process_metrics_refreshed_at >= (
                self._PROCESS_METRICS_REFRESH_SECONDS
            ):
                self._process_metrics_refreshed_at = now
                self.refresh_process_metrics()

    def refresh_process_metrics(self) -> None:
        self.process_cpu_percent.set(self._process.cpu_percent())
        self.process_resident_memory_bytes.set(self._process.memory_info().rss)

    def record_exception(self, method: str, path: str, exception_type: str) -> None:
        self.http_request_exceptions_total.labels(
            method=method,
            path=path,
            exception_type=exception_type,
        ).inc()

    def record_database_query(
        self, operation: str, duration: float, status: str = "success"
    ) -> None:
        self.database_queries_total.labels(operation=operation, status=status).inc()
        self.database_query_duration_seconds.labels(
            operation=operation,
            status=status,
        ).observe(duration)

    def update_database_pool_metrics(self, system_store) -> None:
        engine = getattr(system_store, "engine", None)
        if engine is None:
            return
        pool = getattr(engine.sync_engine, "pool", None)
        if pool is None:
            return
        for state, getter in {
            "checked_out": getattr(pool, "checkedout", None),
            "checked_in": getattr(pool, "checkedin", None),
            "overflow": getattr(pool, "overflow", None),
            "size": getattr(pool, "size", None),
        }.items():
            if callable(getter):
                self.database_pool_connections.labels(state=state).set(getter())

    def record_kafka_produce(self, topic: str, status: str) -> None:
        self.kafka_messages_produced_total.labels(topic=topic, status=status).inc()

    def record_kafka_consume(
        self, topic: str, group_id: str, status: str, duration: float
    ) -> None:
        self.kafka_messages_consumed_total.labels(
            topic=topic,
            group_id=group_id,
            status=status,
        ).inc()
        self.kafka_message_processing_seconds.labels(
            topic=topic,
            group_id=group_id,
        ).observe(duration)

    def record_kafka_retry(self, topic: str, group_id: str) -> None:
        self.kafka_message_retries_total.labels(topic=topic, group_id=group_id).inc()

    def record_kafka_dead_letter(
        self, source_topic: str, dead_letter_topic: str
    ) -> None:
        self.kafka_dead_letter_messages_total.labels(
            source_topic=source_topic,
            dead_letter_topic=dead_letter_topic,
        ).inc()

    def record_worker_message(
        self, service: str, topic: str, status: str, duration: float
    ) -> None:
        self.worker_messages_processed_total.labels(
            service=service,
            topic=topic,
            status=status,
        ).inc()
        self.worker_message_processing_seconds.labels(
            service=service, topic=topic
        ).observe(duration)

    def record_asr_transcription(self, status: str, duration: float = 0.0) -> None:
        self.asr_transcriptions_total.labels(status=status).inc()
        self.asr_transcription_duration_seconds.labels(status=status).observe(duration)

    def record_asr_alignment(
        self, status: str, duration: float, segment_count: int
    ) -> None:
        self.asr_alignment_total.labels(status=status).inc()
        self.asr_alignment_duration_seconds.labels(status=status).observe(
            max(0.0, float(duration))
        )
        self.asr_segment_count.observe(max(0, int(segment_count)))

    def record_trimodal_payload_bytes(self, byte_count: int) -> None:
        self.ranking_trimodal_packed_payload_bytes.observe(max(0, int(byte_count)))

    def record_trimodal_context_skipped(self, reason: str) -> None:
        self.ranking_trimodal_context_skipped_total.labels(reason=str(reason)).inc()

    def record_trimodal_presence(self, modality: str, present: bool) -> None:
        self.ranking_trimodal_presence_total.labels(
            modality=str(modality), present=str(bool(present)).lower()
        ).inc()

    def record_trimodal_gate(self, modality: str, value: float) -> None:
        self.ranking_trimodal_gate.labels(modality=str(modality)).observe(
            max(0.0, min(1.0, float(value)))
        )

    def record_known_user_features_missing(self) -> None:
        self.user_features_missing_known_user_total.inc()

    def record_candidate_sidecar_miss(self) -> None:
        self.ranking_candidate_sidecar_miss_total.inc()

    def record_trimodal_inference(self, duration_seconds: float) -> None:
        self.ranking_trimodal_inference_seconds.observe(
            max(0.0, float(duration_seconds))
        )

    def update_worker_heartbeat(self, service: str, instance_id: str) -> None:
        self.worker_heartbeat_timestamp_seconds.labels(
            service=service,
            instance_id=instance_id,
        ).set(time.time())

    def record_training_run(self, trigger: str, status: str, duration: float) -> None:
        self.worker_training_runs_total.labels(trigger=trigger, status=status).inc()
        self.worker_training_duration_seconds.labels(trigger=trigger).observe(duration)

    def record_ranking_value_label_rejections(self, counts) -> None:
        for reason, count in counts.items():
            self.ranking_value_label_rejections_total.labels(reason=reason).inc(
                max(0, int(count))
            )

    def record_catalog_outbox_terminal(self, reason: str) -> None:
        self.catalog_outbox_terminal_total.labels(reason=reason).inc()

    def update_catalog_outbox(self, *, pending: int, oldest_age_seconds: float) -> None:
        self.catalog_outbox_pending.set(max(0, int(pending)))
        self.catalog_outbox_oldest_age_seconds.set(max(0.0, float(oldest_age_seconds)))

    def update_content_task_outbox(
        self, *, pending: int, oldest_age_seconds: float
    ) -> None:
        self.content_task_outbox_pending.set(max(0, int(pending)))
        self.content_task_outbox_oldest_age_seconds.set(
            max(0.0, float(oldest_age_seconds))
        )

    def record_content_task_publish_retry(self, reason: str) -> None:
        self.content_task_publish_retries_total.labels(reason=str(reason)).inc()

    def record_content_queue_wait(self, priority: Any, seconds: float) -> None:
        self.content_queue_wait_seconds.labels(
            priority=normalize_content_priority(priority)
        ).observe(max(0.0, float(seconds)))

    def update_content_oldest_queued(self, ages: Dict[str, float]) -> None:
        for priority in CONTENT_PRIORITIES:
            self.content_oldest_queued_seconds.labels(priority=priority).set(
                max(0.0, float(ages.get(priority, 0.0)))
            )

    def update_content_orphans(
        self, *, orphan_objects: int, deleted_objects: int
    ) -> None:
        self.content_orphan_objects.set(max(0, int(orphan_objects)))
        if deleted_objects > 0:
            self.content_orphan_objects_deleted_total.inc(int(deleted_objects))

    def record_content_processing(self, outcome: str) -> None:
        self.content_processing_events_total.labels(outcome=str(outcome)).inc()

    def record_content_feature_rehydration(self, outcome: str) -> None:
        self.content_feature_rehydrations_total.labels(outcome=str(outcome)).inc()

    def record_content_multimodal_context_rebuild(self, outcome: str) -> None:
        self.content_multimodal_context_rebuilds_total.labels(
            outcome=str(outcome)
        ).inc()

    def record_content_processing_redrives(self, outcome: str, count: int = 1) -> None:
        if int(count) > 0:
            self.content_processing_redrives_total.labels(outcome=str(outcome)).inc(
                int(count)
            )

    def record_content_modality_status(self, modality: str, status: str) -> None:
        self.content_modality_status_total.labels(
            modality=str(modality), status=str(status)
        ).inc()

    def record_content_zero_norm_embedding(self) -> None:
        self.content_zero_norm_embeddings_total.inc()

    def record_content_task_publisher_error(self, stage: str) -> None:
        self.content_task_publisher_errors_total.labels(stage=str(stage)).inc()

    def record_pit_manifest_validation_failure(self, reason: str) -> None:
        self.pit_manifest_validation_failures_total.labels(reason=reason).inc()

    def record_pit_orchestrator_run(self, status: str) -> None:
        normalized = str(status or "unknown")
        self.pit_orchestrator_runs_total.labels(status=normalized).inc()
        if normalized == "completed":
            self.pit_orchestrator_last_success_timestamp.set(time.time())

    def set_pit_orchestrator_waiting_for_rows(self, waiting: bool) -> None:
        self.pit_orchestrator_waiting_for_rows.set(1 if waiting else 0)

    def set_pit_orchestrator_run_in_progress(self, running: bool) -> None:
        self.pit_orchestrator_run_in_progress.set(1 if running else 0)

    def update_pit_durable_state(
        self,
        *,
        last_success_timestamp: float,
        waiting_for_rows: bool,
        run_in_progress: bool,
        lease_expired: bool,
        waiting_for_materializer_age_seconds: float = 0.0,
    ) -> None:
        self.pit_orchestrator_last_success_timestamp.set(
            max(0.0, float(last_success_timestamp))
        )
        self.pit_orchestrator_waiting_for_rows.set(1 if waiting_for_rows else 0)
        self.pit_orchestrator_run_in_progress.set(1 if run_in_progress else 0)
        self.pit_orchestrator_lease_expired.set(1 if lease_expired else 0)
        self.pit_orchestrator_waiting_for_materializer_age_seconds.set(
            max(0.0, float(waiting_for_materializer_age_seconds))
        )

    def set_pit_trainer_waiting_for_manifest(self, waiting: bool) -> None:
        self.pit_trainer_waiting_for_manifest.set(1 if waiting else 0)

    def record_pit_duplicate_manifest_skip(self) -> None:
        self.pit_training_duplicate_manifest_skips_total.inc()

    def record_ranking_untrained_fallback(self) -> None:
        self.ranking_untrained_fallback_total.inc()

    def record_model_release_evaluation(self, decision: str) -> None:
        self.model_release_evaluations_total.labels(decision=str(decision)).inc()

    def update_model_release_generation(
        self, *, desired: int | None, observed: int | None
    ) -> None:
        if observed is not None:
            self.model_release_active_generation.set(max(0, int(observed)))
        mismatch = desired is not None and observed is not None and desired != observed
        self.model_release_runner_generation_mismatch.set(1 if mismatch else 0)

    def update_model_release_durable_state(
        self,
        *,
        registered_backlog: int,
        staging_age_seconds: float,
        active_generation: int,
    ) -> None:
        self.model_release_registered_backlog.set(max(0, int(registered_backlog)))
        self.model_release_staging_age_seconds.set(max(0.0, float(staging_age_seconds)))
        self.model_release_active_generation.set(max(0, int(active_generation)))

    def record_model_release_transition_failure(self, operation: str) -> None:
        self.model_release_transition_failures_total.labels(
            operation=str(operation)
        ).inc()

    def update_retrieval_release_durable_state(
        self,
        *,
        registered_backlog: int,
        staging_age_seconds: float,
        active_generation: int,
    ) -> None:
        self.retrieval_release_registered_backlog.set(max(0, int(registered_backlog)))
        self.retrieval_release_staging_age_seconds.set(
            max(0.0, float(staging_age_seconds))
        )
        self.retrieval_release_active_generation.set(max(0, int(active_generation)))

    def update_typed_pit_training_metrics(
        self,
        *,
        value_mask_coverage: float,
        assembler_parity_ratio: Optional[float] = None,
        label_reconciliation_ratio: Optional[float] = None,
        current_state_calls: Optional[int] = None,
        invalid_rows: Optional[int] = None,
    ) -> None:
        """Set only measured values; an unmeasured gauge stays absent, not green."""
        if assembler_parity_ratio is not None:
            self.pit_assembler_vector_parity_ratio.set(
                max(0.0, min(1.0, float(assembler_parity_ratio)))
            )
        if label_reconciliation_ratio is not None:
            self.pit_label_reconciliation_ratio.set(
                max(0.0, min(1.0, float(label_reconciliation_ratio)))
            )
        if current_state_calls is not None:
            self.pit_current_state_calls.set(max(0, int(current_state_calls)))
        if invalid_rows is not None:
            self.pit_invalid_feature_or_label_rows.set(max(0, int(invalid_rows)))
        self.pit_value_mask_coverage_ratio.set(
            max(0.0, min(1.0, float(value_mask_coverage)))
        )

    def observe_pit_stream_validation(
        self,
        *,
        kind: str,
        duration_seconds: float,
        rows: int,
        staging_bytes: int,
        largest_group_rows: int,
        peak_rss_bytes: int,
    ) -> None:
        normalized = str(kind)
        duration = max(0.0, float(duration_seconds))
        self.pit_stream_validation_seconds.labels(kind=normalized).observe(duration)
        self.pit_stream_rows_per_second.labels(kind=normalized).set(
            max(0, int(rows)) / max(duration, 1e-9)
        )
        self.pit_stream_staging_bytes.labels(kind=normalized).set(
            max(0, int(staging_bytes))
        )
        self.pit_stream_largest_group_rows.labels(kind=normalized).set(
            max(0, int(largest_group_rows))
        )
        self.pit_stream_peak_rss_bytes.labels(kind=normalized).set(
            max(0, int(peak_rss_bytes))
        )

    def observe_pit_stream_batch(self, kind: str, rows: int) -> None:
        self.pit_stream_batch_rows.labels(kind=str(kind)).observe(max(0, int(rows)))

    def record_pit_stream_cache(self, result: str) -> None:
        self.pit_stream_content_cache_total.labels(result=str(result)).inc()

    def record_pit_stream_failure(self, reason: str) -> None:
        self.pit_stream_failures_total.labels(reason=str(reason)).inc()

    def update_din_training_metrics(
        self,
        *,
        sequence_coverage: float,
        embedding_coverage: float,
        unknown_item_rate: float,
        attention_entropy: float,
    ) -> None:
        self.din_sequence_coverage_ratio.set(max(0.0, min(1.0, sequence_coverage)))
        self.din_embedding_coverage_ratio.set(max(0.0, min(1.0, embedding_coverage)))
        self.din_unknown_item_ratio.set(max(0.0, min(1.0, unknown_item_rate)))
        self.din_attention_entropy.set(max(0.0, float(attention_entropy)))

    def record_recommendation(
        self,
        *,
        result: str,
        cache_hit: bool,
        serving_path: str,
        candidate_count: int = 0,
        ranked_count: int = 0,
    ) -> None:
        self.recommendation_requests_total.labels(
            result=result,
            cache_hit=str(bool(cache_hit)).lower(),
            serving_path=serving_path,
        ).inc()
        self.recommendation_candidates.labels(stage="retrieved").observe(
            candidate_count
        )
        self.recommendation_candidates.labels(stage="ranked").observe(ranked_count)

    def set_ranking_queue_depth(self, depth: int) -> None:
        self.ranking_batch_queue_depth.set(max(0, int(depth)))

    def set_ranking_effective_runner_capacity(self, capacity: int) -> None:
        self.ranking_effective_runner_capacity.set(max(0, int(capacity)))

    def set_ranking_healthy_runners(self, count: int) -> None:
        self.ranking_healthy_runners.set(max(0, int(count)))

    def set_ranking_draining_runners(self, count: int) -> None:
        self.ranking_draining_runners.set(max(0, int(count)))

    def record_ranking_admission_rejection(self, reason: str) -> None:
        self.ranking_admission_rejections_total.labels(reason=str(reason)).inc()

    def record_ranking_batch(
        self,
        *,
        request_count: int,
        candidate_count: int,
        queue_wait_seconds: float,
        path: str,
        max_batch_requests: int | None = None,
        target_batch_requests: int | None = None,
    ) -> None:
        self.ranking_batch_size.labels(path=path).observe(max(0, int(request_count)))
        self.ranking_batch_candidates.labels(path=path).observe(
            max(0, int(candidate_count))
        )
        self.ranking_batch_queue_wait_seconds.labels(path=path).observe(
            max(0.0, float(queue_wait_seconds))
        )
        if max_batch_requests:
            fill_ratio = max(0.0, min(1.0, float(request_count) / max_batch_requests))
            self.ranking_batch_fill_ratio.labels(path=path).observe(fill_ratio)
        if target_batch_requests:
            target_fill_ratio = max(
                0.0, min(2.0, float(request_count) / target_batch_requests)
            )
            self.ranking_batch_target_fill_ratio.labels(path=path).observe(
                target_fill_ratio
            )

    def record_ranking_batch_stage(
        self,
        *,
        path: str,
        stage: str,
        duration_seconds: float,
    ) -> None:
        self.ranking_batch_stage_seconds.labels(path=path, stage=stage).observe(
            max(0.0, float(duration_seconds))
        )

    def inc_ranking_active_batches(self) -> None:
        self.ranking_active_batches.inc()

    def dec_ranking_active_batches(self) -> None:
        self.ranking_active_batches.dec()

    def record_ranking_cancelled(self, reason: str) -> None:
        self.ranking_cancelled_total.labels(reason=reason).inc()

    def record_ranking_direct(self, reason: str) -> None:
        self.ranking_direct_total.labels(reason=reason).inc()

    def set_ranking_runner_queue_depth(self, depth: int) -> None:
        self.ranking_runner_queue_depth.set(max(0, int(depth)))

    def record_ranking_runner_batch(self, status: str) -> None:
        self.ranking_runner_batches_total.labels(status=status).inc()

    def set_ranking_runner_endpoint_inflight(
        self, endpoint: str, inflight_batches: int
    ) -> None:
        self.ranking_runner_endpoint_inflight.labels(endpoint=endpoint).set(
            max(0, int(inflight_batches))
        )

    def set_ranking_runner_endpoint_available_connections(
        self, endpoint: str, available_connections: int
    ) -> None:
        self.ranking_runner_endpoint_available_connections.labels(
            endpoint=endpoint
        ).set(max(0, int(available_connections)))

    def record_ranking_runtime_auth(self, role: str, result: str) -> None:
        self.ranking_runtime_auth_total.labels(role=role, result=result).inc()

    def record_ranking_runner_endpoint_event(self, endpoint: str, event: str) -> None:
        self.ranking_runner_endpoint_events_total.labels(
            endpoint=endpoint, event=event
        ).inc()

    def set_ranking_runner_endpoint_state(self, endpoint: str, state: str) -> None:
        states = ("active", "draining", "failed", "overloaded")
        for candidate in states:
            self.ranking_runner_endpoint_state.labels(
                endpoint=endpoint, state=candidate
            ).set(1 if candidate == state else 0)

    def set_ranking_runner_endpoint_missing_refreshes(
        self, endpoint: str, missing_refreshes: int
    ) -> None:
        self.ranking_runner_endpoint_missing_refreshes.labels(endpoint=endpoint).set(
            max(0, int(missing_refreshes))
        )

    def record_ranking_runner_endpoint_removed(
        self, endpoint: str, reason: str
    ) -> None:
        self.ranking_runner_endpoint_removed_total.labels(
            endpoint=endpoint, reason=reason
        ).inc()

    def record_ranking_runner_late_write(self, exception_type: str) -> None:
        self.ranking_runner_late_writes_total.labels(
            exception_type=exception_type
        ).inc()

    def record_ranking_wait_for_runner_slot(self, duration_seconds: float) -> None:
        self.ranking_wait_for_runner_slot_seconds.observe(
            max(0.0, float(duration_seconds))
        )

    def observe_ranking_runner_payload_bytes(
        self,
        *,
        payload_version: str,
        size_bytes: int,
    ) -> None:
        self.ranking_runner_payload_bytes.labels(
            payload_version=str(payload_version)
        ).observe(max(0, int(size_bytes)))

    def record_ranking_coordinator_client_error(self, reason: str) -> None:
        self.ranking_coordinator_client_errors_total.labels(reason=reason).inc()

    def record_ranking_adapter_request(self, outcome: str) -> None:
        self.ranking_adapter_requests_total.labels(outcome=str(outcome)).inc()

    def record_ranking_adapter_stage(self, stage: str, duration_seconds: float) -> None:
        self.ranking_adapter_stage_seconds.labels(stage=str(stage)).observe(
            max(0.0, float(duration_seconds))
        )

    def set_ranking_adapter_inflight(self, count: int) -> None:
        self.ranking_adapter_inflight.set(max(0, int(count)))

    def set_ranking_triton_model_ready(self, ready: bool) -> None:
        self.ranking_triton_model_ready.set(1 if ready else 0)

    def record_rate_limiter_error(self, reason: str) -> None:
        self.rate_limiter_errors_total.labels(reason=reason).inc()

    _DEPENDENCY_STATUS_VALUES = {"healthy": 1.0, "degraded": 0.5}

    def set_dependency_status(self, service: str, dependency: str, status: str) -> None:
        self.dependency_status.labels(service=service, dependency=dependency).set(
            self._DEPENDENCY_STATUS_VALUES.get(str(status), 0.0)
        )

    def set_feature_pipeline_mode(self, mode: str) -> None:
        for candidate in ("python", "flink_shadow", "flink"):
            self.feature_pipeline_mode.labels(mode=candidate).set(
                1.0 if candidate == mode else 0.0
            )

    def inc_upstream_inflight(self, target: str) -> None:
        self.upstream_inflight.labels(target=target).inc()

    def dec_upstream_inflight(self, target: str) -> None:
        self.upstream_inflight.labels(target=target).dec()

    def record_upstream_request(self, target: str, status: str | int) -> None:
        self.upstream_requests_total.labels(target=target, status=str(status)).inc()

    def record_best_effort_task(self, task: str, status: str) -> None:
        self.best_effort_tasks_total.labels(task=task, status=status).inc()

    def set_best_effort_queue_depth(self, depth: int) -> None:
        self.best_effort_queue_depth.set(max(0, int(depth)))

    def record_interaction_ingest(self, action: str, status: str) -> None:
        self.interactions_ingested_total.labels(action=action, status=status).inc()

    def record_public_event_time(
        self,
        kind: str,
        *,
        client_time: float,
        server_received_at: float,
        clamped_bound: Optional[str] = None,
    ) -> None:
        self.public_event_clock_skew_seconds.labels(kind=kind).observe(
            float(client_time) - float(server_received_at)
        )
        if clamped_bound:
            self.public_event_time_clamped_total.labels(
                kind=kind, bound=clamped_bound
            ).inc()

    def record_recommendation_impression(self, stage: str, status: str) -> None:
        self.recommendation_impression_events_total.labels(
            stage=stage, status=status
        ).inc()

    def update_recommendation_impression_outbox_write_age(self, seconds: float) -> None:
        self.recommendation_impression_outbox_write_age_seconds.set(
            max(0.0, float(seconds))
        )

    def record_recommendation_impression_untracked(self, reason: str) -> None:
        self.recommendation_impression_untracked_total.labels(reason=reason).inc()

    def record_recommendation_outbox_terminal(self, reason: str) -> None:
        self.recommendation_outbox_terminal_total.labels(reason=reason).inc()

    def update_recommendation_outbox(
        self, *, pending: int, oldest_age_seconds: float
    ) -> None:
        self.recommendation_outbox_pending.set(max(0, int(pending)))
        self.recommendation_outbox_oldest_age_seconds.set(
            max(0.0, float(oldest_age_seconds))
        )

    def record_content_upload(self, priority: str, status: str) -> None:
        self.content_uploads_total.labels(priority=priority, status=status).inc()

    async def collect_runtime_metrics(
        self,
        feature_store=None,
        kafka_manager=None,
        system_store=None,
        worker_statuses: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> None:
        """Refresh gauges from the current process and backing services."""
        self.refresh_process_metrics()

        if feature_store and getattr(feature_store, "redis_client", None):
            await self._collect_redis_metrics("state", feature_store.redis_client)
            cache_client = getattr(feature_store, "cache_redis_client", None)
            if (
                cache_client is not None
                and cache_client is not feature_store.redis_client
            ):
                await self._collect_redis_metrics("cache", cache_client)

        if kafka_manager:
            producer_connected = 1 if kafka_manager.producer.is_connected else 0
            self.kafka_producer_connected.set(producer_connected)
            await self._collect_kafka_consumer_lag(kafka_manager)
        else:
            self.kafka_producer_connected.set(0)
            self.kafka_consumer_lag.labels(group_id="none").set(-1)

        if worker_statuses:
            for service_name, status in worker_statuses.items():
                self.worker_live_instances.labels(service=service_name).set(
                    status.get("live_instances", 0)
                )
                self.worker_status.labels(service=service_name).set(
                    1 if status.get("status") == "healthy" else 0
                )

        if system_store:
            self.update_database_pool_metrics(system_store)
            loader = getattr(system_store, "get_iceberg_maintenance_metrics", None)
            if loader is not None:
                maintenance = await loader()
                for table, values in maintenance.items():
                    self.iceberg_maintenance_failed_runs.labels(table=table).set(
                        max(0, int(values.get("failed_runs", 0)))
                    )
                    self.iceberg_maintenance_candidates.labels(
                        table=table, kind="snapshots"
                    ).set(max(0, int(values.get("snapshot_candidates", 0))))
                    self.iceberg_maintenance_candidates.labels(
                        table=table, kind="orphan_files"
                    ).set(max(0, int(values.get("orphan_candidates", 0))))

    async def _collect_redis_metrics(self, role: str, redis_client) -> None:
        try:
            redis_info = await redis_client.info()
            self.redis_ops_per_sec.labels(role=role).set(
                redis_info.get("instantaneous_ops_per_sec", 0)
            )
            self.redis_connected_clients.labels(role=role).set(
                redis_info.get("connected_clients", 0)
            )
            self.redis_used_memory_bytes.labels(role=role).set(
                redis_info.get("used_memory", 0)
            )
            self.redis_maxmemory_bytes.labels(role=role).set(
                redis_info.get("maxmemory", 0)
            )
            self.redis_memory_fragmentation_ratio.labels(role=role).set(
                redis_info.get("mem_fragmentation_ratio", 0)
            )
        except Exception:
            pass

    async def _collect_kafka_consumer_lag(self, kafka_manager) -> None:
        if not kafka_manager._consumers:
            self.kafka_consumer_lag.labels(group_id="none").set(-1)
            return

        try:
            self.kafka_consumer_lag.remove("none")
        except KeyError:
            pass
        for group_id, consumer_client in kafka_manager._consumers.items():
            lag_value = -1
            try:
                consumer = consumer_client.consumer
                if consumer_client.is_connected and consumer is not None:
                    assignment = consumer.assignment()
                    if assignment:
                        end_offsets = await consumer.end_offsets(list(assignment))
                        lag_value = 0
                        for topic_partition in assignment:
                            current_position = await consumer.position(topic_partition)
                            lag_value += max(
                                end_offsets.get(topic_partition, 0) - current_position,
                                0,
                            )
                    else:
                        lag_value = 0
            except Exception:
                lag_value = -1

            self.kafka_consumer_lag.labels(group_id=group_id).set(lag_value)

    def prometheus_payload(self) -> bytes:
        if self.multiprocess_dir:
            if self._multiprocess_registry is None:
                registry = CollectorRegistry()
                multiprocess.MultiProcessCollector(
                    registry, path=self.multiprocess_dir
                )
                self._multiprocess_registry = registry
            return generate_latest(self._multiprocess_registry)
        return generate_latest(self.registry)

    def mark_process_dead(self, pid: Optional[int] = None) -> None:
        """Drop this worker's ``live*`` gauge files on clean shutdown.

        uvicorn has no child-exit hook, so a worker that crashes keeps its live
        gauges in the aggregate until the container restarts.
        """
        if not self.multiprocess_dir:
            return
        try:
            multiprocess.mark_process_dead(
                os.getpid() if pid is None else pid, path=self.multiprocess_dir
            )
        except OSError:
            logging.getLogger(__name__).warning(
                "prometheus_multiprocess_cleanup_failed", exc_info=True
            )

    @property
    def prometheus_content_type(self) -> str:
        return CONTENT_TYPE_LATEST

    def start_metrics_server(self, port: int, addr: str = "0.0.0.0") -> None:
        start_http_server(port, addr=addr, registry=self.registry)


def start_worker_metrics_server(
    observability: ObservabilityManager,
    monitoring_config,
    *,
    default_port: int,
) -> Optional[int]:
    """Start a standalone Prometheus endpoint for a non-HTTP worker."""
    if not getattr(monitoring_config, "enable_prometheus_metrics", True):
        return None
    configured_port = int(os.getenv("MONITORING_WORKER_METRICS_PORT", default_port))
    if configured_port <= 0:
        return None
    host = os.getenv(
        "MONITORING_WORKER_METRICS_HOST",
        getattr(monitoring_config, "worker_metrics_host", "0.0.0.0"),
    )
    observability.start_metrics_server(configured_port, addr=host)
    return configured_port
