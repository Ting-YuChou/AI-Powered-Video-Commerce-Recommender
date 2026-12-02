"""
Video Processor Worker
======================

Kafka consumer worker that processes video content uploaded by users.
Consumes messages from the video-processing-tasks topic (or, with priority
lanes, from its high, normal, and low topics, higher lanes first) and extracts
multi-modal features using CLIP, OCR, and audio analysis.

Usage:
    python -m video_commerce.services.content_worker.video_processor
"""

import asyncio
import logging
import signal
import sys
import os
from pathlib import Path
import socket
import time

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from typing import Dict, Any, Optional, List
from video_commerce.data_plane.kafka_client import (
    KafkaConsumerClient,
    KafkaManager,
    NonRetryableProcessingError,
    PriorityLaneConsumer,
    get_kafka_manager,
)
from video_commerce.common.config import (
    Config,
    KafkaConfig,
    content_handler_budget_errors,
)
from video_commerce.ml.content_processor import (
    ContentModalityError,
    ContentProcessor,
    InvalidVideoError,
    embedding_has_signal,
)
from video_commerce.ml.content_artifacts import (
    persist_content_features,
    publish_content_feature_artifact,
)
from video_commerce.ml.content_multimodal_cache import (
    cache_content_multimodal_context,
    uses_multimodal_context_cache,
)
from video_commerce.common.models import ContentFeatures
from video_commerce.data_plane.feature_store import FeatureStore
from video_commerce.data_plane.object_storage import ObjectStorage
from video_commerce.data_plane.system_store import SystemStore
from video_commerce.common.observability import (
    ObservabilityManager,
    configure_logging,
    start_worker_metrics_server,
)
from video_commerce.common.telemetry import configure_tracing

# Configure logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


class ContentPipelineMismatchError(NonRetryableProcessingError, ValueError):
    """The task targets a pipeline version this worker does not run."""


class ContentSourceMissingError(NonRetryableProcessingError, FileNotFoundError):
    """The uploaded source object no longer exists."""


class ContentInvalidVideoError(NonRetryableProcessingError, ValueError):
    """The uploaded source cannot be decoded into frames."""


def _is_missing_remote_object_error(exc: BaseException) -> bool:
    """True for an S3 404/NoSuchKey; never for local or model-file errors."""
    response = getattr(exc, "response", None) or {}
    if not isinstance(response, dict):
        return False
    status = (response.get("ResponseMetadata", {}) or {}).get("HTTPStatusCode")
    code = str((response.get("Error", {}) or {}).get("Code") or "")
    return status == 404 or code in {"404", "NoSuchKey", "NotFound"}


def create_content_task_consumer(
    kafka_config: KafkaConfig, observability=None
) -> KafkaConsumerClient:
    """The content task consumer: priority lanes when enabled, else one topic.

    Both use the same consumer group, so switching keeps the committed offsets
    of the normal topic, and a rolling update can mix the two.
    """
    group_id = f"{kafka_config.consumer_group_id}-video-processor"
    topics = kafka_config.video_processing_consumed_topics()
    if len(topics) > 1:
        return PriorityLaneConsumer(
            kafka_config,
            topics,
            group_id=group_id,
            observability=observability,
            starvation_limit=kafka_config.priority_starvation_limit,
        )
    return KafkaConsumerClient(
        kafka_config, group_id=group_id, observability=observability
    )


def classify_content_failure(exc: BaseException) -> BaseException:
    """Map failures retrying cannot fix onto NonRetryableProcessingError.

    The Kafka consumer sends non-retryable failures straight to the DLQ; all
    other failures (including ContentModalityError, I/O errors, and a local
    source file that is not visible yet) use the bounded retry path. A missing
    S3 object is mapped at the materialize call site, not here, so unrelated
    FileNotFoundErrors (model weights, temp files) stay retryable.
    """
    if isinstance(exc, NonRetryableProcessingError):
        return exc
    if isinstance(exc, InvalidVideoError):
        return ContentInvalidVideoError(str(exc))
    return exc


class VideoProcessorWorker:
    """
    Kafka worker for processing video content.

    Consumes video processing tasks from Kafka and extracts features
    using the ContentProcessor. Results are stored durably in Postgres/object
    storage and projected into the FeatureStore. The worker does not load the
    product vector index: content embeddings are consumed from the durable
    artifacts by recommendation and training.
    """

    # Stop retrying a failed renewal this long before the lease would expire.
    LEASE_RENEW_SAFETY_SECONDS = 5.0

    def __init__(self, config: Config):
        """Initialize the video processor worker."""
        self.config = config
        self.kafka_config = config.kafka_config

        # Initialize components
        self.content_processor: Optional[ContentProcessor] = None
        self.feature_store: Optional[FeatureStore] = None
        self.system_store: Optional[SystemStore] = None
        self.object_storage: Optional[ObjectStorage] = None
        self.consumer: Optional[KafkaConsumerClient] = None
        self.observability = ObservabilityManager()

        self.is_running = False
        self._shutdown_event = asyncio.Event()
        self._heartbeat_task: Optional[asyncio.Task] = None
        self.instance_id = f"content-worker-{socket.gethostname()}-{os.getpid()}"

        logger.info("VideoProcessorWorker initialized")

    async def initialize(self):
        """Initialize all components."""
        logger.info("Initializing video processor components...")
        configure_logging(self.config.monitoring_config)
        configure_tracing("content-worker", self.config.monitoring_config)
        metrics_port = start_worker_metrics_server(
            self.observability,
            self.config.monitoring_config,
            default_port=9101,
        )
        if metrics_port:
            logger.info(
                "content_worker_metrics_server_started", extra={"port": metrics_port}
            )

        # Initialize feature store (Redis)
        self.feature_store = FeatureStore(
            self.config.redis_config, self.config.cache_config
        )
        await self.feature_store.initialize()

        if self.config.database_config.enable:
            self.system_store = SystemStore(
                self.config.database_config,
                observability=self.observability,
            )
            await self.system_store.initialize()

        self.object_storage = ObjectStorage(self.config.object_storage_config)
        await self.object_storage.initialize()

        # Initialize content processor
        self.content_processor = ContentProcessor(self.config.model_config)
        await self.content_processor.load_models()

        # Initialize Kafka consumer
        self.consumer = create_content_task_consumer(
            self.kafka_config, observability=self.observability
        )
        topics = self.kafka_config.video_processing_consumed_topics()
        for topic in topics:
            self.consumer.register_handler(topic, self._handle_video_task)

        await self.consumer.start(topics)

        logger.info("Video processor components initialized successfully")

    async def _handle_video_task(
        self,
        topic: str,
        key: Optional[str],
        value: Dict[str, Any],
        headers: Optional[List[tuple]],
    ):
        """
        Handle a video processing task from Kafka.

        Args:
            topic: Source topic
            key: Message key (content_id)
            value: Task payload
            headers: Message headers
        """
        content_id = value.get("content_id")
        file_path = value.get("file_path")
        filename = value.get("filename")
        user_id = value.get("user_id")
        priority = value.get("priority", "normal")
        request_id = value.get("request_id")
        task_event_id = str(value.get("event_id") or f"legacy:{content_id}")
        configured_pipeline_version = str(
            getattr(
                getattr(self.config, "model_config", None),
                "content_pipeline_version",
                "temporal-multimodal-v3",
            )
        )
        pipeline_version = str(
            value.get("pipeline_version") or configured_pipeline_version
        )
        pipeline_mismatch = bool(
            value.get("pipeline_version")
            and pipeline_version != configured_pipeline_version
        )
        lease_seconds = int(
            getattr(
                getattr(self.config, "service_topology_config", None),
                "content_processing_lease_seconds",
                300,
            )
        )
        started_at = time.perf_counter()
        status = "success"

        logger.info(
            "Processing video task",
            extra={
                "content_id": content_id,
                "priority": priority,
                "content_filename": filename,
                "request_id": request_id,
            },
        )

        processing_path = file_path
        cleanup_processing_path = False
        lease_acquired = False
        lease_task: Optional[asyncio.Task] = None
        lease_lost = asyncio.Event()
        try:
            if pipeline_mismatch:
                raise ContentPipelineMismatchError(
                    f"content pipeline version mismatch: task={pipeline_version} "
                    f"worker={configured_pipeline_version}"
                )
            if self.system_store:
                claim = await self.system_store.claim_content_processing_run(
                    content_id=content_id,
                    pipeline_version=pipeline_version,
                    task_event_id=task_event_id,
                    worker_id=self.instance_id,
                    lease_seconds=lease_seconds,
                )
                if claim["outcome"] == "lease_held":
                    # Ack (commit the offset) instead of retrying: the holder is
                    # alive and renewing, and if it dies the publisher's reaper
                    # redrives the run once the lease expires.
                    self.observability.record_content_processing(
                        "duplicate_in_progress"
                    )
                    logger.info(
                        "content_processing_duplicate_in_progress",
                        extra={"content_id": content_id},
                    )
                    return
                if claim["outcome"] == "superseded":
                    self.observability.record_content_processing("superseded")
                    logger.info(
                        "content_processing_superseded",
                        extra={
                            "content_id": content_id,
                            "pipeline_version": pipeline_version,
                            "current_pipeline_version": claim.get(
                                "current_pipeline_version"
                            ),
                        },
                    )
                    return
                if claim["outcome"] == "completed":
                    durable = await self.system_store.get_content_feature_artifact(
                        content_id
                    )
                    if durable is None:
                        raise RuntimeError(
                            "completed content run is missing durable artifact"
                        )
                    await self._project_completed_features(
                        ContentFeatures.parse_obj(durable)
                    )
                    self.observability.record_content_processing("projection_repair")
                    return
                lease_acquired = True
                if claim.get("attempts") == 1:
                    self._record_queue_wait(priority, value)
                lease_task = asyncio.create_task(
                    self._renew_processing_lease(
                        content_id=content_id,
                        pipeline_version=pipeline_version,
                        lease_seconds=lease_seconds,
                        lease_lost=lease_lost,
                    ),
                    name=f"content-lease-{content_id}",
                )
            # Update status to processing
            await self.feature_store.update_content_status(content_id, "processing")
            if self.system_store and not lease_acquired:
                await self.system_store.update_content_job_status(
                    content_id,
                    "processing",
                    storage_path=file_path,
                    payload={
                        "request_id": request_id,
                        "filename": filename,
                    },
                )

            if self.object_storage:
                try:
                    (
                        processing_path,
                        cleanup_processing_path,
                    ) = await self.object_storage.materialize_for_processing(
                        file_path,
                        suggested_suffix=Path(filename or file_path).suffix,
                    )
                except Exception as exc:
                    if _is_missing_remote_object_error(exc):
                        raise ContentSourceMissingError(
                            f"Uploaded object is missing: {file_path}"
                        ) from exc
                    raise

            # A local source that is not visible (yet) is retried a bounded
            # number of times by the consumer, then dead-lettered.
            if not processing_path or not os.path.exists(processing_path):
                raise FileNotFoundError(
                    f"Uploaded file missing before processing: {file_path}"
                )

            # Extract features from video
            features = await self.content_processor.process_video(
                processing_path, content_id
            )

            if lease_lost.is_set():
                raise RuntimeError("content processing lease was lost")

            if self.system_store and lease_acquired:
                if not await self.system_store.assert_content_processing_lease(
                    content_id=content_id,
                    pipeline_version=pipeline_version,
                    worker_id=self.instance_id,
                ):
                    raise RuntimeError("content processing lease was lost")
                if self.object_storage is not None:
                    features = await publish_content_feature_artifact(
                        self.object_storage,
                        features,
                        artifact_format=self._content_artifact_format(),
                    )
                completed = await self.system_store.complete_content_processing_run(
                    content_id=content_id,
                    pipeline_version=pipeline_version,
                    worker_id=self.instance_id,
                    features=features.dict(),
                    schema_version=features.multimodal_schema_version,
                    artifact_uri=features.artifact_uri,
                    artifact_sha256=features.artifact_sha256,
                )
                if not completed:
                    raise RuntimeError("content processing completion lost its lease")
                await self._project_completed_features(features)
            else:
                features = await persist_content_features(
                    features,
                    object_storage=self.object_storage,
                    system_store=self.system_store,
                    feature_store=self.feature_store,
                    artifact_format=self._content_artifact_format(),
                    # Before Redis: a request that finds a serving view
                    # should find its multimodal context too.
                    before_online_projection=self._cache_multimodal_context,
                )

            has_visual_embedding = self._record_modality_outcomes(features)

            audio_features = features.audio_features
            transcription_status = (
                audio_features.transcription_status
                if audio_features is not None
                else "not_attempted"
            )
            self.observability.record_asr_transcription(
                transcription_status,
                float(
                    audio_features.transcription_time_seconds
                    if audio_features and audio_features.transcription_time_seconds
                    else 0.0
                ),
            )
            if audio_features is not None:
                self.observability.record_asr_alignment(
                    audio_features.alignment_status,
                    float(audio_features.transcription_time_seconds or 0.0),
                    len(audio_features.asr_segments),
                )

            # Update status to completed
            await self.feature_store.update_content_status(content_id, "completed")
            if self.system_store and not lease_acquired:
                await self.system_store.update_content_job_status(
                    content_id,
                    "completed",
                    storage_path=file_path,
                    payload={
                        "request_id": request_id,
                        "filename": filename,
                        "processing_time": features.processing_time,
                    },
                )

            logger.info(f"Video processing completed: {content_id}")

            # Send feature update event via Kafka
            kafka_manager = get_kafka_manager(observability=self.observability)
            if kafka_manager:
                await kafka_manager.send_feature_update(
                    entity_type="content",
                    entity_id=content_id,
                    feature_updates={
                        "status": "completed",
                        "has_visual_embedding": has_visual_embedding,
                        "detected_objects": features.detected_objects,
                        "has_transcript": bool(
                            audio_features and audio_features.audio_transcript
                        ),
                        "transcription_status": transcription_status,
                        "has_speech_categories": bool(
                            audio_features and audio_features.speech_categories
                        ),
                        "processing_time": features.processing_time,
                    },
                    request_id=request_id,
                )

        except Exception as e:
            status = "error"
            classified = classify_content_failure(e)
            if isinstance(e, ContentModalityError):
                self.observability.record_content_modality_status(
                    e.modality, "failed"
                )
            logger.error(
                f"Error processing video {content_id}: {e}",
                extra={
                    "content_id": content_id,
                    "retryable": not isinstance(
                        classified, NonRetryableProcessingError
                    ),
                },
            )
            try:
                await self.feature_store.update_content_status(content_id, "failed")
            except Exception as status_error:
                logger.error(
                    "Failed to record content failure in feature store",
                    extra={
                        "content_id": content_id,
                        "bookkeeping_error": str(status_error),
                    },
                )
            if self.system_store and lease_acquired:
                try:
                    await self.system_store.fail_content_processing_run(
                        content_id=content_id,
                        pipeline_version=pipeline_version,
                        worker_id=self.instance_id,
                        error=str(e),
                    )
                except Exception as status_error:
                    logger.error(
                        "Failed to release content processing lease",
                        extra={
                            "content_id": content_id,
                            "bookkeeping_error": str(status_error),
                        },
                    )
            elif self.system_store:
                try:
                    await self.system_store.update_content_job_status(
                        content_id,
                        "failed",
                        error_message=str(e),
                        storage_path=file_path,
                        payload={
                            "request_id": request_id,
                            "filename": filename,
                        },
                    )
                except Exception as status_error:
                    logger.error(
                        "Failed to record content failure in system store",
                        extra={
                            "content_id": content_id,
                            "bookkeeping_error": str(status_error),
                        },
                    )
            if classified is not e:
                raise classified from e
            raise

        finally:
            if lease_task is not None:
                lease_task.cancel()
                try:
                    await lease_task
                except asyncio.CancelledError:
                    pass
                except Exception as renew_error:
                    # Never let the renewal task replace the processing outcome.
                    logger.error(
                        "content_lease_renewal_task_failed",
                        extra={"content_id": content_id, "error": str(renew_error)},
                    )
            self.observability.record_worker_message(
                "content-worker",
                topic,
                status,
                time.perf_counter() - started_at,
            )
            # Delete only the temporary copy this worker materialized (S3 mode).
            # A local-mode storage_path is the durable upload referenced by
            # content_jobs: retries, redrives, backfills, and duplicate deliveries
            # being processed by another worker all still need it.
            try:
                if (
                    cleanup_processing_path
                    and processing_path
                    and processing_path != file_path
                    and os.path.exists(processing_path)
                ):
                    os.remove(processing_path)
                    logger.debug(f"Cleaned up materialized file: {processing_path}")
            except Exception as e:
                logger.warning(f"Failed to cleanup file {processing_path}: {e}")

    def _record_queue_wait(self, priority: Any, task: Dict[str, Any]) -> None:
        """Seconds from staging the task to the first worker starting it."""
        try:
            waited = time.time() - float(task.get("occurred_at"))
        except (TypeError, ValueError):
            return
        self.observability.record_content_queue_wait(priority, waited)

    def _record_modality_outcomes(self, features: ContentFeatures) -> bool:
        """Count per-modality outcomes; return whether the visual vector is real."""
        has_visual_embedding = embedding_has_signal(features.visual_embedding)
        statuses = dict(features.modality_status or {})
        if not has_visual_embedding:
            statuses["clip"] = "zero_norm"
            self.observability.record_content_zero_norm_embedding()
        for modality, modality_status in sorted(statuses.items()):
            self.observability.record_content_modality_status(
                modality, modality_status
            )
        return has_visual_embedding

    async def _project_completed_features(self, features: ContentFeatures) -> None:
        """Repair online projections from the durable content artifact."""
        # Before the features: a request that finds a serving view should
        # find its multimodal context too.
        await self._cache_multimodal_context(features)
        await self.feature_store.store_content_features(features.content_id, features)
        await self.feature_store.update_content_status(features.content_id, "completed")

    def _content_artifact_format(self) -> str:
        model_config = getattr(self.config, "model_config", None)
        return str(getattr(model_config, "content_artifact_format", "json"))

    def _trimodal_ranking_enabled(self) -> bool:
        ranking_config = getattr(self.config, "ranking_config", None)
        return bool(getattr(ranking_config, "trimodal_enabled", False))

    async def _cache_multimodal_context(self, features: ContentFeatures) -> None:
        """Write the trimodal ranking context of content stored as a serving view.

        Only with RANKING_TRIMODAL_ENABLED. For a durable serving view (a
        repair) this loads the artifact. A failure is logged, not raised: the
        recommendation service rebuilds a missing context from the artifact.
        """
        if not self._trimodal_ranking_enabled() or not uses_multimodal_context_cache(
            features
        ):
            return
        try:
            await cache_content_multimodal_context(
                self.feature_store, features, object_storage=self.object_storage
            )
        except Exception as exc:
            logger.warning(
                "content_multimodal_context_write_failed",
                extra={"content_id": features.content_id, "error": str(exc)},
            )

    async def _renew_processing_lease(
        self,
        *,
        content_id: str,
        pipeline_version: str,
        lease_seconds: int,
        lease_lost: asyncio.Event,
    ) -> None:
        """Keep the processing lease alive; signal lease_lost instead of dying.

        A transient renewal error is retried with backoff while the current lease
        is still valid. The worker gives up (and sets ``lease_lost``) only when
        the lease was taken, or when the remaining validity is too short to keep
        retrying, so a database blip never silently lets the lease expire under
        a live run (which the reaper would then redrive).
        """
        interval = max(10.0, float(lease_seconds) / 3.0)
        lease_valid_until = time.monotonic() + float(lease_seconds)
        delay = interval
        failures = 0
        while True:
            await asyncio.sleep(delay)
            try:
                renewed = await self.system_store.renew_content_processing_lease(
                    content_id=content_id,
                    pipeline_version=pipeline_version,
                    worker_id=self.instance_id,
                    lease_seconds=lease_seconds,
                )
            except Exception as exc:
                failures += 1
                self.observability.record_content_processing("lease_renew_error")
                remaining = lease_valid_until - time.monotonic()
                delay = min(interval, float(2 ** min(failures, 5)))
                logger.warning(
                    "content_lease_renew_failed",
                    extra={
                        "content_id": content_id,
                        "consecutive_failures": failures,
                        "lease_remaining_seconds": remaining,
                        "error": str(exc),
                    },
                )
                if remaining <= delay + self.LEASE_RENEW_SAFETY_SECONDS:
                    self.observability.record_content_processing("lease_lost")
                    lease_lost.set()
                    return
                continue
            if not renewed:
                self.observability.record_content_processing("lease_lost")
                lease_lost.set()
                return
            failures = 0
            delay = interval
            lease_valid_until = time.monotonic() + float(lease_seconds)

    async def _publish_heartbeat(self):
        """Publish worker liveness into Redis for readiness checks."""
        interval = self.config.monitoring_config.worker_heartbeat_interval_seconds
        ttl = self.config.monitoring_config.worker_heartbeat_ttl_seconds
        while self.is_running:
            try:
                await self.feature_store.write_service_heartbeat(
                    "content-worker",
                    self.instance_id,
                    ttl,
                    {"pid": os.getpid()},
                )
                self.observability.update_worker_heartbeat(
                    "content-worker", self.instance_id
                )
            except Exception as exc:
                logger.warning(f"Failed to publish content worker heartbeat: {exc}")
            await asyncio.sleep(interval)

    async def run(self):
        """Run the video processor worker."""
        self.is_running = True
        logger.info("Starting video processor worker...")

        try:
            # Start consuming messages
            self._heartbeat_task = asyncio.create_task(self._publish_heartbeat())
            await self.consumer.consume()

        except asyncio.CancelledError:
            logger.info("Video processor worker cancelled")
        except Exception as e:
            logger.error(f"Error in video processor worker: {e}")
        finally:
            self.is_running = False

    async def shutdown(self):
        """Gracefully shutdown the worker."""
        logger.info("Shutting down video processor worker...")
        self.is_running = False

        if self.consumer:
            await self.consumer.stop()

        if self.feature_store:
            await self.feature_store.close()
        if self.system_store:
            await self.system_store.close()
        if self._heartbeat_task:
            self._heartbeat_task.cancel()
            try:
                await self._heartbeat_task
            except asyncio.CancelledError:
                pass
            self._heartbeat_task = None

        self._shutdown_event.set()
        logger.info("Video processor worker shutdown complete")


def validate_content_worker_config(config: Config) -> None:
    """Refuse to start if one processing attempt cannot fit the retry budget."""
    errors = content_handler_budget_errors(config)
    if errors:
        for error in errors:
            logger.error(error)
        raise ValueError("Invalid content worker configuration: " + "; ".join(errors))


async def main():
    """Main entry point for the video processor worker."""
    logger.info("Starting Video Processor Worker")

    # Load configuration
    config = Config()
    validate_content_worker_config(config)

    # Create and initialize worker
    worker = VideoProcessorWorker(config)

    # Setup signal handlers for graceful shutdown
    loop = asyncio.get_event_loop()

    def signal_handler():
        logger.info("Received shutdown signal")
        asyncio.create_task(worker.shutdown())

    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, signal_handler)

    try:
        # Initialize components
        await worker.initialize()

        # Run the worker
        await worker.run()

    except Exception as e:
        logger.error(f"Fatal error in video processor worker: {e}")
        raise
    finally:
        await worker.shutdown()


if __name__ == "__main__":
    asyncio.run(main())
