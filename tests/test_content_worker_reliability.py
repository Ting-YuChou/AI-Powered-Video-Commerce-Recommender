from types import SimpleNamespace

import pytest

from video_commerce.common.config import ObjectStorageConfig
from video_commerce.common.models import ContentFeatures
from video_commerce.data_plane.kafka_client import NonRetryableProcessingError
from video_commerce.data_plane.object_storage import ObjectStorage
from video_commerce.ml.content_processor import ContentModalityError, InvalidVideoError
from video_commerce.services.content_worker import video_processor


class RecordingObservability:
    def __init__(self):
        self.calls = []

    def __getattr__(self, name):
        if not name.startswith("record_") and not name.startswith("update_"):
            raise AttributeError(name)

        def record(*args, **kwargs):
            self.calls.append((name, args))

        return record

    def named(self, name):
        return [args for call, args in self.calls if call == name]


class FakeFeatureStore:
    def __init__(self):
        self.statuses = []
        self.features = None

    async def update_content_status(self, _content_id, status):
        self.statuses.append(status)

    async def store_content_features(self, _content_id, features):
        self.features = features


class Processor:
    def __init__(self, *, error=None, embedding=(0.6, 0.8), modality_status=None):
        self.error = error
        self.embedding = list(embedding)
        self.modality_status = modality_status or {"clip": "completed"}
        self.paths = []

    async def process_video(self, path, content_id):
        self.paths.append(path)
        if self.error is not None:
            raise self.error
        return ContentFeatures(
            content_id=content_id,
            visual_embedding=self.embedding,
            modality_status=dict(self.modality_status),
        )


class KafkaManager:
    def __init__(self):
        self.events = []

    async def send_feature_update(self, **kwargs):
        self.events.append(kwargs)


def _worker(monkeypatch, *, processor, system_store=None, object_storage=None):
    config = SimpleNamespace(
        kafka_config=SimpleNamespace(),
        data_config=SimpleNamespace(cleanup_temp_files=True),
        model_config=SimpleNamespace(content_pipeline_version="pipeline-v1"),
        service_topology_config=SimpleNamespace(content_processing_lease_seconds=60),
    )
    worker = video_processor.VideoProcessorWorker(config)
    worker.feature_store = FakeFeatureStore()
    worker.content_processor = processor
    worker.system_store = system_store
    worker.object_storage = object_storage
    worker.observability = RecordingObservability()
    kafka = KafkaManager()
    monkeypatch.setattr(video_processor, "get_kafka_manager", lambda **_kwargs: kafka)
    return worker, kafka


def _task(path, **overrides):
    task = {
        "event_id": "event-1",
        "content_id": "content-1",
        "pipeline_version": "pipeline-v1",
        "file_path": str(path),
        "filename": "clip.mp4",
    }
    task.update(overrides)
    return task


def _local_storage(tmp_path):
    return ObjectStorage(
        ObjectStorageConfig(backend="local", download_dir=str(tmp_path / "dl"))
    )


def test_content_worker_does_not_load_product_vector_index():
    assert not hasattr(video_processor, "VectorSearchEngine")
    worker = video_processor.VideoProcessorWorker(SimpleNamespace(kafka_config=None))
    assert not hasattr(worker, "vector_search")


@pytest.mark.asyncio
async def test_local_source_is_kept_after_success(monkeypatch, tmp_path):
    upload = tmp_path / "upload.mp4"
    upload.write_bytes(b"video")
    worker, _ = _worker(
        monkeypatch, processor=Processor(), object_storage=_local_storage(tmp_path)
    )

    await worker._handle_video_task("video-processing-tasks", "c", _task(upload), None)

    assert upload.exists()
    assert worker.feature_store.statuses[-1] == "completed"


@pytest.mark.asyncio
async def test_local_source_is_kept_after_processing_failure(monkeypatch, tmp_path):
    upload = tmp_path / "upload.mp4"
    upload.write_bytes(b"video")
    worker, _ = _worker(
        monkeypatch,
        processor=Processor(error=RuntimeError("transient")),
        object_storage=_local_storage(tmp_path),
    )

    with pytest.raises(RuntimeError, match="transient"):
        await worker._handle_video_task(
            "video-processing-tasks", "c", _task(upload), None
        )

    assert upload.exists()


@pytest.mark.asyncio
async def test_duplicate_delivery_keeps_source_for_the_lease_holder(
    monkeypatch, tmp_path
):
    upload = tmp_path / "upload.mp4"
    upload.write_bytes(b"video")

    class LeaseHeldStore:
        async def claim_content_processing_run(self, **_kwargs):
            return {"outcome": "lease_held"}

    processor = Processor()
    worker, _ = _worker(
        monkeypatch,
        processor=processor,
        system_store=LeaseHeldStore(),
        object_storage=_local_storage(tmp_path),
    )

    # Returns normally, so the consumer commits the offset; the reaper owns
    # recovery if the holder dies.
    await worker._handle_video_task("video-processing-tasks", "c", _task(upload), None)

    assert upload.exists()
    assert processor.paths == []
    assert ("duplicate_in_progress",) in worker.observability.named(
        "record_content_processing"
    )


@pytest.mark.asyncio
async def test_materialized_remote_copy_is_removed_but_source_is_not(
    monkeypatch, tmp_path
):
    temp_copy = tmp_path / "materialized.mp4"
    deleted = []

    class RemoteStorage:
        async def materialize_for_processing(self, storage_path, *, suggested_suffix):
            assert storage_path == "s3://bucket/uploads/content-1.mp4"
            temp_copy.write_bytes(b"video")
            return str(temp_copy), True

        async def delete_uploaded_object(self, path):
            deleted.append(path)

    worker, _ = _worker(
        monkeypatch,
        processor=Processor(error=RuntimeError("transient")),
        object_storage=RemoteStorage(),
    )

    with pytest.raises(RuntimeError):
        await worker._handle_video_task(
            "video-processing-tasks",
            "c",
            _task("s3://bucket/uploads/content-1.mp4"),
            None,
        )

    assert not temp_copy.exists()
    assert deleted == []


@pytest.mark.asyncio
async def test_pipeline_version_mismatch_is_non_retryable(monkeypatch, tmp_path):
    upload = tmp_path / "upload.mp4"
    upload.write_bytes(b"video")
    worker, _ = _worker(monkeypatch, processor=Processor())

    with pytest.raises(NonRetryableProcessingError) as exc:
        await worker._handle_video_task(
            "video-processing-tasks",
            "c",
            _task(upload, pipeline_version="pipeline-v0"),
            None,
        )

    assert isinstance(exc.value, ValueError)
    assert upload.exists()


@pytest.mark.asyncio
async def test_missing_local_source_is_retryable(monkeypatch, tmp_path):
    # A shared-volume file that is not visible yet gets the bounded consumer
    # retries before the DLQ, rather than going straight to the DLQ.
    worker, _ = _worker(monkeypatch, processor=Processor())

    with pytest.raises(FileNotFoundError) as exc:
        await worker._handle_video_task(
            "video-processing-tasks", "c", _task(tmp_path / "missing.mp4"), None
        )

    assert not isinstance(exc.value, NonRetryableProcessingError)


@pytest.mark.asyncio
async def test_unrelated_file_not_found_stays_retryable(monkeypatch, tmp_path):
    upload = tmp_path / "upload.mp4"
    upload.write_bytes(b"video")
    worker, _ = _worker(
        monkeypatch,
        processor=Processor(error=FileNotFoundError("/models/clip/weights.bin")),
    )

    with pytest.raises(FileNotFoundError) as exc:
        await worker._handle_video_task(
            "video-processing-tasks", "c", _task(upload), None
        )

    assert not isinstance(exc.value, NonRetryableProcessingError)


@pytest.mark.asyncio
async def test_missing_remote_object_is_non_retryable(monkeypatch):
    class NoSuchKey(Exception):
        response = {
            "Error": {"Code": "NoSuchKey"},
            "ResponseMetadata": {"HTTPStatusCode": 404},
        }

    class RemoteStorage:
        async def materialize_for_processing(self, *_args, **_kwargs):
            raise NoSuchKey("gone")

    worker, _ = _worker(
        monkeypatch, processor=Processor(), object_storage=RemoteStorage()
    )

    with pytest.raises(NonRetryableProcessingError):
        await worker._handle_video_task(
            "video-processing-tasks", "c", _task("s3://bucket/uploads/x.mp4"), None
        )


@pytest.mark.asyncio
async def test_invalid_video_is_non_retryable(monkeypatch, tmp_path):
    upload = tmp_path / "upload.mp4"
    upload.write_bytes(b"not-a-video")
    worker, _ = _worker(
        monkeypatch, processor=Processor(error=InvalidVideoError("no keyframes"))
    )

    with pytest.raises(NonRetryableProcessingError) as exc:
        await worker._handle_video_task(
            "video-processing-tasks", "c", _task(upload), None
        )

    assert isinstance(exc.value.__cause__, InvalidVideoError)
    assert worker.feature_store.statuses[-1] == "failed"


@pytest.mark.asyncio
async def test_clip_failure_stays_retryable_and_is_counted(monkeypatch, tmp_path):
    upload = tmp_path / "upload.mp4"
    upload.write_bytes(b"video")
    worker, kafka = _worker(
        monkeypatch,
        processor=Processor(error=ContentModalityError("clip", "RuntimeError")),
    )

    with pytest.raises(ContentModalityError):
        await worker._handle_video_task(
            "video-processing-tasks", "c", _task(upload), None
        )

    assert ("clip", "failed") in worker.observability.named(
        "record_content_modality_status"
    )
    assert worker.feature_store.statuses[-1] == "failed"
    assert kafka.events == []


@pytest.mark.asyncio
async def test_zero_norm_embedding_is_not_reported_as_visual(monkeypatch, tmp_path):
    upload = tmp_path / "upload.mp4"
    upload.write_bytes(b"video")
    worker, kafka = _worker(
        monkeypatch,
        processor=Processor(
            embedding=(0.0, 0.0),
            modality_status={"clip": "completed", "ocr": "failed"},
        ),
    )

    await worker._handle_video_task("video-processing-tasks", "c", _task(upload), None)

    updates = kafka.events[0]["feature_updates"]
    assert updates["has_visual_embedding"] is False
    assert worker.observability.named("record_content_zero_norm_embedding") == [()]
    statuses = worker.observability.named("record_content_modality_status")
    assert ("clip", "zero_norm") in statuses
    assert ("ocr", "failed") in statuses


@pytest.mark.asyncio
async def test_real_embedding_reports_visual_and_modalities(monkeypatch, tmp_path):
    upload = tmp_path / "upload.mp4"
    upload.write_bytes(b"video")
    worker, kafka = _worker(monkeypatch, processor=Processor())

    await worker._handle_video_task("video-processing-tasks", "c", _task(upload), None)

    assert kafka.events[0]["feature_updates"]["has_visual_embedding"] is True
    assert worker.observability.named("record_content_zero_norm_embedding") == []
    assert worker.observability.named("record_content_modality_status") == [
        ("clip", "completed")
    ]


class _RenewStore:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = 0

    async def renew_content_processing_lease(self, **_kwargs):
        self.calls += 1
        outcome = self.outcomes.pop(0) if self.outcomes else True
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


async def _run_renewal(monkeypatch, worker, *, lease_seconds, max_sleeps):
    import asyncio

    clock = {"now": 1000.0}
    sleeps = []

    async def fake_sleep(seconds):
        sleeps.append(seconds)
        clock["now"] += seconds
        if len(sleeps) > max_sleeps:
            raise asyncio.CancelledError()

    monkeypatch.setattr(video_processor.asyncio, "sleep", fake_sleep)
    monkeypatch.setattr(video_processor.time, "monotonic", lambda: clock["now"])
    lease_lost = asyncio.Event()
    try:
        await worker._renew_processing_lease(
            content_id="content-1",
            pipeline_version="pipeline-v1",
            lease_seconds=lease_seconds,
            lease_lost=lease_lost,
        )
    except asyncio.CancelledError:
        pass
    return lease_lost, sleeps


@pytest.mark.asyncio
async def test_lease_renewal_survives_transient_errors(monkeypatch):
    worker, _ = _worker(monkeypatch, processor=Processor())
    worker.system_store = _RenewStore(
        [RuntimeError("db blip"), RuntimeError("db blip"), True, True]
    )

    lease_lost, sleeps = await _run_renewal(
        monkeypatch, worker, lease_seconds=300, max_sleeps=4
    )

    assert not lease_lost.is_set()
    assert worker.system_store.calls == 4
    # Errors retry quickly (2s, 4s) instead of waiting a full interval.
    assert sleeps[:3] == [100.0, 2.0, 4.0]
    assert ("lease_renew_error",) in worker.observability.named(
        "record_content_processing"
    )


@pytest.mark.asyncio
async def test_lease_renewal_reports_lost_before_the_lease_expires(monkeypatch):
    worker, _ = _worker(monkeypatch, processor=Processor())
    worker.system_store = _RenewStore([RuntimeError("db down")] * 100)

    lease_lost, sleeps = await _run_renewal(
        monkeypatch, worker, lease_seconds=60, max_sleeps=100
    )

    assert lease_lost.is_set()
    # Gave up while the last renewed lease (60s) was still valid.
    assert sum(sleeps) < 60
    assert ("lease_lost",) in worker.observability.named(
        "record_content_processing"
    )


@pytest.mark.asyncio
async def test_lease_renewal_marks_lost_when_lease_taken(monkeypatch):
    worker, _ = _worker(monkeypatch, processor=Processor())
    worker.system_store = _RenewStore([False])

    lease_lost, _ = await _run_renewal(
        monkeypatch, worker, lease_seconds=60, max_sleeps=5
    )

    assert lease_lost.is_set()


@pytest.mark.asyncio
async def test_failed_renewal_task_does_not_mask_processing_outcome(
    monkeypatch, tmp_path
):
    upload = tmp_path / "upload.mp4"
    upload.write_bytes(b"video")

    class AcquiringStore:
        async def claim_content_processing_run(self, **_kwargs):
            return {"outcome": "acquired"}

        async def assert_content_processing_lease(self, **_kwargs):
            return True

        async def complete_content_processing_run(self, **_kwargs):
            return True

    worker, kafka = _worker(
        monkeypatch, processor=Processor(), system_store=AcquiringStore()
    )

    async def crashing_renewal(**_kwargs):
        raise RuntimeError("renewal crashed")

    monkeypatch.setattr(worker, "_renew_processing_lease", crashing_renewal)

    await worker._handle_video_task("video-processing-tasks", "c", _task(upload), None)

    assert worker.feature_store.statuses[-1] == "completed"
    assert kafka.events


@pytest.mark.asyncio
@pytest.mark.parametrize("attempts", [1, 2])
async def test_queue_wait_is_recorded_only_when_a_task_first_starts(
    monkeypatch, tmp_path, attempts
):
    import time

    upload = tmp_path / "upload.mp4"
    upload.write_bytes(b"video")

    class AcquiringStore:
        async def claim_content_processing_run(self, **_kwargs):
            return {"outcome": "acquired", "attempts": attempts}

        async def assert_content_processing_lease(self, **_kwargs):
            return True

        async def complete_content_processing_run(self, **_kwargs):
            return True

    worker, _ = _worker(
        monkeypatch, processor=Processor(), system_store=AcquiringStore()
    )

    async def no_renewal(**_kwargs):
        return None

    monkeypatch.setattr(worker, "_renew_processing_lease", no_renewal)
    task = _task(upload, priority="high", occurred_at=time.time() - 60.0)

    await worker._handle_video_task("video-processing-tasks", "c", task, None)

    waits = worker.observability.named("record_content_queue_wait")
    if attempts == 1:
        [(priority, seconds)] = waits
        assert priority == "high"
        assert 60.0 <= seconds < 120.0
    else:
        # A retry or redrive: the wait was already recorded by the first start.
        assert waits == []


# --- v4 artifacts and the cfmm context (MODEL_CONTENT_ARTIFACT_FORMAT=npz) ------


def _float32_row(seed, width):
    import numpy as np

    return np.random.default_rng(seed).standard_normal(width).astype(np.float32).tolist()


class RichProcessor:
    async def process_video(self, _path, content_id):
        return ContentFeatures(
            content_id=content_id,
            visual_embedding=_float32_row(1, 512),
            frame_embeddings=[_float32_row(10 + index, 512) for index in range(2)],
            frame_timestamps_seconds=[0.0, 1.5],
            ocr_tracks=[
                {
                    "text": "SALE",
                    "first_seen_seconds": 0.0,
                    "last_seen_seconds": 1.0,
                    "text_embedding": _float32_row(20, 384),
                }
            ],
            modality_status={"clip": "completed"},
        )


class RecordingFeatureStore:
    def __init__(self):
        self.calls = []
        self.contexts = {}

    async def update_content_status(self, _content_id, status):
        self.calls.append(("status", status))

    async def store_content_features(self, content_id, features):
        self.calls.append(("features", content_id))
        self.features = features

    async def store_content_multimodal_context(
        self, content_id, artifact_sha256, context
    ):
        self.calls.append(("cfmm", content_id))
        self.contexts[(content_id, artifact_sha256)] = context


def _v4_worker(monkeypatch, tmp_path, *, system_store, trimodal):
    worker, _ = _worker(
        monkeypatch,
        processor=RichProcessor(),
        system_store=system_store,
        object_storage=_local_storage(tmp_path),
    )
    worker.config.model_config.content_artifact_format = "npz"
    worker.config.ranking_config = SimpleNamespace(trimodal_enabled=trimodal)
    worker.feature_store = RecordingFeatureStore()

    async def no_renewal(**_kwargs):
        return None

    monkeypatch.setattr(worker, "_renew_processing_lease", no_renewal)
    return worker


@pytest.mark.asyncio
@pytest.mark.parametrize("trimodal", [False, True])
async def test_worker_publishes_v4_and_caches_the_context_before_the_view(
    monkeypatch, tmp_path, trimodal
):
    from video_commerce.ml.temporal_multimodal import pack_content_features

    upload = tmp_path / "upload.mp4"
    upload.write_bytes(b"video")
    completed = []

    class Store:
        async def claim_content_processing_run(self, **_kwargs):
            return {"outcome": "acquired", "attempts": 2}

        async def assert_content_processing_lease(self, **_kwargs):
            return True

        async def complete_content_processing_run(self, **kwargs):
            completed.append(kwargs)
            return True

    worker = _v4_worker(monkeypatch, tmp_path, system_store=Store(), trimodal=trimodal)

    await worker._handle_video_task("video-processing-tasks", "c", _task(upload), None)

    [call] = completed
    assert call["artifact_uri"].endswith(f"/{call['artifact_sha256']}.npz")
    # The full features go to the store, which keeps their serving view.
    durable = call["features"]
    assert durable["artifact_schema_version"] == "content_feature_artifact_v4"
    assert len(durable["frame_embeddings"]) == 2
    feature_store = worker.feature_store
    if trimodal:
        # A request that finds the view finds its context too.
        assert feature_store.calls == [
            ("status", "processing"),
            ("cfmm", "content-1"),
            ("features", "content-1"),
            ("status", "completed"),
            ("status", "completed"),
        ]
        context = feature_store.contexts[("content-1", call["artifact_sha256"])]
        assert context == pack_content_features(ContentFeatures.parse_obj(durable))
        assert context["visual"]["rows"] == 2
    else:
        assert feature_store.contexts == {}


@pytest.mark.asyncio
async def test_worker_repair_rebuilds_a_serving_views_context_from_its_artifact(
    monkeypatch, tmp_path
):
    from video_commerce.common.models import content_serving_view
    from video_commerce.ml.content_artifacts import publish_content_feature_artifact
    from video_commerce.ml.temporal_multimodal import pack_content_features

    upload = tmp_path / "upload.mp4"
    upload.write_bytes(b"video")
    full = await RichProcessor().process_video(None, "content-1")
    published = await publish_content_feature_artifact(
        _local_storage(tmp_path), full, artifact_format="npz"
    )
    view = content_serving_view(published)

    class CompletedStore:
        async def claim_content_processing_run(self, **_kwargs):
            return {"outcome": "completed"}

        async def get_content_feature_artifact(self, _content_id):
            return view.dict()

    worker = _v4_worker(
        monkeypatch, tmp_path, system_store=CompletedStore(), trimodal=True
    )

    await worker._handle_video_task("video-processing-tasks", "c", _task(upload), None)

    feature_store = worker.feature_store
    assert feature_store.features == view
    assert feature_store.contexts == {
        ("content-1", published.artifact_sha256): pack_content_features(published)
    }
    assert worker.observability.named("record_content_processing") == [
        ("projection_repair",)
    ]


@pytest.mark.asyncio
async def test_a_context_that_cannot_be_written_does_not_fail_the_repair(
    monkeypatch, tmp_path
):
    view = ContentFeatures(
        content_id="content-1",
        visual_embedding=[1.0],
        heavy_fields_externalized=True,
        artifact_uri=str(tmp_path / "gone.npz"),
        artifact_sha256="a" * 64,
        artifact_schema_version="content_feature_artifact_v4",
        artifact_created_at=1.0,
    )

    class CompletedStore:
        async def claim_content_processing_run(self, **_kwargs):
            return {"outcome": "completed"}

        async def get_content_feature_artifact(self, _content_id):
            return view.dict()

    upload = tmp_path / "upload.mp4"
    upload.write_bytes(b"video")
    worker = _v4_worker(
        monkeypatch, tmp_path, system_store=CompletedStore(), trimodal=True
    )

    await worker._handle_video_task("video-processing-tasks", "c", _task(upload), None)

    # Recommendation rebuilds the missing context on demand.
    assert worker.feature_store.contexts == {}
    assert [name for name, _ in worker.feature_store.calls] == ["features", "status"]


@pytest.mark.asyncio
async def test_worker_without_postgres_writes_the_context_before_the_view(
    monkeypatch, tmp_path
):
    upload = tmp_path / "upload.mp4"
    upload.write_bytes(b"video")
    worker = _v4_worker(monkeypatch, tmp_path, system_store=None, trimodal=True)

    await worker._handle_video_task("video-processing-tasks", "c", _task(upload), None)

    feature_store = worker.feature_store
    assert feature_store.calls == [
        ("status", "processing"),
        ("cfmm", "content-1"),
        ("features", "content-1"),
        ("status", "completed"),
    ]
    assert feature_store.features.artifact_schema_version == (
        "content_feature_artifact_v4"
    )
