import asyncio
from datetime import datetime, timedelta, timezone
import os
from pathlib import Path
from types import SimpleNamespace
import time
import uuid

import pytest
from sqlalchemy import inspect

from video_commerce.common.config import DatabaseConfig
from video_commerce.data_plane.system_store import (
    ContentProcessingRun,
    ContentTaskOutbox,
    SystemStore,
    prepare_content_task,
)
from video_commerce.services.content_task_publisher.main import ContentTaskPublisher


def test_prepare_content_task_is_stable_for_retries():
    first = prepare_content_task(
        content_id="content-1",
        pipeline_version="temporal-multimodal-v3",
        storage_path="s3://uploads/content-1.mp4",
        filename="clip.mp4",
        user_id="user-1",
        priority="high",
        request_id="request-1",
        timestamp=100.0,
    )
    second = prepare_content_task(
        content_id="content-1",
        pipeline_version="temporal-multimodal-v3",
        storage_path="s3://uploads/content-1.mp4",
        filename="clip.mp4",
        user_id="user-1",
        priority="high",
        request_id="request-1",
        timestamp=100.0,
    )

    assert first.event_id == second.event_id
    assert first.payload == second.payload
    assert first.payload["event_id"] == first.event_id
    assert first.payload["pipeline_version"] == "temporal-multimodal-v3"
    assert first.payload_hash == second.payload_hash


def test_content_task_migration_declares_outbox_and_processing_lease():
    migration = (
        Path(__file__).resolve().parents[1]
        / "migrations/postgres/009_content_task_reliability.sql"
    ).read_text(encoding="utf-8")

    assert "CREATE TABLE IF NOT EXISTS content_task_outbox" in migration
    assert "CREATE TABLE IF NOT EXISTS content_processing_runs" in migration
    assert "PRIMARY KEY (content_id, pipeline_version)" in migration
    assert "claim_expires_at" in migration
    assert "next_attempt_at" in migration
    assert "ADD COLUMN IF NOT EXISTS pipeline_version" in migration
    assert "ADD COLUMN IF NOT EXISTS task_event_id" in migration


def test_content_task_models_keep_stable_identity_and_composite_run_key():
    outbox = inspect(ContentTaskOutbox)
    processing_run = inspect(ContentProcessingRun)

    assert [column.key for column in outbox.primary_key] == ["event_id"]
    assert [column.key for column in processing_run.primary_key] == [
        "content_id",
        "pipeline_version",
    ]
    assert {column.key for column in outbox.columns} >= {
        "payload_hash",
        "claimed_by",
        "claim_expires_at",
        "next_attempt_at",
        "published_at",
    }
    assert {column.key for column in processing_run.columns} >= {
        "lease_owner",
        "lease_expires_at",
        "attempts",
        "status",
    }


class FakeStore:
    def __init__(self, rows):
        self.rows = rows
        self.published = []
        self.failed = []

    async def claim_content_task_outbox(self, *, worker_id, batch_size, lease_seconds):
        assert worker_id == "publisher-1"
        assert batch_size == 10
        assert lease_seconds == 60
        return list(self.rows)

    async def mark_content_task_outbox_published(self, event_id, *, worker_id):
        self.published.append((event_id, worker_id))
        return True

    async def mark_content_task_outbox_failed(self, event_id, error, *, worker_id):
        self.failed.append((event_id, error, worker_id))
        return True


class FakeKafka:
    def __init__(self, succeeds=True):
        self.succeeds = succeeds
        self.events = []

    async def publish_video_processing_task_payload(self, event):
        self.events.append(event)
        return self.succeeds


def test_content_task_publisher_marks_published_only_after_ack():
    event = {"event_id": "event-1", "content_id": "content-1"}
    store = FakeStore([event])
    publisher = ContentTaskPublisher(
        system_store=store,
        kafka_manager=FakeKafka(succeeds=True),
        config=SimpleNamespace(
            content_outbox_batch_size=10,
            content_outbox_lease_seconds=60,
        ),
        worker_id="publisher-1",
    )

    assert asyncio.run(publisher.publish_once()) == 1
    assert store.published == [("event-1", "publisher-1")]
    assert store.failed == []


def test_content_task_publisher_releases_failed_row_for_retry():
    event = {"event_id": "event-1", "content_id": "content-1"}
    store = FakeStore([event])
    publisher = ContentTaskPublisher(
        system_store=store,
        kafka_manager=FakeKafka(succeeds=False),
        config=SimpleNamespace(
            content_outbox_batch_size=10,
            content_outbox_lease_seconds=60,
        ),
        worker_id="publisher-1",
    )

    assert asyncio.run(publisher.publish_once()) == 0
    assert store.published == []
    assert store.failed[0][0] == "event-1"
    assert "Kafka" in store.failed[0][1]


def test_content_task_outbox_and_processing_lease_are_owner_safe():
    database_url = os.environ.get("DATABASE_URL")
    if not database_url:
        import pytest

        pytest.skip("DATABASE_URL is required for Postgres reliability test")

    async def exercise() -> None:
        content_id = f"content-test-{uuid.uuid4().hex}"
        task = prepare_content_task(
            content_id=content_id,
            pipeline_version="pipeline-v1",
            storage_path=f"s3://uploads/{content_id}.mp4",
            filename="clip.mp4",
            user_id="user-1",
            priority="normal",
            request_id="request-1",
            timestamp=100.0,
        )
        store = SystemStore(
            DatabaseConfig(
                enable=True,
                url=database_url,
                auto_create_schema=True,
                enable_retention_cleanup=False,
            )
        )
        await store.initialize()
        try:
            assert (
                await store.stage_content_task(
                    task,
                    filename="clip.mp4",
                    storage_path=task.payload["file_path"],
                    user_id="user-1",
                    priority="normal",
                    request_id="request-1",
                )
                == "inserted"
            )
            claimed = await store.claim_content_task_outbox(
                worker_id="publisher-1", batch_size=10, lease_seconds=60
            )
            assert [row["event_id"] for row in claimed] == [task.event_id]
            assert (
                await store.claim_content_task_outbox(
                    worker_id="publisher-2", batch_size=10, lease_seconds=60
                )
                == []
            )
            assert not await store.mark_content_task_outbox_published(
                task.event_id, worker_id="publisher-2"
            )
            assert await store.mark_content_task_outbox_published(
                task.event_id, worker_id="publisher-1"
            )

            first = await store.claim_content_processing_run(
                content_id=content_id,
                pipeline_version="pipeline-v1",
                task_event_id=task.event_id,
                worker_id="worker-1",
                lease_seconds=60,
            )
            assert first["outcome"] == "acquired"
            assert (
                await store.claim_content_processing_run(
                    content_id=content_id,
                    pipeline_version="pipeline-v1",
                    task_event_id=task.event_id,
                    worker_id="worker-2",
                    lease_seconds=60,
                )
            )["outcome"] == "lease_held"
            assert not await store.fail_content_processing_run(
                content_id=content_id,
                pipeline_version="pipeline-v1",
                worker_id="worker-2",
                error="stale",
            )
            assert await store.fail_content_processing_run(
                content_id=content_id,
                pipeline_version="pipeline-v1",
                worker_id="worker-1",
                error="retry",
            )
            takeover = await store.claim_content_processing_run(
                content_id=content_id,
                pipeline_version="pipeline-v1",
                task_event_id=task.event_id,
                worker_id="worker-2",
                lease_seconds=60,
            )
            assert takeover["outcome"] == "acquired"
            features = {
                "content_id": content_id,
                "visual_embedding": [0.1, 0.2],
                "multimodal_schema_version": "temporal_multimodal_v2",
            }
            assert not await store.complete_content_processing_run(
                content_id=content_id,
                pipeline_version="pipeline-v1",
                worker_id="worker-1",
                features=features,
                schema_version="temporal_multimodal_v2",
                artifact_uri="s3://artifacts/stale.json",
                artifact_sha256="stale",
            )
            assert await store.complete_content_processing_run(
                content_id=content_id,
                pipeline_version="pipeline-v1",
                worker_id="worker-2",
                features=features,
                schema_version="temporal_multimodal_v2",
                artifact_uri="s3://artifacts/current.json",
                artifact_sha256="current",
            )
            completed = await store.claim_content_processing_run(
                content_id=content_id,
                pipeline_version="pipeline-v1",
                task_event_id=task.event_id,
                worker_id="worker-3",
                lease_seconds=60,
            )
            assert completed["outcome"] == "completed"
            assert (await store.get_content_job(content_id))["status"] == "completed"

            replacement = prepare_content_task(
                content_id=content_id,
                pipeline_version="pipeline-v2",
                storage_path=task.payload["file_path"],
                filename="clip.mp4",
                user_id="user-1",
                priority="normal",
                request_id="request-2",
                timestamp=200.0,
            )
            await store.stage_content_task(
                replacement,
                filename="clip.mp4",
                storage_path=replacement.payload["file_path"],
                user_id="user-1",
                priority="normal",
                request_id="request-2",
            )
            superseded = await store.claim_content_processing_run(
                content_id=content_id,
                pipeline_version="pipeline-v1",
                task_event_id=task.event_id,
                worker_id="worker-4",
                lease_seconds=60,
            )
            assert superseded["outcome"] == "superseded"
            assert superseded["current_pipeline_version"] == "pipeline-v2"
        finally:
            async with store.session_factory.begin() as session:
                from sqlalchemy import text

                await session.execute(
                    text("DELETE FROM content_feature_artifacts WHERE content_id=:id"),
                    {"id": content_id},
                )
                await session.execute(
                    text("DELETE FROM content_processing_runs WHERE content_id=:id"),
                    {"id": content_id},
                )
                await session.execute(
                    text("DELETE FROM content_task_outbox WHERE content_id=:id"),
                    {"id": content_id},
                )
                await session.execute(
                    text("DELETE FROM content_jobs WHERE content_id=:id"),
                    {"id": content_id},
                )
            await store.close()

    asyncio.run(exercise())


def test_content_task_publisher_terminalizes_missing_object_without_kafka_publish():
    class MissingStore(FakeStore):
        def __init__(self):
            super().__init__([{"event_id": "event-1", "file_path": "/missing.mp4"}])
            self.missing = []

        async def mark_content_task_missing_object(self, event_id, *, worker_id):
            self.missing.append((event_id, worker_id))
            return True

    class MissingStorage:
        async def storage_path_exists(self, _path):
            return False

    store = MissingStore()
    kafka = FakeKafka()
    publisher = ContentTaskPublisher(
        system_store=store,
        kafka_manager=kafka,
        object_storage=MissingStorage(),
        config=SimpleNamespace(
            content_outbox_batch_size=10,
            content_outbox_lease_seconds=60,
        ),
        worker_id="publisher-1",
    )

    assert asyncio.run(publisher.publish_once()) == 0
    assert store.missing == [("event-1", "publisher-1")]
    assert kafka.events == []
    assert store.failed == []


def test_content_reconciler_deletes_only_old_unreferenced_objects():
    class ReconcileStore:
        def __init__(self):
            self.batches = []

        async def filter_referenced_storage_paths(self, paths):
            self.batches.append(list(paths))
            return {path for path in paths if path == "/uploads/referenced.mp4"}

    class ReconcileStorage:
        def __init__(self):
            self.deleted = []
            self.page_size = None

        async def iter_upload_object_pages(self, _prefix, *, page_size):
            self.page_size = page_size
            yield [
                SimpleNamespace(
                    uri="/uploads/referenced.mp4", size=1, last_modified=1.0
                ),
                SimpleNamespace(uri="/uploads/orphan.mp4", size=1, last_modified=1.0),
            ]
            yield [
                SimpleNamespace(uri="/uploads/young.mp4", size=1, last_modified=95.0),
            ]

        async def delete_uploaded_object(self, uri):
            self.deleted.append(uri)

    storage = ReconcileStorage()
    store = ReconcileStore()
    publisher = ContentTaskPublisher(
        system_store=store,
        kafka_manager=FakeKafka(),
        object_storage=storage,
        upload_prefixes=["/uploads"],
        config=SimpleNamespace(
            content_outbox_batch_size=10,
            content_outbox_lease_seconds=60,
            content_orphan_grace_seconds=10,
            content_reconcile_page_size=2,
        ),
        worker_id="publisher-1",
    )

    stats = asyncio.run(publisher.reconcile_objects(now=100.0))

    assert storage.deleted == ["/uploads/orphan.mp4"]
    assert stats == {"orphan_objects": 2, "deleted_objects": 1}
    # One batched DB lookup per listed page; the whole listing is never held.
    assert storage.page_size == 2
    assert store.batches == [
        ["/uploads/referenced.mp4", "/uploads/orphan.mp4"],
        ["/uploads/young.mp4"],
    ]


def test_content_reconciler_scans_every_upload_prefix():
    class ReconcileStore:
        async def filter_referenced_storage_paths(self, paths):
            return {path for path in paths if path.endswith("referenced.mp4")}

    class ReconcileStorage:
        def __init__(self):
            self.listed = []
            self.deleted = []

        async def iter_upload_object_pages(self, prefix, *, page_size):
            self.listed.append(prefix)
            yield [
                SimpleNamespace(
                    uri=f"{prefix}/referenced.mp4", size=1, last_modified=1.0
                ),
                SimpleNamespace(uri=f"{prefix}/orphan.mp4", size=1, last_modified=1.0),
            ]

        async def delete_uploaded_object(self, uri):
            self.deleted.append(uri)

    storage = ReconcileStorage()
    publisher = ContentTaskPublisher(
        system_store=ReconcileStore(),
        kafka_manager=FakeKafka(),
        object_storage=storage,
        upload_prefixes=["s3://bucket/uploads/raw", "", "s3://bucket/uploads"],
        config=SimpleNamespace(
            content_outbox_batch_size=10,
            content_outbox_lease_seconds=60,
            content_orphan_grace_seconds=10,
            content_reconcile_page_size=100,
        ),
        worker_id="publisher-1",
    )

    stats = asyncio.run(publisher.reconcile_objects(now=100.0))

    assert storage.listed == ["s3://bucket/uploads/raw", "s3://bucket/uploads"]
    assert storage.deleted == [
        "s3://bucket/uploads/raw/orphan.mp4",
        "s3://bucket/uploads/orphan.mp4",
    ]
    assert stats == {"orphan_objects": 2, "deleted_objects": 2}


def test_content_reconciler_scans_remaining_prefixes_after_a_failure():
    class ReconcileStore:
        async def filter_referenced_storage_paths(self, paths):
            return set()

    class ReconcileStorage:
        def __init__(self):
            self.deleted = []

        async def iter_upload_object_pages(self, prefix, *, page_size):
            if prefix.endswith("/raw"):
                raise PermissionError("AccessDenied: ListObjectsV2 raw/")
            yield [SimpleNamespace(uri=f"{prefix}/old.mp4", size=1, last_modified=1.0)]

        async def delete_uploaded_object(self, uri):
            self.deleted.append(uri)

    storage = ReconcileStorage()
    publisher = ContentTaskPublisher(
        system_store=ReconcileStore(),
        kafka_manager=FakeKafka(),
        object_storage=storage,
        upload_prefixes=["s3://bucket/uploads/raw", "s3://bucket/uploads"],
        config=SimpleNamespace(
            content_orphan_grace_seconds=10, content_reconcile_page_size=100
        ),
        worker_id="publisher-1",
    )

    with pytest.raises(PermissionError):
        asyncio.run(publisher.reconcile_objects(now=100.0))

    # The legacy prefix was still cleaned; the raw/ failure is still raised.
    assert storage.deleted == ["s3://bucket/uploads/old.mp4"]


def test_content_reconciler_rejects_a_single_string_prefix():
    with pytest.raises(TypeError):
        ContentTaskPublisher(
            system_store=object(),
            kafka_manager=FakeKafka(),
            object_storage=object(),
            upload_prefixes="/data/uploads",
            config=SimpleNamespace(),
            worker_id="publisher-1",
        )


def test_reference_check_refuses_to_answer_without_a_database():
    store = SystemStore(DatabaseConfig(enable=False))

    # An empty answer would make every upload an orphan to be deleted.
    with pytest.raises(RuntimeError, match="system store is disabled"):
        asyncio.run(store.filter_referenced_storage_paths(["s3://bucket/a.mp4"]))


def test_content_reconciler_without_prefixes_lists_nothing():
    class Storage:
        async def iter_upload_object_pages(self, prefix, *, page_size):
            raise AssertionError("must not list")
            yield []

    publisher = ContentTaskPublisher(
        system_store=object(),
        kafka_manager=FakeKafka(),
        object_storage=Storage(),
        config=SimpleNamespace(content_orphan_grace_seconds=10),
        worker_id="publisher-1",
    )

    assert asyncio.run(publisher.reconcile_objects(now=100.0)) == {
        "orphan_objects": 0,
        "deleted_objects": 0,
    }


def test_local_upload_pages_skip_nested_artifacts_and_respect_page_size(tmp_path):
    from video_commerce.common.config import ObjectStorageConfig
    from video_commerce.data_plane.object_storage import ObjectStorage

    for name in ("a.mp4", "b.mp4", "c.mp4"):
        (tmp_path / name).write_bytes(b"video")
    nested = tmp_path / "content-features" / "content-1"
    nested.mkdir(parents=True)
    (nested / "features.json").write_bytes(b"{}")
    (tmp_path / "artifacts").mkdir()
    (tmp_path / "artifacts" / "model.pt").write_bytes(b"model")
    storage = ObjectStorage(
        ObjectStorageConfig(backend="local", download_dir=str(tmp_path / "dl"))
    )

    async def collect():
        return [
            page
            async for page in storage.iter_upload_object_pages(
                str(tmp_path), page_size=2
            )
        ]

    pages = asyncio.run(collect())

    assert [len(page) for page in pages] == [2, 1]
    assert sorted(item.uri for page in pages for item in page) == [
        str(tmp_path / name) for name in ("a.mp4", "b.mp4", "c.mp4")
    ]


def test_remote_upload_pages_use_delimiter_and_continuation(tmp_path):
    from video_commerce.common.config import ObjectStorageConfig
    from video_commerce.data_plane.object_storage import ObjectStorage

    calls = []

    class Client:
        def list_objects_v2(self, **kwargs):
            calls.append(kwargs)
            if "ContinuationToken" not in kwargs:
                return {
                    "Contents": [{"Key": "uploads/a.mp4", "Size": 1}],
                    "CommonPrefixes": [{"Prefix": "uploads/artifacts/"}],
                    "IsTruncated": True,
                    "NextContinuationToken": "next",
                }
            return {
                "Contents": [{"Key": "uploads/b.mp4", "Size": 2}],
                "IsTruncated": False,
            }

    storage = ObjectStorage(
        ObjectStorageConfig(
            backend="s3", bucket="bucket", prefix="uploads", download_dir=str(tmp_path)
        )
    )
    storage._client = Client()

    async def collect():
        return [
            [item.uri for item in page]
            async for page in storage.iter_upload_object_pages(
                "s3://bucket/uploads", page_size=1
            )
        ]

    assert asyncio.run(collect()) == [
        ["s3://bucket/uploads/a.mp4"],
        ["s3://bucket/uploads/b.mp4"],
    ]
    assert all(call["Delimiter"] == "/" for call in calls)
    assert all(call["Prefix"] == "uploads/" for call in calls)
    assert calls[1]["ContinuationToken"] == "next"


class RecordingObservability:
    def __init__(self):
        self.redrives = []
        self.errors = []
        self.outbox = []
        self.orphans = []

    def record_content_processing_redrives(self, outcome, count=1):
        self.redrives.append((outcome, count))

    def record_content_task_publisher_error(self, stage):
        self.errors.append(stage)

    def update_content_task_outbox(self, **kwargs):
        self.outbox.append(kwargs)

    def update_content_orphans(self, **kwargs):
        self.orphans.append(kwargs)


def _reaper_config(**overrides):
    values = {
        "content_outbox_batch_size": 10,
        "content_outbox_lease_seconds": 60,
        "content_outbox_retention_days": 7,
        "content_orphan_grace_seconds": 10,
        "content_processing_redrive_grace_seconds": 30,
        "content_processing_max_redrives": 3,
        "content_processing_reaper_interval_seconds": 15.0,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_reaper_passes_policy_to_store_and_counts_outcomes():
    class ReaperStore:
        def __init__(self):
            self.calls = []

        async def redrive_expired_content_processing_runs(self, **kwargs):
            self.calls.append(kwargs)
            return {"redriven": 2, "exhausted": 1, "superseded": 0}

    store = ReaperStore()
    observability = RecordingObservability()
    publisher = ContentTaskPublisher(
        system_store=store,
        kafka_manager=FakeKafka(),
        config=_reaper_config(),
        worker_id="publisher-1",
        observability=observability,
    )

    counts = asyncio.run(publisher.reap_expired_processing_runs())

    assert counts == {"redriven": 2, "exhausted": 1, "superseded": 0}
    assert store.calls == [
        {"grace_seconds": 30, "max_redrives": 3, "batch_size": 10}
    ]
    assert observability.redrives == [("redriven", 2), ("exhausted", 1)]


def test_upload_expiry_stage_expires_in_batches_with_the_grace_period():
    class ExpiryStore:
        def __init__(self, results):
            self.results = list(results)
            self.calls = []

        async def expire_direct_uploads(self, **kwargs):
            self.calls.append(kwargs)
            return self.results.pop(0)

    store = ExpiryStore([10, 10, 3])
    publisher = ContentTaskPublisher(
        system_store=store,
        kafka_manager=FakeKafka(),
        config=_reaper_config(),
        worker_id="publisher-1",
        direct_upload_grace_seconds=120,
    )

    assert asyncio.run(publisher.expire_direct_uploads()) == 23
    assert store.calls == [{"grace_seconds": 120, "batch_size": 10}] * 3
    assert ("upload_expiry", 60.0, publisher.expire_direct_uploads) in (
        publisher.maintenance_stages()
    )

    # A full batch every time stops after a bounded number of batches.
    from video_commerce.services.content_task_publisher.main import (
        UPLOAD_EXPIRY_MAX_BATCHES,
    )

    busy = ExpiryStore([10] * (UPLOAD_EXPIRY_MAX_BATCHES + 1))
    publisher.system_store = busy
    assert asyncio.run(publisher.expire_direct_uploads()) == (
        10 * UPLOAD_EXPIRY_MAX_BATCHES
    )


def test_publisher_loop_survives_failing_publishes_with_backoff(monkeypatch):
    from video_commerce.services.content_task_publisher import main as publisher_main

    class FlakyStore(FakeStore):
        def __init__(self, stop_event):
            super().__init__([])
            self.stop_event = stop_event
            self.claims = 0

        async def claim_content_task_outbox(self, **_kwargs):
            self.claims += 1
            if self.claims <= 2:
                raise RuntimeError("database unavailable")
            if self.claims >= 4:
                self.stop_event.set()
            return []

    delays = []

    async def exercise():
        stop_event = asyncio.Event()
        store = FlakyStore(stop_event)
        observability = RecordingObservability()
        publisher = ContentTaskPublisher(
            system_store=store,
            kafka_manager=FakeKafka(),
            config=_reaper_config(),
            worker_id="publisher-1",
            observability=observability,
        )

        async def record_wait(_stop_event, delay):
            delays.append(delay)

        monkeypatch.setattr(publisher_main, "_wait_or_stop", record_wait)
        await asyncio.wait_for(
            publisher_main.run_publisher_loop(
                publisher, stop_event, poll_seconds=0.25, observability=observability
            ),
            timeout=5,
        )
        return store, observability

    store, observability = asyncio.run(exercise())

    assert store.claims == 4
    assert observability.errors == ["publish", "publish"]
    # Failures back off exponentially from the poll interval, then reset.
    assert delays[:3] == [0.25, 0.5, 0.25]


def test_failing_or_slow_maintenance_never_delays_publishing():
    from video_commerce.services.content_task_publisher import main as publisher_main

    class MaintenanceStore(FakeStore):
        def __init__(self):
            super().__init__([])
            self.claims = 0
            self.reaps = 0
            self.prunes = 0

        async def claim_content_task_outbox(self, **_kwargs):
            self.claims += 1
            return []

        async def get_content_task_outbox_stats(self):
            raise RuntimeError("stats query failed")

        async def redrive_expired_content_processing_runs(self, **_kwargs):
            self.reaps += 1
            raise RuntimeError("reaper deadlock")

        async def prune_content_task_outbox(self, **_kwargs):
            self.prunes += 1
            return 0

    class SlowStorage:
        async def iter_upload_object_pages(self, _prefix, *, page_size):
            await asyncio.sleep(3600)
            yield []

    async def exercise():
        stop_event = asyncio.Event()
        store = MaintenanceStore()
        observability = RecordingObservability()
        publisher = ContentTaskPublisher(
            system_store=store,
            kafka_manager=FakeKafka(),
            object_storage=SlowStorage(),
            upload_prefixes=["s3://bucket/uploads"],
            config=_reaper_config(content_processing_reaper_interval_seconds=0.01),
            worker_id="publisher-1",
            observability=observability,
        )
        runner = asyncio.create_task(
            publisher_main.run_content_task_publisher(
                publisher, stop_event, poll_seconds=0.01, observability=observability
            )
        )
        await asyncio.sleep(0.3)
        stop_event.set()
        await asyncio.wait_for(runner, timeout=5)
        return store, observability

    store, observability = asyncio.run(exercise())

    # Publishing kept polling every 10ms while reconcile hung on S3 and the
    # reaper and stats stages failed on every pass.
    assert store.claims >= 10
    assert store.reaps >= 3
    assert store.prunes == 1
    assert "publish" not in observability.errors
    assert {"reaper", "outbox_stats"} <= set(observability.errors)


def test_failure_backoff_is_exponential_and_capped():
    from video_commerce.services.content_task_publisher.main import (
        failure_backoff_seconds,
    )

    assert failure_backoff_seconds(1, base_seconds=0.25) == 0.25
    assert failure_backoff_seconds(3, base_seconds=0.25) == 1.0
    assert failure_backoff_seconds(50, base_seconds=0.25) == 30.0


def test_upload_idempotency_migration_is_additive():
    migration = (
        Path(__file__).resolve().parents[1]
        / "migrations/postgres/013_content_upload_idempotency.sql"
    ).read_text(encoding="utf-8")

    assert "ADD COLUMN IF NOT EXISTS idempotency_key VARCHAR(128)" in migration
    assert "ADD COLUMN IF NOT EXISTS request_fingerprint" in migration
    assert "CREATE UNIQUE INDEX IF NOT EXISTS ux_content_jobs_user_idempotency_key" in (
        migration
    )
    assert "(COALESCE(user_id, ''))" in migration
    assert "ix_content_jobs_storage_path" in migration
    assert "ADD COLUMN IF NOT EXISTS redrive_count INTEGER NOT NULL DEFAULT 0" in (
        migration
    )
    assert "DROP " not in migration.upper()


def test_direct_upload_migration_is_additive():
    migration = (
        Path(__file__).resolve().parents[1]
        / "migrations/postgres/014_content_direct_upload.sql"
    ).read_text(encoding="utf-8")

    assert "ADD COLUMN IF NOT EXISTS declared_size_bytes BIGINT" in migration
    assert "ADD COLUMN IF NOT EXISTS declared_content_type VARCHAR(255)" in migration
    assert "ADD COLUMN IF NOT EXISTS upload_expires_at TIMESTAMPTZ" in migration
    assert "CREATE INDEX IF NOT EXISTS ix_content_jobs_awaiting_upload" in migration
    assert "WHERE status = 'awaiting_upload'" in migration
    assert "DROP " not in migration.upper()


async def _cleanup_content(store, content_ids):
    from sqlalchemy import text

    async with store.session_factory.begin() as session:
        for content_id in content_ids:
            for table in (
                "content_feature_artifacts",
                "content_processing_runs",
                "content_task_outbox",
                "content_jobs",
            ):
                await session.execute(
                    text(f"DELETE FROM {table} WHERE content_id=:id"),
                    {"id": content_id},
                )


def _postgres_store():
    database_url = os.environ.get("DATABASE_URL")
    if not database_url:
        import pytest

        pytest.skip("DATABASE_URL is required for Postgres reliability test")
    return SystemStore(
        DatabaseConfig(
            enable=True,
            url=database_url,
            auto_create_schema=True,
            enable_retention_cleanup=False,
        )
    )


async def _stage_published_task(store, content_id, **stage_kwargs):
    task = prepare_content_task(
        content_id=content_id,
        pipeline_version="pipeline-v1",
        storage_path=f"s3://uploads/{content_id}.mp4",
        filename="clip.mp4",
        user_id=stage_kwargs.get("user_id", "user-1"),
        priority="normal",
        request_id="request-1",
        timestamp=100.0,
    )
    await store.stage_content_task(
        task,
        filename="clip.mp4",
        storage_path=task.payload["file_path"],
        user_id=stage_kwargs.pop("user_id", "user-1"),
        priority="normal",
        request_id="request-1",
        **stage_kwargs,
    )
    claimed = await store.claim_content_task_outbox_event(
        task.event_id, worker_id="publisher-1", lease_seconds=60
    )
    assert claimed is not None
    assert await store.mark_content_task_outbox_published(
        task.event_id, worker_id="publisher-1"
    )
    return task


async def _expire_lease(store, content_id):
    """Simulate a dead worker: lease expired, task published before the lease."""
    from sqlalchemy import text

    async with store.session_factory.begin() as session:
        await session.execute(
            text(
                "UPDATE content_processing_runs "
                "SET lease_expires_at = now() - interval '5 minutes' "
                "WHERE content_id=:id"
            ),
            {"id": content_id},
        )
        await session.execute(
            text(
                "UPDATE content_task_outbox "
                "SET published_at = now() - interval '10 minutes' "
                "WHERE content_id=:id"
            ),
            {"id": content_id},
        )


def test_reaper_redrives_expired_lease_then_terminalizes_after_max():
    store = _postgres_store()

    async def exercise() -> None:
        content_id = f"content-reaper-{uuid.uuid4().hex}"
        await store.initialize()
        try:
            task = await _stage_published_task(store, content_id)
            claim = await store.claim_content_processing_run(
                content_id=content_id,
                pipeline_version="pipeline-v1",
                task_event_id=task.event_id,
                worker_id="worker-dead",
                lease_seconds=60,
            )
            assert claim["outcome"] == "acquired"
            # A live lease is never redriven.
            assert (
                await store.redrive_expired_content_processing_runs(
                    grace_seconds=0, max_redrives=1
                )
            )["redriven"] == 0
            # Duplicate delivery while the holder lives: lease_held (offset acked).
            assert (
                await store.claim_content_processing_run(
                    content_id=content_id,
                    pipeline_version="pipeline-v1",
                    task_event_id=task.event_id,
                    worker_id="worker-2",
                    lease_seconds=60,
                )
            )["outcome"] == "lease_held"

            await _expire_lease(store, content_id)
            assert (
                await store.redrive_expired_content_processing_runs(
                    grace_seconds=3600, max_redrives=1
                )
            )["redriven"] == 0
            assert await store.redrive_expired_content_processing_runs(
                grace_seconds=0, max_redrives=1
            ) == {"redriven": 1, "exhausted": 0, "superseded": 0}
            # Until republished and reclaimed the run is not redriven twice.
            assert (
                await store.redrive_expired_content_processing_runs(
                    grace_seconds=0, max_redrives=1
                )
            )["redriven"] == 0
            assert (await store.get_content_job(content_id))[
                "status"
            ] == "pending_publish"
            republished = await store.claim_content_task_outbox(
                worker_id="publisher-2", batch_size=10, lease_seconds=60
            )
            assert task.event_id in [row["event_id"] for row in republished]
            assert await store.mark_content_task_outbox_published(
                task.event_id, worker_id="publisher-2"
            )
            takeover = await store.claim_content_processing_run(
                content_id=content_id,
                pipeline_version="pipeline-v1",
                task_event_id=task.event_id,
                worker_id="worker-3",
                lease_seconds=60,
            )
            assert takeover["outcome"] == "acquired"

            # The second dead worker exhausts the redrive budget.
            await _expire_lease(store, content_id)
            assert await store.redrive_expired_content_processing_runs(
                grace_seconds=0, max_redrives=1
            ) == {"redriven": 0, "exhausted": 1, "superseded": 0}
            job = await store.get_content_job(content_id)
            assert job["status"] == "failed"
            assert "processing_attempts_exhausted" in job["error_message"]
            async with store.session_factory() as session:
                outbox = await session.get(ContentTaskOutbox, task.event_id)
                run = await session.get(
                    ContentProcessingRun, (content_id, "pipeline-v1")
                )
            assert outbox.terminal_reason == "processing_attempts_exhausted"
            assert outbox.terminal_at is not None
            assert run.status == "failed"
            assert run.redrive_count == 1
            terminal_claims = await store.claim_content_task_outbox(
                worker_id="publisher-3", batch_size=100, lease_seconds=60
            )
            assert task.event_id not in [row["event_id"] for row in terminal_claims]
        finally:
            await _cleanup_content(store, [content_id])
            await store.close()

    asyncio.run(exercise())


def test_upload_idempotency_key_is_unique_per_user_in_postgres():
    from video_commerce.data_plane.system_store import ContentIdempotencyKeyInUse

    store = _postgres_store()

    async def exercise() -> None:
        first_id = f"content-idem-{uuid.uuid4().hex}"
        second_id = f"content-idem-{uuid.uuid4().hex}"
        other_user_id = f"content-idem-{uuid.uuid4().hex}"
        anon_ids = [f"content-idem-{uuid.uuid4().hex}" for _ in range(2)]
        key = f"key-{uuid.uuid4().hex}"
        await store.initialize()
        try:
            await _stage_published_task(
                store,
                first_id,
                idempotency_key=key,
                request_fingerprint="sha256:abc:5",
            )
            import pytest

            with pytest.raises(ContentIdempotencyKeyInUse):
                await _stage_published_task(
                    store,
                    second_id,
                    idempotency_key=key,
                    request_fingerprint="sha256:def:5",
                )
            assert await store.get_content_job(second_id) is None
            existing = await store.get_content_job_by_idempotency_key(
                user_id="user-1", idempotency_key=key
            )
            assert existing["content_id"] == first_id
            assert existing["request_fingerprint"] == "sha256:abc:5"
            # Keys are scoped per user, and anonymous uploads are scoped too.
            await _stage_published_task(
                store,
                other_user_id,
                user_id="user-2",
                idempotency_key=key,
                request_fingerprint="sha256:abc:5",
            )
            await _stage_published_task(
                store,
                anon_ids[0],
                user_id=None,
                idempotency_key=key,
                request_fingerprint="sha256:abc:5",
            )
            with pytest.raises(ContentIdempotencyKeyInUse):
                await _stage_published_task(
                    store,
                    anon_ids[1],
                    user_id=None,
                    idempotency_key=key,
                    request_fingerprint="sha256:abc:5",
                )
            assert (
                await store.filter_referenced_storage_paths(
                    [f"s3://uploads/{first_id}.mp4", "s3://uploads/unknown.mp4"]
                )
            ) == {f"s3://uploads/{first_id}.mp4"}
        finally:
            await _cleanup_content(
                store, [first_id, second_id, other_user_id, *anon_ids]
            )
            await store.close()

    asyncio.run(exercise())


def test_reaper_ignores_renewing_run_and_uses_database_clock(monkeypatch):
    from video_commerce.data_plane import system_store as system_store_module

    store = _postgres_store()

    async def exercise() -> None:
        content_id = f"content-clock-{uuid.uuid4().hex}"
        await store.initialize()
        try:
            task = await _stage_published_task(store, content_id)
            # The application clock runs an hour behind the database: leases
            # must still be written with the database clock.
            monkeypatch.setattr(
                system_store_module,
                "_utc_now",
                lambda: datetime.now(timezone.utc) - timedelta(hours=1),
            )
            claim = await store.claim_content_processing_run(
                content_id=content_id,
                pipeline_version="pipeline-v1",
                task_event_id=task.event_id,
                worker_id="worker-1",
                lease_seconds=60,
            )
            assert claim["outcome"] == "acquired"
            assert await store.renew_content_processing_lease(
                content_id=content_id,
                pipeline_version="pipeline-v1",
                worker_id="worker-1",
                lease_seconds=60,
            )
            assert await store.assert_content_processing_lease(
                content_id=content_id,
                pipeline_version="pipeline-v1",
                worker_id="worker-1",
            )
            assert await store.redrive_expired_content_processing_runs(
                grace_seconds=0, max_redrives=3
            ) == {"redriven": 0, "exhausted": 0, "superseded": 0}
            async with store.session_factory() as session:
                run = await session.get(
                    ContentProcessingRun, (content_id, "pipeline-v1")
                )
            assert run.lease_expires_at > datetime.now(timezone.utc)
            assert await store.complete_content_processing_run(
                content_id=content_id,
                pipeline_version="pipeline-v1",
                worker_id="worker-1",
                features={"content_id": content_id, "visual_embedding": [0.1]},
                schema_version="temporal_multimodal_v2",
                artifact_uri=None,
                artifact_sha256=None,
            )
        finally:
            await _cleanup_content(store, [content_id])
            await store.close()

    asyncio.run(exercise())


def test_direct_upload_reserve_finalize_and_expire_in_postgres():
    from sqlalchemy import text

    from video_commerce.data_plane.system_store import (
        ContentIdempotencyKeyInUse,
        ContentUploadReservationLimit,
    )

    store = _postgres_store()
    user_id = f"direct-{uuid.uuid4().hex}"
    ids = [f"content-direct-{uuid.uuid4().hex}" for _ in range(5)]

    async def reserve(content_id, *, key=None, max_pending=2):
        return await store.reserve_direct_upload(
            content_id=content_id,
            filename="clip.mp4",
            user_id=user_id,
            priority="normal",
            request_id="request-1",
            incoming_uri=f"s3://bucket/uploads/incoming/{content_id}.mp4",
            declared_size_bytes=100,
            declared_content_type="video/mp4",
            upload_expires_at=time.time() + 900,
            max_pending_per_user=max_pending,
            complete_grace_seconds=3600,
            idempotency_key=key,
            request_fingerprint="v2:abc" if key else None,
        )

    def task_for(content_id):
        return prepare_content_task(
            content_id=content_id,
            pipeline_version="pipeline-v1",
            storage_path=f"s3://bucket/uploads/raw/{content_id}-1.mp4",
            filename="clip.mp4",
            user_id=user_id,
            priority="normal",
            request_id="request-2",
            timestamp=100.0,
        )

    async def exercise() -> None:
        await store.initialize()
        try:
            job = await reserve(ids[0], key="k1")
            assert job["status"] == "awaiting_upload"
            assert job["storage_path"] is None
            assert job["task_event_id"] is None
            assert job["declared_size_bytes"] == 100
            assert job["declared_content_type"] == "video/mp4"
            assert job["payload"]["incoming_uri"].endswith(f"{ids[0]}.mp4")
            assert abs(job["upload_expires_at"] - (time.time() + 900)) < 60
            stored = await store.get_content_job(ids[0])
            assert stored["upload_expires_at"] == pytest.approx(
                job["upload_expires_at"]
            )
            assert stored["request_fingerprint"] == "v2:abc"

            # The cap counts reservations until URL expiry plus grace (3600 s).
            await reserve(ids[1])
            with pytest.raises(ContentUploadReservationLimit):
                await reserve(ids[2])
            assert await store.get_content_job(ids[2]) is None

            async def expire_url(content_id, interval):
                async with store.session_factory.begin() as session:
                    await session.execute(
                        text(
                            "UPDATE content_jobs SET upload_expires_at = "
                            f"now() - interval '{interval}' WHERE content_id = :id"
                        ),
                        {"id": content_id},
                    )

            await expire_url(ids[1], "30 minutes")
            with pytest.raises(ContentUploadReservationLimit):
                await reserve(ids[2])
            await expire_url(ids[1], "2 hours")
            await reserve(ids[2])
            with pytest.raises(ContentIdempotencyKeyInUse):
                await reserve(ids[3], key="k1", max_pending=10)

            # Finalize stages the job and its outbox row once.
            task = task_for(ids[0])
            finalized, staged = await store.finalize_direct_upload(
                task, storage_path=task.payload["file_path"]
            )
            assert finalized is True
            assert staged["status"] == "pending_publish"
            assert staged["storage_path"] == task.payload["file_path"]
            assert staged["task_event_id"] == task.event_id
            claimed = await store.claim_content_task_outbox_event(
                task.event_id, worker_id="publisher-1", lease_seconds=60
            )
            assert claimed["file_path"] == task.payload["file_path"]
            assert await store.filter_referenced_storage_paths(
                [task.payload["file_path"]]
            ) == {task.payload["file_path"]}
            again, current = await store.finalize_direct_upload(
                task_for(ids[0]), storage_path="s3://bucket/uploads/raw/other.mp4"
            )
            assert again is False
            assert current["storage_path"] == task.payload["file_path"]
            assert await store.finalize_direct_upload(
                task_for(ids[4]), storage_path="s3://bucket/uploads/raw/x.mp4"
            ) == (False, None)

            # Expiry uses URL expiry plus grace, on the database clock.
            assert await store.expire_direct_uploads(grace_seconds=3600) >= 1
            assert (await store.get_content_job(ids[1]))["status"] == "upload_expired"
            assert (await store.get_content_job(ids[2]))["status"] == "awaiting_upload"
            assert (await store.get_content_job(ids[0]))["status"] == "pending_publish"
            late, expired = await store.finalize_direct_upload(
                task_for(ids[1]), storage_path="s3://bucket/uploads/raw/late.mp4"
            )
            assert late is False
            assert expired["status"] == "upload_expired"
            assert expired["storage_path"] is None
        finally:
            await _cleanup_content(store, ids)
            await store.close()

    asyncio.run(exercise())


def test_priority_lane_migration_is_additive():
    migration = (
        Path(__file__).resolve().parents[1]
        / "migrations/postgres/015_content_priority_lanes.sql"
    ).read_text(encoding="utf-8")

    assert (
        "ADD COLUMN IF NOT EXISTS priority_rank SMALLINT NOT NULL DEFAULT 1"
        in migration
    )
    assert "WHEN 'high' THEN 0 ELSE 2 END" in migration
    # Built without blocking uploads (the outbox takes inserts meanwhile).
    assert (
        "CREATE INDEX CONCURRENTLY IF NOT EXISTS ix_content_task_outbox_claim_order"
        in migration
    )
    assert "WHERE published_at IS NULL AND terminal_at IS NULL" in migration
    # Only tasks still waiting to be published are ranked.
    assert "WHERE published_at IS NULL\n  AND terminal_at IS NULL" in migration
    assert "DROP " not in migration.upper()


def test_outbox_rows_carry_the_task_priority_rank():
    columns = {column.key for column in inspect(ContentTaskOutbox).columns}
    assert "priority_rank" in columns
    for priority, rank in (("high", 0), ("normal", 1), ("low", 2), ("bogus", 1)):
        task = prepare_content_task(
            content_id="content-1",
            pipeline_version="pipeline-v1",
            storage_path="s3://uploads/content-1.mp4",
            filename="clip.mp4",
            user_id="user-1",
            priority=priority,
            request_id="request-1",
            timestamp=100.0,
        )
        assert task.priority_rank == rank


def _priority_task(content_id, priority):
    return prepare_content_task(
        content_id=content_id,
        pipeline_version="pipeline-v1",
        storage_path=f"s3://uploads/{content_id}.mp4",
        filename="clip.mp4",
        user_id="user-1",
        priority=priority,
        request_id="request-1",
        timestamp=100.0,
    )


async def _stage_priority_task(store, content_id, priority):
    task = _priority_task(content_id, priority)
    await store.stage_content_task(
        task,
        filename="clip.mp4",
        storage_path=task.payload["file_path"],
        user_id="user-1",
        priority=priority,
        request_id="request-1",
    )
    return task


def test_outbox_claims_higher_priority_tasks_first():
    from sqlalchemy import select

    store = _postgres_store()

    async def exercise() -> None:
        suffix = uuid.uuid4().hex
        ids = {
            name: f"content-rank-{name}-{suffix}"
            for name in ("low", "normal", "high", "direct")
        }
        await store.initialize()
        try:
            for priority in ("low", "normal", "high"):
                await _stage_priority_task(store, ids[priority], priority)
            # A high direct upload finalized last still claims before normal.
            await store.reserve_direct_upload(
                content_id=ids["direct"],
                filename="clip.mp4",
                user_id="user-1",
                priority="high",
                request_id="request-1",
                incoming_uri=f"s3://uploads/incoming/{ids['direct']}.mp4",
                declared_size_bytes=5,
                declared_content_type="video/mp4",
                upload_expires_at=time.time() + 900,
                max_pending_per_user=5,
                complete_grace_seconds=3600,
            )
            direct = _priority_task(ids["direct"], "high")
            finalized, _ = await store.finalize_direct_upload(
                direct, storage_path=direct.payload["file_path"]
            )
            assert finalized is True

            async with store.session_factory() as session:
                ranks = dict(
                    (
                        await session.execute(
                            select(
                                ContentTaskOutbox.content_id,
                                ContentTaskOutbox.priority_rank,
                            ).where(ContentTaskOutbox.content_id.in_(ids.values()))
                        )
                    ).all()
                )
            assert ranks == {
                ids["high"]: 0,
                ids["direct"]: 0,
                ids["normal"]: 1,
                ids["low"]: 2,
            }

            claimed = await store.claim_content_task_outbox(
                worker_id=f"publisher-{suffix}", batch_size=1000, lease_seconds=60
            )
            ours = [
                event["content_id"]
                for event in claimed
                if event["content_id"] in ids.values()
            ]
            assert ours == [ids["high"], ids["direct"], ids["normal"], ids["low"]]
        finally:
            await _cleanup_content(store, list(ids.values()))
            await store.close()

    asyncio.run(exercise())


def test_late_publish_mark_does_not_move_a_started_job_back_to_queued():
    store = _postgres_store()

    async def exercise() -> None:
        content_id = f"content-late-mark-{uuid.uuid4().hex}"
        await store.initialize()
        try:
            task = await _stage_priority_task(store, content_id, "high")
            assert await store.claim_content_task_outbox_event(
                task.event_id, worker_id="publisher-1", lease_seconds=60
            )
            # Kafka acked the publish and a worker started before the mark.
            run = await store.claim_content_processing_run(
                content_id=content_id,
                pipeline_version="pipeline-v1",
                task_event_id=task.event_id,
                worker_id="worker-1",
                lease_seconds=60,
            )
            assert run["outcome"] == "acquired"
            assert run["attempts"] == 1
            assert await store.mark_content_task_outbox_published(
                task.event_id, worker_id="publisher-1"
            )
            assert (await store.get_content_job(content_id))["status"] == "processing"

            assert await store.fail_content_processing_run(
                content_id=content_id,
                pipeline_version="pipeline-v1",
                worker_id="worker-1",
                error="retry",
            )
            retry = await store.claim_content_processing_run(
                content_id=content_id,
                pipeline_version="pipeline-v1",
                task_event_id=task.event_id,
                worker_id="worker-1",
                lease_seconds=60,
            )
            assert retry["attempts"] == 2
        finally:
            await _cleanup_content(store, [content_id])
            await store.close()

    asyncio.run(exercise())


def test_oldest_queued_age_is_reported_per_priority():
    from sqlalchemy import text

    store = _postgres_store()

    async def exercise() -> None:
        content_id = f"content-queued-{uuid.uuid4().hex}"
        await store.initialize()
        try:
            task = await _stage_priority_task(store, content_id, "high")
            assert await store.claim_content_task_outbox_event(
                task.event_id, worker_id="publisher-1", lease_seconds=60
            )
            assert await store.mark_content_task_outbox_published(
                task.event_id, worker_id="publisher-1"
            )
            assert (await store.get_content_job(content_id))["status"] == "queued"
            async with store.session_factory.begin() as session:
                await session.execute(
                    text(
                        "UPDATE content_jobs "
                        "SET updated_at = now() - interval '400 seconds' "
                        "WHERE content_id = :id"
                    ),
                    {"id": content_id},
                )

            ages = await store.get_content_oldest_queued_seconds()

            assert set(ages) == {"high", "normal", "low"}
            assert ages["high"] >= 400
        finally:
            await _cleanup_content(store, [content_id])
            await store.close()

    asyncio.run(exercise())


def test_a_queued_job_whose_run_completed_is_not_waiting():
    from sqlalchemy import text

    store = _postgres_store()

    async def exercise() -> None:
        content_id = f"content-done-queued-{uuid.uuid4().hex}"
        await store.initialize()
        try:
            task = await _stage_priority_task(store, content_id, "high")
            run = await store.claim_content_processing_run(
                content_id=content_id,
                pipeline_version="pipeline-v1",
                task_event_id=task.event_id,
                worker_id="worker-1",
                lease_seconds=60,
            )
            assert run["outcome"] == "acquired"
            assert await store.complete_content_processing_run(
                content_id=content_id,
                pipeline_version="pipeline-v1",
                worker_id="worker-1",
                features={"content_id": content_id, "visual_embedding": [0.1]},
                schema_version="temporal_multimodal_v2",
                artifact_uri=None,
                artifact_sha256=None,
            )
            # Marked queued after the run finished (a publish acknowledged
            # before the mark was fixed, or a task republished by hand).
            async with store.session_factory.begin() as session:
                await session.execute(
                    text(
                        "UPDATE content_jobs SET status = 'queued', "
                        "updated_at = now() - interval '100000 seconds' "
                        "WHERE content_id = :id"
                    ),
                    {"id": content_id},
                )

            # Not counted as a task waiting for a worker ...
            assert (await store.get_content_oldest_queued_seconds())["high"] < 100000

            # ... and finished when the task is delivered again.
            redelivered = await store.claim_content_processing_run(
                content_id=content_id,
                pipeline_version="pipeline-v1",
                task_event_id=task.event_id,
                worker_id="worker-2",
                lease_seconds=60,
            )
            assert redelivered["outcome"] == "completed"
            assert (await store.get_content_job(content_id))["status"] == "completed"
        finally:
            await _cleanup_content(store, [content_id])
            await store.close()

    asyncio.run(exercise())


def test_feature_backfills_select_only_missing_or_outdated_features():
    store = _postgres_store()

    async def exercise() -> None:
        suffix = uuid.uuid4().hex
        ids = {
            name: f"content-backfill-{name}-{suffix}"
            for name in ("none", "v1", "v2", "v3")
        }
        await store.initialize()
        try:
            for name, content_id in ids.items():
                await store.update_content_job_status(
                    content_id,
                    "completed",
                    storage_path=f"s3://uploads/raw/{content_id}.mp4",
                )
                if name != "none":
                    await store.upsert_content_feature_artifact(
                        content_id,
                        {"content_id": content_id},
                        schema_version=f"temporal_multimodal_{name}",
                    )

            async def selected(**kwargs):
                jobs = await store.list_content_jobs_missing_feature_artifact(
                    limit=1000, **kwargs
                )
                return {job["content_id"] for job in jobs} & set(ids.values())

            # The temporal backfill: v3 rows already have the temporal fields.
            assert await selected() == {ids["none"], ids["v1"]}
            below_v3 = {ids["none"], ids["v1"], ids["v2"]}
            assert (
                await selected(current_schema_versions=("temporal_multimodal_v3",))
                == below_v3
            )
            assert (
                await selected(current_schema_versions="temporal_multimodal_v3")
                == below_v3
            )
        finally:
            await _cleanup_content(store, list(ids.values()))
            await store.close()

    asyncio.run(exercise())


def test_visual_backfill_selects_only_features_it_can_upgrade():
    store = _postgres_store()

    async def exercise() -> None:
        suffix = uuid.uuid4().hex
        # name: (job status, schema version or None, artifact sha256)
        rows = {
            "no-features": ("completed", None, None),
            "v1": ("completed", "temporal_multimodal_v1", "sha-v1"),
            "v2": ("completed", "temporal_multimodal_v2", "sha-v2"),
            "v2-no-artifact": ("completed", "temporal_multimodal_v2", None),
            "v2-empty-artifact": ("completed", "temporal_multimodal_v2", ""),
            "v2-reprocessing": ("processing", "temporal_multimodal_v2", "sha-r"),
            "v3": ("completed", "temporal_multimodal_v3", "sha-v3"),
        }
        ids = {name: f"visual-{name}-{suffix}" for name in rows}  # <= 64 chars
        await store.initialize()
        try:
            # Oldest first: the rows it cannot upgrade come before the v2 row.
            for name, (status, schema_version, sha256) in rows.items():
                content_id = ids[name]
                await store.update_content_job_status(
                    content_id, status, storage_path=f"s3://uploads/raw/{content_id}.mp4"
                )
                if schema_version is not None:
                    features = {"content_id": content_id}
                    if sha256 is not None:
                        features["artifact_sha256"] = sha256
                    await store.upsert_content_feature_artifact(
                        content_id, features, schema_version=schema_version
                    )

            selected = await store.list_content_jobs_with_feature_artifact_schema(
                ("temporal_multimodal_v2",), limit=1000
            )
            assert [
                job for job in selected if job["content_id"] in set(ids.values())
            ] == [{"content_id": ids["v2"], "schema_version": "temporal_multimodal_v2"}]
            with pytest.raises(ValueError):
                await store.list_content_jobs_with_feature_artifact_schema(())
        finally:
            await _cleanup_content(store, list(ids.values()))
            await store.close()

    asyncio.run(exercise())


def test_postgres_keeps_a_serving_view_of_features_with_a_v4_artifact():
    store = _postgres_store()

    def full(content_id, artifact_schema_version):
        return {
            "content_id": content_id,
            "visual_embedding": [0.5],
            "frame_embeddings": [[0.1, 0.2]],
            "frame_timestamps_seconds": [0.0],
            "ocr_tracks": [{"text": "SALE", "text_embedding": [0.3]}],
            "audio_features": {
                "has_audio": True,
                "asr_segments": [{"text": "hi", "text_embedding": [0.4]}],
            },
            "artifact_uri": f"s3://bucket/{content_id}.npz",
            "artifact_sha256": "a" * 64,
            "artifact_schema_version": artifact_schema_version,
            "artifact_created_at": 1.0,
        }

    async def exercise() -> None:
        suffix = uuid.uuid4().hex[:12]
        upserted = f"view-upsert-{suffix}"
        completed = f"view-complete-{suffix}"
        whole = f"view-whole-{suffix}"
        await store.initialize()
        try:
            await store.upsert_content_feature_artifact(
                upserted,
                full(upserted, "content_feature_artifact_v4"),
                schema_version="temporal_multimodal_v3",
            )
            await store.upsert_content_feature_artifact(
                whole,
                full(whole, "content_feature_artifact_v3"),
                schema_version="temporal_multimodal_v3",
            )
            task = await _stage_published_task(store, completed)
            claim = await store.claim_content_processing_run(
                content_id=completed,
                pipeline_version="pipeline-v1",
                task_event_id=task.event_id,
                worker_id="worker-1",
                lease_seconds=60,
            )
            assert claim["outcome"] == "acquired"
            assert await store.complete_content_processing_run(
                content_id=completed,
                pipeline_version="pipeline-v1",
                worker_id="worker-1",
                features=full(completed, "content_feature_artifact_v4"),
                schema_version="temporal_multimodal_v3",
                artifact_uri=f"s3://bucket/{completed}.npz",
                artifact_sha256="a" * 64,
            )

            for content_id in (upserted, completed):
                row = await store.get_content_feature_artifact(content_id)
                assert row["heavy_fields_externalized"] is True
                assert row["frame_embeddings"] == []
                assert row["frame_timestamps_seconds"] == []
                assert row["ocr_tracks"] == [{"text": "SALE"}]
                assert row["audio_features"]["asr_segments"] == [{"text": "hi"}]
                assert row["visual_embedding"] == [0.5]
                assert row["artifact_sha256"] == "a" * 64
            # A JSON artifact: the row keeps the full features.
            assert (await store.get_content_feature_artifact(whole)) == full(
                whole, "content_feature_artifact_v3"
            )
        finally:
            await _cleanup_content(store, [upserted, completed, whole])
            await store.close()

    asyncio.run(exercise())


def test_postgres_lists_whole_rows_and_replaces_only_the_checked_artifact():
    store = _postgres_store()

    def full(content_id, sha, schema="content_feature_artifact_v3", **extra):
        return {
            "content_id": content_id,
            "visual_embedding": [0.5],
            "frame_embeddings": [[0.1, 0.2]],
            "frame_timestamps_seconds": [0.0],
            "ocr_tracks": [{"text": "SALE", "text_embedding": [0.3]}],
            "artifact_uri": f"s3://bucket/{content_id}/{sha}",
            "artifact_sha256": sha,
            "artifact_schema_version": schema,
            "artifact_created_at": 1.0,
            **extra,
        }

    async def exercise() -> None:
        prefix = f"slim-{uuid.uuid4().hex[:12]}-"
        ids = {name: prefix + name for name in ("a", "b", "c", "d", "e")}
        await store.initialize()
        try:
            await store.upsert_content_feature_artifact(
                ids["a"],
                full(ids["a"], "1" * 64),
                schema_version="temporal_multimodal_v3",
            )
            # Stored as a view: listed no more.
            await store.upsert_content_feature_artifact(
                ids["b"],
                full(ids["b"], "2" * 64, "content_feature_artifact_v4"),
                schema_version="temporal_multimodal_v3",
            )
            # Whole, saying so explicitly.
            await store.upsert_content_feature_artifact(
                ids["c"],
                full(ids["c"], "3" * 64, heavy_fields_externalized=False),
                schema_version="temporal_multimodal_v3",
            )
            # Whole without an artifact: listed, for the caller to report.
            await store.upsert_content_feature_artifact(
                ids["d"],
                {"content_id": ids["d"], "visual_embedding": [0.5]},
                schema_version="temporal_multimodal_v2",
            )
            await store.upsert_content_feature_artifact(
                ids["e"],
                full(ids["e"], "5" * 64),
                schema_version="temporal_multimodal_v3",
            )

            listed = await store.list_whole_content_feature_ids(after=prefix, limit=4)
            assert listed == [ids["a"], ids["c"], ids["d"], ids["e"]]
            page = await store.list_whole_content_feature_ids(after=prefix, limit=2)
            assert page == [ids["a"], ids["c"]]
            rest = await store.list_whole_content_feature_ids(after=page[-1], limit=2)
            assert rest == [ids["d"], ids["e"]]

            slimmed = full(ids["a"], "f" * 64, "content_feature_artifact_v4")
            # The row references another artifact now: left as it is.
            assert not await store.replace_content_feature_artifact(
                ids["a"],
                slimmed,
                schema_version="temporal_multimodal_v3",
                expected_artifact_sha256="0" * 64,
            )
            assert await store.get_content_feature_artifact(ids["a"]) == full(
                ids["a"], "1" * 64
            )
            assert not await store.replace_content_feature_artifact(
                prefix + "missing",
                slimmed,
                schema_version="temporal_multimodal_v3",
                expected_artifact_sha256="1" * 64,
            )
            assert await store.replace_content_feature_artifact(
                ids["a"],
                slimmed,
                schema_version="temporal_multimodal_v3",
                expected_artifact_sha256="1" * 64,
            )
            row = await store.get_content_feature_artifact(ids["a"])
            assert row["heavy_fields_externalized"] is True
            assert row["artifact_sha256"] == "f" * 64
            assert row["frame_embeddings"] == []
            assert row["ocr_tracks"] == [{"text": "SALE"}]
            assert row["visual_embedding"] == [0.5]
            remaining = await store.list_whole_content_feature_ids(
                after=prefix, limit=4
            )
            assert remaining[:3] == [ids["c"], ids["d"], ids["e"]]
        finally:
            await _cleanup_content(store, [*ids.values(), prefix + "missing"])
            await store.close()

    asyncio.run(exercise())
