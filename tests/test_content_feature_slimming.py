"""Slimming rows written before npz: scripts/slim_content_feature_rows.py and
FeatureStore.replace_cached_content_features."""

import asyncio
import json
import os
import uuid
from types import SimpleNamespace

import numpy as np
import pytest
from redis.exceptions import WatchError

from video_commerce.common.cache_codec import pack_cache_payload, unpack_cache_payload
from video_commerce.common.config import CacheConfig, ObjectStorageConfig, RedisConfig
from video_commerce.common.models import (
    AudioFeatures,
    ContentFeatures,
    content_serving_view,
    content_serving_view_fields,
)
from video_commerce.data_plane.feature_store import FeatureStore
from video_commerce.data_plane.object_storage import ObjectStorage
from video_commerce.ml.content_artifacts import (
    content_artifact_reference,
    load_content_feature_artifact,
    publish_content_feature_artifact,
)
from video_commerce.ml.temporal_multimodal import pack_content_features


def _row(seed, width):
    """Model outputs are float32, so artifact values are float32 values."""
    return (
        np.random.default_rng(seed).standard_normal(width).astype(np.float32).tolist()
    )


def _full(content_id, *, seed=0):
    return ContentFeatures(
        content_id=content_id,
        visual_embedding=_row(seed + 1, 512),
        frame_embeddings=[_row(seed + 10 + index, 512) for index in range(2)],
        frame_timestamps_seconds=[0.0, 1.5],
        multimodal_schema_version="temporal_multimodal_v3",
        ocr_tracks=[
            {
                "text": "SALE",
                "first_seen_seconds": 0.0,
                "last_seen_seconds": 1.0,
                "text_embedding": _row(seed + 20, 384),
            },
            {"text": "no embedding", "first_seen_seconds": 1.0},
        ],
        audio_features=AudioFeatures(
            has_audio=True,
            transcription_status="completed",
            asr_segments=[
                {
                    "text": "hello",
                    "start_seconds": 0.0,
                    "end_seconds": 1.0,
                    "text_embedding": _row(seed + 30, 384),
                }
            ],
        ),
        created_at=1000.0 + seed,
    )


def _as_stored(features):
    """A field dict as Postgres JSON gives it back."""
    return json.loads(
        json.dumps(features.dict() if hasattr(features, "dict") else features)
    )


class FakeRedis:
    """What the content features need, including a WATCH transaction."""

    def __init__(self):
        self.data = {}
        self.ttls = {}
        self.versions = {}
        # Runs as a transaction executes: another writer getting in between.
        self.before_exec = None

    def write(self, key, value, ttl=None, *, keepttl=False):
        self.data[key] = value
        if not keepttl:
            self.ttls[key] = ttl
        self.versions[key] = self.versions.get(key, 0) + 1

    async def setex(self, key, ttl, value):
        self.write(key, value, ttl)

    async def get(self, key):
        return self.data.get(key)

    async def scan_iter(self, match=None, count=None):
        prefix = (match or "").rstrip("*")
        for key in list(self.data):
            if key.startswith(prefix):
                yield key

    def pipeline(self, transaction=True):
        assert transaction
        return FakePipeline(self)


class FakePipeline:
    def __init__(self, redis):
        self.redis = redis
        self.watched = {}
        self.queued = None

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc_info):
        self.watched = {}
        return False

    async def watch(self, *keys):
        for key in keys:
            self.watched[key] = self.redis.versions.get(key, 0)

    async def get(self, key):
        return await self.redis.get(key)

    def multi(self):
        self.queued = []

    def set(self, key, value, xx=False, keepttl=False):
        assert self.queued is not None, "SET outside MULTI runs at once"
        self.queued.append((key, value, xx, keepttl))
        return self

    async def execute(self):
        if self.redis.before_exec is not None:
            hook, self.redis.before_exec = self.redis.before_exec, None
            await hook()
        for key, version in self.watched.items():
            if self.redis.versions.get(key, 0) != version:
                raise WatchError("Watched variable changed.")
        results = []
        for key, value, xx, keepttl in self.queued:
            if xx and key not in self.redis.data:
                results.append(None)
                continue
            self.redis.write(key, value, keepttl=keepttl)
            results.append(True)
        return results


def _feature_store():
    store = FeatureStore(RedisConfig(), CacheConfig())
    store.redis_client = FakeRedis()
    return store


def _storage(tmp_path):
    return ObjectStorage(
        ObjectStorageConfig(backend="local", download_dir=str(tmp_path / "objects"))
    )


def _objects(tmp_path):
    return sorted(path for path in (tmp_path / "objects").rglob("*") if path.is_file())


def _cached(feature_store, content_id):
    raw = feature_store.redis_client.data.get(f"cf:{content_id}")
    return None if raw is None else unpack_cache_payload(raw, "content_features")


async def _published(storage, content_id, artifact_format="npz"):
    return await publish_content_feature_artifact(
        storage, _full(content_id), artifact_format=artifact_format
    )


# --- Replacing cached features ------------------------------------------------


def test_cached_features_are_replaced_by_the_view_keeping_their_ttl(tmp_path):
    storage = _storage(tmp_path)
    feature_store = _feature_store()
    redis = feature_store.redis_client
    old = asyncio.run(_published(storage, "video-1", "json"))
    new = asyncio.run(_published(storage, "video-1"))
    asyncio.run(feature_store.store_content_features("video-1", old))
    redis.ttls["cf:video-1"] = 1234  # what is left of the entry's TTL
    keys = set(redis.data)

    outcome = asyncio.run(
        feature_store.replace_cached_content_features(
            "video-1", new, expected_artifact_sha256=old.artifact_sha256
        )
    )

    assert outcome == "replaced"
    assert _cached(feature_store, "video-1") == content_serving_view(new).dict()
    assert redis.ttls["cf:video-1"] == 1234
    # Only the features changed: the content status was not touched.
    assert set(redis.data) == keys
    assert feature_store._content_features_memory_cache["video-1"] == (
        content_serving_view(new)
    )


def test_cached_features_of_another_artifact_are_left_alone(tmp_path):
    storage = _storage(tmp_path)
    feature_store = _feature_store()
    redis = feature_store.redis_client
    old = asyncio.run(_published(storage, "video-1", "json"))
    new = asyncio.run(_published(storage, "video-1"))
    reprocessed = asyncio.run(
        publish_content_feature_artifact(
            storage, _full("video-1", seed=5), artifact_format="npz"
        )
    )

    def replace():
        return asyncio.run(
            feature_store.replace_cached_content_features(
                "video-1", new, expected_artifact_sha256=old.artifact_sha256
            )
        )

    # Already the view of the new archive, e.g. re-projected from Postgres.
    asyncio.run(feature_store.store_content_features("video-1", new))
    cached = redis.data["cf:video-1"]
    assert replace() == "current"
    assert redis.data["cf:video-1"] == cached
    asyncio.run(feature_store.store_content_features("video-1", reprocessed))
    cached = redis.data["cf:video-1"]
    assert replace() == "other"
    assert redis.data["cf:video-1"] == cached
    redis.data["cf:video-1"] = b"not a cache payload"
    assert replace() == "other"
    assert redis.data["cf:video-1"] == b"not a cache payload"
    del redis.data["cf:video-1"]
    assert replace() == "missing"
    assert "cf:video-1" not in redis.data
    with pytest.raises(ValueError, match="expected_artifact_sha256"):
        asyncio.run(
            feature_store.replace_cached_content_features(
                "video-1", new, expected_artifact_sha256=None
            )
        )


def test_an_entry_that_expires_before_the_write_is_not_recreated(tmp_path):
    """Before Redis 6.0.9 an expiring key does not abort a watched EXEC."""
    storage = _storage(tmp_path)
    feature_store = _feature_store()
    redis = feature_store.redis_client
    old = asyncio.run(_published(storage, "video-1", "json"))
    new = asyncio.run(_published(storage, "video-1"))
    asyncio.run(feature_store.store_content_features("video-1", old))

    async def expire_without_aborting():
        del redis.data["cf:video-1"]

    redis.before_exec = expire_without_aborting
    outcome = asyncio.run(
        feature_store.replace_cached_content_features(
            "video-1", new, expected_artifact_sha256=old.artifact_sha256
        )
    )

    assert outcome == "missing"
    assert "cf:video-1" not in redis.data


def test_a_failed_transaction_that_left_the_old_features_raises(tmp_path):
    storage = _storage(tmp_path)
    feature_store = _feature_store()
    redis = feature_store.redis_client
    old = asyncio.run(_published(storage, "video-1", "json"))
    new = asyncio.run(_published(storage, "video-1"))
    asyncio.run(feature_store.store_content_features("video-1", old))
    cached = redis.data["cf:video-1"]

    async def connection_drops():
        # What redis-py raises for a dropped connection while watching.
        raise WatchError(
            "A ConnectionError occurred on while watching one or more keys"
        )

    redis.before_exec = connection_drops
    with pytest.raises(RuntimeError, match="still holds the old features"):
        asyncio.run(
            feature_store.replace_cached_content_features(
                "video-1", new, expected_artifact_sha256=old.artifact_sha256
            )
        )
    assert redis.data["cf:video-1"] == cached


def test_features_cached_meanwhile_are_not_overwritten(tmp_path):
    storage = _storage(tmp_path)
    feature_store = _feature_store()
    redis = feature_store.redis_client
    old = asyncio.run(_published(storage, "video-1", "json"))
    new = asyncio.run(_published(storage, "video-1"))
    reprocessed = asyncio.run(
        publish_content_feature_artifact(
            storage, _full("video-1", seed=5), artifact_format="npz"
        )
    )
    asyncio.run(feature_store.store_content_features("video-1", old))

    async def worker_stores_reprocessed_features():
        await feature_store.store_content_features("video-1", reprocessed)

    redis.before_exec = worker_stores_reprocessed_features
    outcome = asyncio.run(
        feature_store.replace_cached_content_features(
            "video-1", new, expected_artifact_sha256=old.artifact_sha256
        )
    )

    assert outcome == "other"
    assert _cached(feature_store, "video-1")["artifact_sha256"] == (
        reprocessed.artifact_sha256
    )


# Read at import, before any test runs: Config() writes *_FILE secrets into
# os.environ, so a test that sets REDIS_PASSWORD_FILE can leave a
# REDIS_PASSWORD behind for the tests after it.
_REDIS_ENV = {
    name: os.environ.get(name)
    for name in ("REDIS_HOST", "REDIS_PORT", "REDIS_DB", "REDIS_PASSWORD")
}
if not _REDIS_ENV["REDIS_PASSWORD"] and os.environ.get("REDIS_PASSWORD_FILE"):
    with open(os.environ["REDIS_PASSWORD_FILE"], encoding="utf-8") as _handle:
        _REDIS_ENV["REDIS_PASSWORD"] = _handle.read().strip()


def test_replacing_cached_features_in_redis(tmp_path):
    """The WATCH transaction against a real Redis (6.0 or later)."""
    if not _REDIS_ENV["REDIS_HOST"]:
        pytest.skip("REDIS_HOST is required for the Redis test")
    redis_config = RedisConfig(
        host=_REDIS_ENV["REDIS_HOST"],
        port=int(_REDIS_ENV["REDIS_PORT"] or 6379),
        db=int(_REDIS_ENV["REDIS_DB"] or 0),
        password=_REDIS_ENV["REDIS_PASSWORD"] or None,
    )

    storage = _storage(tmp_path)
    content_id = f"slim-test-{uuid.uuid4().hex}"
    key = f"cf:{content_id}"
    old = asyncio.run(_published(storage, content_id, "json"))
    new = asyncio.run(_published(storage, content_id))

    async def exercise():
        feature_store = FeatureStore(redis_config, CacheConfig())
        # Not initialize(): it seeds default data.
        client = feature_store._build_redis_client(cache_role=False)
        other = feature_store._build_redis_client(cache_role=False)
        feature_store.redis_client = client
        try:
            assert (
                await feature_store.replace_cached_content_features(
                    content_id, new, expected_artifact_sha256=old.artifact_sha256
                )
                == "missing"
            )
            await client.setex(
                key, 600, pack_cache_payload("content_features", old.dict())
            )
            assert (
                await feature_store.replace_cached_content_features(
                    content_id, new, expected_artifact_sha256=old.artifact_sha256
                )
                == "replaced"
            )
            cached = unpack_cache_payload(await client.get(key), "content_features")
            assert cached == content_serving_view(new).dict()
            assert 0 < await client.pttl(key) <= 600_000
            # Now holding the view: nothing more to do.
            assert (
                await feature_store.replace_cached_content_features(
                    content_id, new, expected_artifact_sha256=old.artifact_sha256
                )
                == "current"
            )

            # A writer between the check and EXEC aborts the transaction.
            pipeline = client.pipeline
            interference = []

            def pipeline_with_a_writer(*args, **kwargs):
                pipe = pipeline(*args, **kwargs)
                execute = pipe.execute

                async def execute_after_a_write(*exec_args, **exec_kwargs):
                    await interference.pop()()
                    return await execute(*exec_args, **exec_kwargs)

                pipe.execute = execute_after_a_write
                return pipe

            client.pipeline = pipeline_with_a_writer
            for write, outcome, left in (
                (lambda: other.set(key, b"newer", keepttl=True), "other", b"newer"),
                # Gone, e.g. expired: not recreated.
                (lambda: other.delete(key), "missing", None),
            ):
                await client.setex(
                    key, 600, pack_cache_payload("content_features", old.dict())
                )
                interference.append(write)
                assert (
                    await feature_store.replace_cached_content_features(
                        content_id, new, expected_artifact_sha256=old.artifact_sha256
                    )
                    == outcome
                )
                assert await client.get(key) == left
        finally:
            await other.delete(key)
            await other.close()
            await client.close()

    asyncio.run(exercise())


# --- The slimming script --------------------------------------------------------


class FakeSystemStore:
    """content_feature_artifacts: the projection and the compare-and-set."""

    enabled = True

    def __init__(self):
        self.rows = {}
        # Runs before a replace: a worker storing reprocessed features.
        self.before_replace = None
        self.closed = False

    async def initialize(self):
        return None

    async def close(self):
        self.closed = True

    async def get_content_feature_artifact(self, content_id, *, hot_path=False):
        row = self.rows.get(content_id)
        return json.loads(json.dumps(row)) if row is not None else None

    async def list_whole_content_feature_ids(self, *, after=None, limit=100):
        return sorted(
            content_id
            for content_id, row in self.rows.items()
            if not row.get("heavy_fields_externalized")
            and (after is None or content_id > after)
        )[:limit]

    async def replace_content_feature_artifact(
        self, content_id, features, *, schema_version, expected_artifact_sha256
    ):
        if self.before_replace is not None:
            await self.before_replace()
        row = self.rows.get(content_id)
        if row is None or row.get("artifact_sha256") != expected_artifact_sha256:
            return False
        self.rows[content_id] = _as_stored(content_serving_view_fields(features))
        return True


def _patch_script(
    monkeypatch,
    slim,
    *,
    store,
    storage,
    feature_store,
    artifact_format="npz",
    backend="s3",
    trimodal=False,
):
    async def no_op():
        return None

    feature_store.initialize = no_op
    feature_store.close = no_op
    monkeypatch.setattr(
        slim,
        "Config",
        lambda: SimpleNamespace(
            model_config=SimpleNamespace(content_artifact_format=artifact_format),
            object_storage_config=SimpleNamespace(backend=backend),
            ranking_config=SimpleNamespace(trimodal_enabled=trimodal),
            database_config=None,
            redis_config=None,
            cache_config=None,
        ),
    )
    monkeypatch.setattr(slim, "ObjectStorage", lambda _config: storage)
    monkeypatch.setattr(slim, "SystemStore", lambda _config: store)
    monkeypatch.setattr(slim, "FeatureStore", lambda *_args: feature_store)


def _store_whole(store, feature_store, storage, content_id, *, seed=0):
    """A row and Redis entry as written before npz: whole, with a JSON artifact."""
    published = asyncio.run(
        publish_content_feature_artifact(
            storage, _full(content_id, seed=seed), artifact_format="json"
        )
    )
    store.rows[content_id] = _as_stored(published)
    asyncio.run(feature_store.store_content_features(content_id, published))
    return published


def _run(slim, capsys, **kwargs):
    code = asyncio.run(slim.run(**{"limit": None, "apply": True, **kwargs}))
    return code, json.loads(capsys.readouterr().out)


def _lineage(features):
    return {
        "artifact_uri": features.artifact_uri,
        "artifact_sha256": features.artifact_sha256,
        "artifact_schema_version": features.artifact_schema_version,
        "artifact_created_at": features.artifact_created_at,
    }


def test_slimming_stores_a_checked_row_as_a_serving_view(monkeypatch, tmp_path, capsys):
    from scripts import slim_content_feature_rows as slim

    storage = _storage(tmp_path)
    store = FakeSystemStore()
    feature_store = _feature_store()
    old = _store_whole(store, feature_store, storage, "video-1")
    # An artifact creation time other than the extraction time.
    store.rows["video-1"]["artifact_created_at"] = 1500.0
    feature_store.redis_client.ttls["cf:video-1"] = 1234
    _patch_script(
        monkeypatch, slim, store=store, storage=storage, feature_store=feature_store
    )

    code, report = _run(slim, capsys)

    assert code == 0
    assert (report["examined"], report["slimmed"]) == (1, 1)
    assert report["skipped"] == report["failed"] == {}
    assert report["redis"] == {
        "replaced": 1,
        "current": 0,
        "missing": 0,
        "other": 0,
    }
    assert report["stopped_at_limit"] is False
    assert report["next_after"] is None
    row = ContentFeatures(**store.rows["video-1"])
    assert row.heavy_fields_externalized
    assert row.artifact_schema_version == "content_feature_artifact_v4"
    assert row.artifact_sha256 != old.artifact_sha256
    # PIT keeps the time the features became available.
    assert row.artifact_created_at == 1500.0
    archived = asyncio.run(
        load_content_feature_artifact(storage, content_artifact_reference(row))
    )
    assert archived.dict() == {**old.dict(), **_lineage(row)}
    assert store.rows["video-1"] == _as_stored(content_serving_view(archived))
    assert _cached(feature_store, "video-1") == content_serving_view(archived).dict()
    assert feature_store.redis_client.ttls["cf:video-1"] == 1234
    # Impressions and PIT datasets pin the JSON artifact: it stays readable.
    assert (
        asyncio.run(
            load_content_feature_artifact(storage, content_artifact_reference(old))
        )
        == old
    )

    # A rerun finds nothing left to slim.
    code, report = _run(slim, capsys)
    assert (code, report["examined"], report["slimmed"]) == (0, 0, 0)


@pytest.mark.parametrize("apply", [False, True])
def test_rows_that_cannot_be_checked_stay_whole(monkeypatch, tmp_path, capsys, apply):
    from scripts import slim_content_feature_rows as slim

    storage = _storage(tmp_path)
    store = FakeSystemStore()
    feature_store = _feature_store()
    for content_id in ("video-differs", "video-float64", "video-gone", "video-ok"):
        _store_whole(store, feature_store, storage, content_id)
    # The row's frames are not what its artifact holds.
    store.rows["video-differs"]["frame_embeddings"][0][0] += 1.0
    # A value float32 would change: the JSON artifact holds it, v4 cannot.
    unrepresentable = _full("video-float64")
    unrepresentable.frame_embeddings[0][0] = 0.1
    published = asyncio.run(
        publish_content_feature_artifact(
            storage, unrepresentable, artifact_format="json"
        )
    )
    store.rows["video-float64"] = _as_stored(published)
    os.remove(ContentFeatures(**store.rows["video-gone"]).artifact_uri)
    # Stored before artifacts existed.
    store.rows["video-unpublished"] = _as_stored(_full("video-unpublished"))
    # Already a view: not listed.
    view = asyncio.run(_published(storage, "video-view"))
    store.rows["video-view"] = _as_stored(content_serving_view(view))
    rows = json.loads(json.dumps(store.rows))
    cached = dict(feature_store.redis_client.data)
    objects = _objects(tmp_path)
    _patch_script(
        monkeypatch, slim, store=store, storage=storage, feature_store=feature_store
    )

    code, report = _run(slim, capsys, apply=apply)

    assert code == 1
    assert report["mode"] == ("apply" if apply else "dry-run")
    assert (report["examined"], report["slimmed"]) == (5, 1)
    assert report["failed"]["video-differs"] == (
        "artifact differs from the row in frame_embeddings"
    )
    assert report["failed"]["video-float64"].startswith(
        "v4 archive refused: frame_embeddings has values that float32 cannot hold"
    )
    assert report["failed"]["video-gone"].startswith("artifact unreadable: ")
    assert set(report["failed"]) == {"video-differs", "video-float64", "video-gone"}
    assert report["skipped"] == {
        "video-unpublished": "no artifact reference: reprocess it to publish one"
    }
    changed = {
        content_id
        for content_id in store.rows
        if store.rows[content_id] != rows[content_id]
    }
    assert changed == ({"video-ok"} if apply else set())
    if not apply:
        # A dry run writes nothing anywhere.
        assert _objects(tmp_path) == objects
        assert feature_store.redis_client.data == cached
        assert set(report["redis"].values()) == {0}


def test_a_row_reprocessed_while_being_checked_is_kept(monkeypatch, tmp_path, capsys):
    from scripts import slim_content_feature_rows as slim

    storage = _storage(tmp_path)
    store = FakeSystemStore()
    feature_store = _feature_store()
    old = _store_whole(store, feature_store, storage, "video-1")
    reprocessed = asyncio.run(
        publish_content_feature_artifact(
            storage, _full("video-1", seed=5), artifact_format="npz"
        )
    )

    async def worker_completes_a_new_run():
        store.rows["video-1"] = _as_stored(
            content_serving_view_fields(reprocessed.dict())
        )

    store.before_replace = worker_completes_a_new_run
    _patch_script(
        monkeypatch,
        slim,
        store=store,
        storage=storage,
        feature_store=feature_store,
        trimodal=True,
    )

    code, report = _run(slim, capsys)

    assert code == 0
    assert report["slimmed"] == 0
    assert report["skipped"] == {
        "video-1": "changed: reprocessed or slimmed while being checked"
    }
    assert store.rows["video-1"]["artifact_sha256"] == reprocessed.artifact_sha256
    # Redis keeps the old features. The context was written first, for an
    # archive the row does not reference: it expires.
    assert _cached(feature_store, "video-1")["artifact_sha256"] == old.artifact_sha256
    contexts = [key for key in feature_store.redis_client.data if "cfmm:" in key]
    assert len(contexts) == 1
    assert reprocessed.artifact_sha256 not in contexts[0]


def test_redis_outcomes_are_counted_and_do_not_stop_a_slimmed_row(
    monkeypatch, tmp_path, capsys
):
    from scripts import slim_content_feature_rows as slim

    storage = _storage(tmp_path)
    store = FakeSystemStore()
    feature_store = _feature_store()
    for content_id in ("video-1", "video-2", "video-3", "video-4", "video-5"):
        _store_whole(store, feature_store, storage, content_id)
    redis = feature_store.redis_client
    # video-2: expired; video-3: Redis holds other features; video-5: Redis
    # already holds the view of the archive the run publishes.
    del redis.data["cf:video-2"]
    redis.data["cf:video-3"] = pack_cache_payload(
        "content_features", _full("video-3", seed=9).dict()
    )
    asyncio.run(
        feature_store.store_content_features(
            "video-5", asyncio.run(_published(storage, "video-5"))
        )
    )
    replace = feature_store.replace_cached_content_features

    async def redis_down_for_video_4(content_id, *args, **kwargs):
        if content_id == "video-4":
            raise ConnectionError("Redis is unavailable")
        return await replace(content_id, *args, **kwargs)

    feature_store.replace_cached_content_features = redis_down_for_video_4
    _patch_script(
        monkeypatch, slim, store=store, storage=storage, feature_store=feature_store
    )

    code, report = _run(slim, capsys)

    assert code == 0
    assert report["slimmed"] == 5
    assert report["redis"] == {"replaced": 1, "current": 1, "missing": 1, "other": 1}
    assert report["cache_failures"] == {"video-4": "Redis is unavailable"}
    assert all(row["heavy_fields_externalized"] for row in store.rows.values())
    assert "cf:video-2" not in redis.data
    assert _cached(feature_store, "video-3") == _full("video-3", seed=9).dict()


def test_with_trimodal_ranking_the_archive_context_is_cached_first(
    monkeypatch, tmp_path, capsys
):
    from scripts import slim_content_feature_rows as slim

    storage = _storage(tmp_path)
    store = FakeSystemStore()
    feature_store = _feature_store()
    old = _store_whole(store, feature_store, storage, "video-1")
    whole = _store_whole(store, feature_store, storage, "video-2", seed=3)
    order = []
    store_context = feature_store.store_content_multimodal_context
    replace = feature_store.replace_cached_content_features

    async def store_context_unless_video_2(content_id, *args):
        if content_id == "video-2":
            raise ConnectionError("cache Redis is unavailable")
        order.append("cfmm")
        await store_context(content_id, *args)

    async def record_postgres():
        order.append("postgres")

    async def replace_and_record(*args, **kwargs):
        order.append("cf")
        return await replace(*args, **kwargs)

    feature_store.store_content_multimodal_context = store_context_unless_video_2
    feature_store.replace_cached_content_features = replace_and_record
    store.before_replace = record_postgres
    _patch_script(
        monkeypatch,
        slim,
        store=store,
        storage=storage,
        feature_store=feature_store,
        trimodal=True,
    )

    code, report = _run(slim, capsys)

    # The context comes before the view, in Postgres and in Redis.
    assert order == ["cfmm", "postgres", "cf"]
    sha = store.rows["video-1"]["artifact_sha256"]
    context = asyncio.run(feature_store.get_content_multimodal_context("video-1", sha))
    assert context == pack_content_features(old)
    # Without its context, video-2 stays whole everywhere, for a rerun.
    assert code == 1
    assert report["slimmed"] == 1
    assert report["context_failures"] == {"video-2": "cache Redis is unavailable"}
    assert not store.rows["video-2"].get("heavy_fields_externalized")
    assert _cached(feature_store, "video-2")["artifact_sha256"] == (
        whole.artifact_sha256
    )


@pytest.mark.parametrize("artifact_format, backend", [("json", "s3"), ("npz", "local")])
def test_applying_needs_npz_artifacts_on_s3(
    monkeypatch, tmp_path, capsys, artifact_format, backend
):
    from scripts import slim_content_feature_rows as slim

    storage = _storage(tmp_path)
    store = FakeSystemStore()
    feature_store = _feature_store()
    _store_whole(store, feature_store, storage, "video-1")
    rows = json.loads(json.dumps(store.rows))
    _patch_script(
        monkeypatch,
        slim,
        store=store,
        storage=storage,
        feature_store=feature_store,
        artifact_format=artifact_format,
        backend=backend,
    )

    assert asyncio.run(slim.run(limit=None, apply=True)) == 2

    captured = capsys.readouterr()
    assert "MODEL_CONTENT_ARTIFACT_FORMAT=npz" in captured.err
    assert captured.out == ""
    assert store.rows == rows
    # A dry run needs neither: it writes nothing.
    assert asyncio.run(slim.run(limit=None, apply=False)) == 0
    assert json.loads(capsys.readouterr().out)["slimmed"] == 1


def test_a_limited_run_continues_after_its_last_row(monkeypatch, tmp_path, capsys):
    from scripts import slim_content_feature_rows as slim

    storage = _storage(tmp_path)
    store = FakeSystemStore()
    feature_store = _feature_store()
    for seed, content_id in enumerate(("video-a", "video-b", "video-c")):
        _store_whole(store, feature_store, storage, content_id, seed=seed)
    _patch_script(
        monkeypatch, slim, store=store, storage=storage, feature_store=feature_store
    )

    code, report = _run(slim, capsys, limit=2, page_size=1)

    assert code == 0
    assert (report["examined"], report["slimmed"]) == (2, 2)
    assert report["stopped_at_limit"] is True
    assert report["next_after"] == "video-b"
    assert not store.rows["video-c"].get("heavy_fields_externalized")

    code, report = _run(slim, capsys, after=report["next_after"], page_size=1)

    assert (report["examined"], report["slimmed"]) == (1, 1)
    assert report["stopped_at_limit"] is False
    assert report["next_after"] is None
    assert store.rows["video-c"]["heavy_fields_externalized"] is True


def test_a_whole_row_with_a_v4_archive_keeps_its_archive(monkeypatch, tmp_path, capsys):
    from scripts import slim_content_feature_rows as slim

    storage = _storage(tmp_path)
    store = FakeSystemStore()
    feature_store = _feature_store()
    published = asyncio.run(_published(storage, "video-1"))
    # Written whole by something that skipped the stores' projection.
    store.rows["video-1"] = _as_stored(published)
    objects = _objects(tmp_path)
    _patch_script(
        monkeypatch, slim, store=store, storage=storage, feature_store=feature_store
    )

    code, report = _run(slim, capsys)

    assert (code, report["slimmed"]) == (0, 1)
    # The same features encode to the same archive.
    assert _objects(tmp_path) == objects
    assert store.rows["video-1"] == _as_stored(content_serving_view(published))


@pytest.mark.parametrize("fault", ["other_bytes", "other_features"])
def test_an_archive_that_does_not_read_back_as_the_row_is_not_used(
    monkeypatch, tmp_path, capsys, fault
):
    from scripts import slim_content_feature_rows as slim

    storage = _storage(tmp_path)
    store = FakeSystemStore()
    feature_store = _feature_store()
    _store_whole(store, feature_store, storage, "video-1")
    rows = json.loads(json.dumps(store.rows))
    cached = dict(feature_store.redis_client.data)
    if fault == "other_bytes":
        # An object of that name already holds other bytes: S3 keeps it.
        persist = storage.persist_immutable_bytes

        async def keep_existing_object(payload, *, object_name, content_type=None):
            return await persist(
                b"other bytes", object_name=object_name, content_type=content_type
            )

        storage.persist_immutable_bytes = keep_existing_object
        expected = "v4 archive unreadable: content artifact checksum mismatch"
    else:
        # An archive that loads but does not hold the row's features.
        publish = slim.publish_content_feature_artifact

        async def publish_other_frames(storage, features, **kwargs):
            altered = features.copy(deep=True)
            altered.frame_embeddings[0][0] = 0.5
            return await publish(storage, altered, **kwargs)

        monkeypatch.setattr(
            slim, "publish_content_feature_artifact", publish_other_frames
        )
        expected = "v4 archive differs from the row in frame_embeddings"
    _patch_script(
        monkeypatch, slim, store=store, storage=storage, feature_store=feature_store
    )

    code, report = _run(slim, capsys)

    assert code == 1
    assert report["slimmed"] == 0
    assert report["failed"] == {"video-1": expected}
    assert store.rows == rows
    assert feature_store.redis_client.data == cached


def test_rows_gone_or_slimmed_since_they_were_listed_are_skipped(
    monkeypatch, tmp_path, capsys
):
    from scripts import slim_content_feature_rows as slim

    storage = _storage(tmp_path)
    store = FakeSystemStore()
    feature_store = _feature_store()
    view = asyncio.run(_published(storage, "video-2"))
    # Slimmed by another run after the listing below.
    store.rows["video-2"] = _as_stored(content_serving_view(view))
    listed = ["video-1", "video-2"]  # video-1 was deleted since

    async def stale_listing(*, after=None, limit=100):
        return [cid for cid in listed if after is None or cid > after][:limit]

    store.list_whole_content_feature_ids = stale_listing
    _patch_script(
        monkeypatch, slim, store=store, storage=storage, feature_store=feature_store
    )

    code, report = _run(slim, capsys)

    assert (code, report["examined"], report["slimmed"]) == (0, 2, 0)
    assert report["skipped"] == {
        content_id: "changed: deleted or slimmed since it was listed"
        for content_id in listed
    }
    assert report["failed"] == {}


@pytest.mark.parametrize("apply", [False, True])
def test_a_run_without_postgres_is_refused(monkeypatch, tmp_path, capsys, apply):
    from scripts import slim_content_feature_rows as slim

    storage = _storage(tmp_path)
    store = FakeSystemStore()
    store.enabled = False
    feature_store = _feature_store()
    _patch_script(
        monkeypatch, slim, store=store, storage=storage, feature_store=feature_store
    )

    # Not "0 rows examined", which would read as "nothing left to slim".
    assert asyncio.run(slim.run(limit=None, apply=apply)) == 2

    captured = capsys.readouterr()
    assert "DATABASE_ENABLE=true" in captured.err
    assert captured.out == ""


def test_s3_artifacts_need_s3_object_storage(monkeypatch, tmp_path, capsys):
    from scripts import slim_content_feature_rows as slim

    storage = _storage(tmp_path)
    store = FakeSystemStore()
    feature_store = _feature_store()
    published = _store_whole(store, feature_store, storage, "video-1")
    store.rows["video-1"][
        "artifact_uri"
    ] = f"s3://bucket/uploads/content-features/video-1/{published.artifact_sha256}.json"
    rows = json.loads(json.dumps(store.rows))
    _patch_script(
        monkeypatch, slim, store=store, storage=storage, feature_store=feature_store
    )

    # Not every row reported as "artifact unreadable".
    assert asyncio.run(slim.run(limit=None, apply=False)) == 2

    captured = capsys.readouterr()
    assert "OBJECT_STORAGE_BACKEND=s3" in captured.err
    assert captured.out == ""
    assert store.rows == rows


def test_a_run_stopped_by_an_error_reports_where_to_continue(
    monkeypatch, tmp_path, capsys
):
    from scripts import slim_content_feature_rows as slim

    storage = _storage(tmp_path)
    store = FakeSystemStore()
    feature_store = _feature_store()
    for seed, content_id in enumerate(("video-a", "video-b", "video-c")):
        _store_whole(store, feature_store, storage, content_id, seed=seed)
    listing = store.list_whole_content_feature_ids

    async def failover_after_video_b(*, after=None, limit=100):
        if after == "video-b":
            raise ConnectionError("Postgres failed over")
        return await listing(after=after, limit=limit)

    store.list_whole_content_feature_ids = failover_after_video_b
    _patch_script(
        monkeypatch, slim, store=store, storage=storage, feature_store=feature_store
    )

    code, report = _run(slim, capsys, page_size=1)

    assert code == 1
    assert (report["examined"], report["slimmed"]) == (2, 2)
    assert report["error"] == "ConnectionError: Postgres failed over"
    assert report["next_after"] == "video-b"
    assert store.closed


def test_a_failed_setup_is_reported_and_closes_the_store(monkeypatch, tmp_path, capsys):
    from scripts import slim_content_feature_rows as slim

    storage = _storage(tmp_path)
    store = FakeSystemStore()
    feature_store = _feature_store()
    _store_whole(store, feature_store, storage, "video-1")
    _patch_script(
        monkeypatch, slim, store=store, storage=storage, feature_store=feature_store
    )

    async def redis_unreachable():
        raise ConnectionError("Redis is unreachable")

    feature_store.initialize = redis_unreachable

    code, report = _run(slim, capsys)

    assert code == 1
    assert report["error"] == "ConnectionError: Redis is unreachable"
    assert report["examined"] == 0
    assert store.closed
    assert not store.rows["video-1"].get("heavy_fields_externalized")
