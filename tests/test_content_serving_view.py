"""v4 artifact writing, serving views in the stores, and the cfmm context."""

import asyncio
import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest

from video_commerce.common.cache_codec import unpack_cache_payload
from video_commerce.common.config import CacheConfig, ObjectStorageConfig, RedisConfig
from video_commerce.common.models import (
    AudioFeatures,
    ContentFeatures,
    content_serving_view,
    content_serving_view_fields,
    stored_as_serving_view,
)
from video_commerce.data_plane.content_feature_rehydrator import (
    ContentFeatureRehydrator,
)
from video_commerce.data_plane.feature_store import FeatureStore
from video_commerce.data_plane.object_storage import ObjectStorage
from video_commerce.ml.content_artifacts import (
    content_artifact_reference,
    load_content_feature_artifact,
    persist_content_features,
    publish_content_feature_artifact,
)
from video_commerce.ml.content_multimodal_cache import (
    cache_content_multimodal_context,
    uses_multimodal_context_cache,
)
from video_commerce.ml.temporal_multimodal import pack_content_features

SHA = "a" * 64


def _row(seed, width):
    """Model outputs are float32, so artifact values are float32 values."""
    return np.random.default_rng(seed).standard_normal(width).astype(np.float32).tolist()


def _full_features(*, frames=3, ocr=2, asr=2, content_id="video-1"):
    return ContentFeatures(
        content_id=content_id,
        visual_embedding=_row(1, 512),
        retrieval_visual_embedding=_row(2, 512),
        frame_embeddings=[_row(10 + index, 512) for index in range(frames)],
        frame_timestamps_seconds=[float(index) for index in range(frames)],
        multimodal_schema_version="temporal_multimodal_v3",
        ocr_tracks=[
            {
                "text": f"text {index}",
                "polygon": [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
                "first_seen_seconds": float(index),
                "last_seen_seconds": float(index) + 0.5,
                "occurrence_count": 2,
                "confidence": 0.9,
                "text_embedding": _row(100 + index, 384),
            }
            for index in range(ocr)
        ],
        audio_features=AudioFeatures(
            has_audio=True,
            audio_transcript="hello world " * 10,
            transcription_status="completed",
            speech_categories=["electronics"],
            asr_segments=[
                {
                    "text": f"segment {index}",
                    "start_seconds": float(index),
                    "end_seconds": float(index) + 1.0,
                    "text_embedding": _row(200 + index, 384),
                }
                for index in range(asr)
            ],
        ),
        extracted_text=["SALE"],
    )


def _storage(tmp_path):
    return ObjectStorage(
        ObjectStorageConfig(backend="local", download_dir=str(tmp_path / "objects"))
    )


def _publish(tmp_path, features=None, artifact_format="npz"):
    return asyncio.run(
        publish_content_feature_artifact(
            _storage(tmp_path),
            features or _full_features(),
            artifact_format=artifact_format,
        )
    )


class FakeRedis:
    def __init__(self):
        self.data = {}
        self.ttls = {}

    async def setex(self, key, ttl, value):
        self.data[key] = value
        self.ttls[key] = ttl

    async def get(self, key):
        return self.data.get(key)

    async def scan_iter(self, match=None, count=None):
        prefix = (match or "").rstrip("*")
        for key in list(self.data):
            if key.startswith(prefix):
                yield key


def _feature_store():
    store = FeatureStore(RedisConfig(), CacheConfig())
    store.redis_client = FakeRedis()
    return store


# --- Writing v4 artifacts ------------------------------------------------------


def test_npz_publishing_writes_a_v4_archive_that_loads_back(tmp_path):
    full = _full_features()
    published = _publish(tmp_path, full)

    assert published.artifact_schema_version == "content_feature_artifact_v4"
    assert published.artifact_uri.endswith(f"/{published.artifact_sha256}.npz")
    assert "/content-features/video-1/" in published.artifact_uri
    with open(published.artifact_uri, "rb") as handle:
        assert hashlib.sha256(handle.read()).hexdigest() == published.artifact_sha256
    # The published features are still the full features.
    assert not published.heavy_fields_externalized
    assert published.frame_embeddings == full.frame_embeddings

    loaded = asyncio.run(
        load_content_feature_artifact(
            _storage(tmp_path), content_artifact_reference(published)
        )
    )
    assert loaded == published


def test_json_stays_the_default_artifact_format(tmp_path):
    published = asyncio.run(
        publish_content_feature_artifact(_storage(tmp_path), _full_features())
    )

    assert published.artifact_schema_version == "content_feature_artifact_v3"
    assert published.artifact_uri.endswith(".json")
    assert not stored_as_serving_view(published)
    with pytest.raises(ValueError, match="unknown content artifact format"):
        _publish(tmp_path, artifact_format="parquet")


# --- Serving views -------------------------------------------------------------


def test_features_with_a_v4_artifact_are_stored_as_a_serving_view(tmp_path):
    published = _publish(tmp_path)
    view = content_serving_view(published)

    assert stored_as_serving_view(published)
    assert view.heavy_fields_externalized
    assert view.frame_embeddings == []
    assert view.frame_timestamps_seconds == []
    assert [track.get("text_embedding") for track in view.ocr_tracks] == [None, None]
    assert [track["text"] for track in view.ocr_tracks] == ["text 0", "text 1"]
    assert view.ocr_tracks[1]["last_seen_seconds"] == 1.5
    assert all(
        "text_embedding" not in segment for segment in view.audio_features.asr_segments
    )
    assert view.audio_features.asr_segments[1]["end_seconds"] == 2.0
    # Everything serving reads stays.
    for field in (
        "visual_embedding",
        "retrieval_visual_embedding",
        "extracted_text",
        "multimodal_schema_version",
        "artifact_uri",
        "artifact_sha256",
        "artifact_schema_version",
        "artifact_created_at",
    ):
        assert getattr(view, field) == getattr(published, field), field
    assert view.audio_features.audio_transcript == (
        published.audio_features.audio_transcript
    )
    assert view.audio_features.speech_categories == ["electronics"]
    # The input is left as it was, and projecting twice changes nothing.
    assert len(published.frame_embeddings) == 3
    assert published.ocr_tracks[0]["text_embedding"]
    assert published.audio_features.asr_segments[0]["text_embedding"]
    assert content_serving_view(view) is view
    # The durable row's dict form gives the same view.
    assert content_serving_view_fields(published.dict()) == view.dict()
    assert content_serving_view_fields(view.dict()) == view.dict()


@pytest.mark.parametrize("artifact", ["none", "json", "incomplete_v4"])
def test_other_features_are_stored_whole(tmp_path, artifact):
    features = _full_features()
    if artifact == "json":
        features = _publish(tmp_path, features, artifact_format="json")
    if artifact == "incomplete_v4":
        # Without a complete reference the embeddings could not be recovered.
        features = features.copy(
            update={"artifact_schema_version": "content_feature_artifact_v4"}
        )

    assert not stored_as_serving_view(features)
    assert content_serving_view(features) is features
    fields = features.dict()
    assert content_serving_view_fields(fields) is fields


def test_a_typical_serving_view_stays_small(tmp_path):
    published = _publish(tmp_path, _full_features(frames=16, ocr=20, asr=30))
    full_size = len(json.dumps(published.dict()))
    view_size = len(json.dumps(content_serving_view(published).dict()))

    assert full_size > 500 * 1024
    assert view_size < 32 * 1024


def test_persisting_with_npz_keeps_a_serving_view_in_redis(tmp_path):
    upserts = []

    class SystemStore:
        async def upsert_content_feature_artifact(
            self, content_id, features, *, schema_version
        ):
            upserts.append((content_id, features, schema_version))

    feature_store = _feature_store()

    published = asyncio.run(
        persist_content_features(
            _full_features(),
            object_storage=_storage(tmp_path),
            system_store=SystemStore(),
            feature_store=feature_store,
            artifact_format="npz",
        )
    )

    # Callers get the full features back; the stores keep the view.
    assert published.artifact_schema_version == "content_feature_artifact_v4"
    assert len(published.frame_embeddings) == 3
    [(content_id, durable, schema_version)] = upserts
    assert content_id == "video-1"
    assert schema_version == "temporal_multimodal_v3"
    assert durable["artifact_sha256"] == published.artifact_sha256
    stored = unpack_cache_payload(
        feature_store.redis_client.data["cf:video-1"], "content_features"
    )
    assert stored == content_serving_view(published).dict()
    cached = asyncio.run(feature_store.get_content_features("video-1"))
    assert cached.heavy_fields_externalized
    assert cached.frame_embeddings == []


# --- The cfmm context ------------------------------------------------------------


def test_feature_store_caches_multimodal_contexts_by_artifact():
    feature_store = _feature_store()
    fake = feature_store.redis_client
    context = {"schema_version": "temporal_multimodal_v2", "visual": {"rows": 1}}

    asyncio.run(feature_store.store_content_multimodal_context("video-1", SHA, context))

    key = f"cfmm:video-1:{SHA}"
    assert fake.ttls[key] == CacheConfig().content_features_ttl
    assert asyncio.run(feature_store.get_content_multimodal_context("video-1", SHA)) == (
        context
    )
    # Another artifact of the same video has its own entry.
    assert (
        asyncio.run(feature_store.get_content_multimodal_context("video-1", "b" * 64))
        is None
    )
    fake.data[key] = b"not a cache payload"
    assert asyncio.run(feature_store.get_content_multimodal_context("video-1", SHA)) is None
    with pytest.raises(ValueError):
        asyncio.run(feature_store.store_content_multimodal_context("video-1", "", context))


def test_cfmm_context_is_the_packed_full_features(tmp_path):
    published = _publish(tmp_path)
    view = content_serving_view(published)
    expected = pack_content_features(published)
    assert expected["visual"]["rows"] == 3

    # From full features: no artifact load.
    feature_store = _feature_store()
    assert (
        asyncio.run(
            cache_content_multimodal_context(
                feature_store, published, object_storage=None
            )
        )
        == expected
    )
    assert asyncio.run(
        feature_store.get_content_multimodal_context(
            "video-1", published.artifact_sha256
        )
    ) == expected

    # From a serving view: the artifact is loaded.
    feature_store = _feature_store()
    assert (
        asyncio.run(
            cache_content_multimodal_context(
                feature_store, view, object_storage=_storage(tmp_path)
            )
        )
        == expected
    )
    with pytest.raises(ValueError, match="no loadable artifact"):
        asyncio.run(
            cache_content_multimodal_context(
                _feature_store(), view, object_storage=None
            )
        )


def test_content_stored_whole_has_no_cfmm_context(tmp_path):
    feature_store = _feature_store()
    whole = _publish(tmp_path, artifact_format="json")

    assert not uses_multimodal_context_cache(whole)
    assert (
        asyncio.run(
            cache_content_multimodal_context(
                feature_store, whole, object_storage=_storage(tmp_path)
            )
        )
        is None
    )
    assert feature_store.redis_client.data == {}


# --- Rebuilding a missing context in the recommendation service -------------------


class RecordingObservability:
    def __init__(self):
        self.outcomes = []

    def record_content_multimodal_context_rebuild(self, outcome):
        self.outcomes.append(outcome)


def _view(sha=SHA):
    return ContentFeatures(
        content_id="video-1",
        visual_embedding=[1.0],
        heavy_fields_externalized=True,
        artifact_sha256=sha,
    )


def test_concurrent_misses_share_one_context_rebuild():
    calls = []
    context = {"schema_version": "temporal_multimodal_v2"}

    async def exercise():
        release = asyncio.Event()

        async def loader(features):
            calls.append(features.content_id)
            await release.wait()
            return context

        observability = RecordingObservability()
        rehydrator = ContentFeatureRehydrator(
            feature_store=None,
            system_store=None,
            observability=observability,
            multimodal_context_loader=loader,
        )
        first = asyncio.create_task(rehydrator.load_multimodal_context(_view()))
        second = asyncio.create_task(rehydrator.load_multimodal_context(_view()))
        await asyncio.sleep(0)
        release.set()
        results = await asyncio.gather(first, second)
        await rehydrator.close()
        return results, observability.outcomes

    results, outcomes = asyncio.run(exercise())

    assert results == [context, context]
    assert calls == ["video-1"]
    assert outcomes == ["rebuilt"]


def test_a_failed_context_rebuild_is_not_retried_at_once():
    calls = []

    async def exercise():
        async def loader(features):
            calls.append(features.artifact_sha256)
            raise OSError("object storage unreachable")

        observability = RecordingObservability()
        rehydrator = ContentFeatureRehydrator(
            feature_store=None,
            system_store=None,
            negative_ttl_seconds=60.0,
            observability=observability,
            multimodal_context_loader=loader,
        )
        first = await rehydrator.load_multimodal_context(_view())
        second = await rehydrator.load_multimodal_context(_view())
        # Another artifact of the video is a different rebuild.
        other = await rehydrator.load_multimodal_context(_view("b" * 64))
        return (first, second, other), observability.outcomes

    results, outcomes = asyncio.run(exercise())

    assert results == (None, None, None)
    assert calls == [SHA, "b" * 64]
    assert outcomes == ["error", "negative_cached", "error"]


def test_context_rebuilds_are_only_for_serving_views():
    calls = []

    async def loader(features):
        calls.append(features)
        return {}

    rehydrator = ContentFeatureRehydrator(
        feature_store=None, system_store=None, multimodal_context_loader=loader
    )
    full = ContentFeatures(content_id="video-1", visual_embedding=[1.0])
    without_loader = ContentFeatureRehydrator(feature_store=None, system_store=None)

    assert asyncio.run(rehydrator.load_multimodal_context(full)) is None
    assert asyncio.run(rehydrator.load_multimodal_context(_view(sha=None))) is None
    assert asyncio.run(without_loader.load_multimodal_context(_view())) is None
    assert calls == []


def test_context_rebuilds_are_shed_past_the_inflight_bound():
    async def exercise():
        release = asyncio.Event()

        async def loader(_features):
            await release.wait()
            return {}

        observability = RecordingObservability()
        rehydrator = ContentFeatureRehydrator(
            feature_store=None,
            system_store=None,
            max_inflight=1,
            observability=observability,
            multimodal_context_loader=loader,
        )
        first = asyncio.create_task(rehydrator.load_multimodal_context(_view()))
        await asyncio.sleep(0)
        shed = await rehydrator.load_multimodal_context(_view("b" * 64))
        release.set()
        await first
        await rehydrator.close()
        return shed, observability.outcomes

    shed, outcomes = asyncio.run(exercise())

    assert shed is None
    assert outcomes == ["shed", "rebuilt"]


# --- Configuration -------------------------------------------------------------------


def test_artifact_format_must_be_json_or_npz(monkeypatch):
    from video_commerce.common.config import Config

    monkeypatch.setenv("OBJECT_STORAGE_BACKEND", "s3")
    monkeypatch.setenv("OBJECT_STORAGE_BUCKET", "bucket")
    monkeypatch.setenv("MODEL_CONTENT_ARTIFACT_FORMAT", "npz")
    assert Config().model_config.content_artifact_format == "npz"
    monkeypatch.setenv("MODEL_CONTENT_ARTIFACT_FORMAT", "parquet")
    with pytest.raises(ValueError, match="Invalid configuration"):
        Config()


def test_npz_artifacts_need_shared_object_storage(monkeypatch, caplog):
    from video_commerce.common.config import Config

    # A local archive would be the only copy of the embeddings, inside the
    # container that wrote it.
    monkeypatch.setenv("OBJECT_STORAGE_BACKEND", "local")
    monkeypatch.setenv("MODEL_CONTENT_ARTIFACT_FORMAT", "npz")
    with pytest.raises(ValueError, match="Invalid configuration"):
        Config()
    assert "requires OBJECT_STORAGE_BACKEND=s3" in caplog.text
    monkeypatch.setenv("MODEL_CONTENT_ARTIFACT_FORMAT", "json")
    assert Config().object_storage_config.backend == "local"


# --- Rebuild script -------------------------------------------------------------------


def _patch_rebuild_script(monkeypatch, rebuild, storage, feature_store):
    async def no_op():
        return None

    feature_store.initialize = no_op
    feature_store.close = no_op
    monkeypatch.setattr(
        rebuild,
        "Config",
        lambda: SimpleNamespace(
            object_storage_config=None, redis_config=None, cache_config=None
        ),
    )
    monkeypatch.setattr(rebuild, "ObjectStorage", lambda _config: storage)
    monkeypatch.setattr(rebuild, "FeatureStore", lambda *_args: feature_store)


def _served_views(tmp_path, feature_store):
    """video-1: a view without a context; video-2: a view with a current one;
    video-3: a view whose artifact is gone; video-4: content stored whole."""
    published = {
        content_id: _publish(tmp_path, _full_features(content_id=content_id))
        for content_id in ("video-1", "video-2", "video-3")
    }
    for content_id, features in published.items():
        view = content_serving_view(features)
        if content_id == "video-3":
            view = view.copy(update={"artifact_uri": str(tmp_path / "gone.npz")})
        asyncio.run(feature_store.store_content_features(content_id, view))
    asyncio.run(
        feature_store.store_content_features(
            "video-4",
            _publish(
                tmp_path, _full_features(content_id="video-4"), artifact_format="json"
            ),
        )
    )
    asyncio.run(
        feature_store.store_content_multimodal_context(
            "video-2",
            published["video-2"].artifact_sha256,
            pack_content_features(published["video-2"]),
        )
    )
    return published


@pytest.mark.parametrize("apply", [False, True])
def test_rebuild_script_fills_the_missing_contexts_of_served_views(
    monkeypatch, tmp_path, capsys, apply
):
    from scripts import rebuild_content_multimodal_cache as rebuild

    storage = _storage(tmp_path)
    feature_store = _feature_store()
    published = _served_views(tmp_path, feature_store)
    before = set(feature_store.redis_client.data)
    _patch_rebuild_script(monkeypatch, rebuild, storage, feature_store)

    assert asyncio.run(rebuild.run(limit=None, apply=apply)) == 1

    report = json.loads(capsys.readouterr().out)
    assert report["contexts"] == 1
    assert report["already_current"] == 1
    assert list(report["failed"]) == ["video-3"]
    assert report["stopped_at_limit"] is False
    written = set(feature_store.redis_client.data) - before
    key = f"cfmm:video-1:{published['video-1'].artifact_sha256}"
    assert written == ({key} if apply else set())
    if apply:
        # A rerun finds every context it can build already there.
        assert asyncio.run(rebuild.run(limit=None, apply=True)) == 1
        report = json.loads(capsys.readouterr().out)
        assert (report["contexts"], report["already_current"]) == (0, 2)


def test_rebuild_script_stops_at_its_limit(monkeypatch, tmp_path, capsys):
    from scripts import rebuild_content_multimodal_cache as rebuild

    storage = _storage(tmp_path)
    feature_store = _feature_store()
    _served_views(tmp_path, feature_store)
    _patch_rebuild_script(monkeypatch, rebuild, storage, feature_store)

    assert asyncio.run(rebuild.run(limit=1, apply=True)) == 0

    report = json.loads(capsys.readouterr().out)
    assert report["contexts"] == 1
    assert report["failed"] == {}
    assert report["stopped_at_limit"] is True


# --- Rebuilds and the recommendation service -------------------------------------


def test_a_rehydrator_without_a_system_store_only_rebuilds_contexts():
    observability = RecordingObservability()
    rehydrations = []
    observability.record_content_feature_rehydration = rehydrations.append
    rehydrator = ContentFeatureRehydrator(
        feature_store=None, system_store=None, observability=observability
    )

    assert asyncio.run(rehydrator.load("video-1")) is None
    # Nothing is read, so no miss counts as a failed Postgres read.
    assert rehydrations == []
    assert observability.outcomes == []


@pytest.mark.parametrize(
    "database, rehydrate, trimodal, built, reads_postgres, rebuilds",
    [
        (True, True, False, True, True, False),
        (True, True, True, True, True, True),
        # Rebuilds do not depend on Postgres rehydration.
        (True, False, True, True, False, True),
        (False, True, True, True, False, True),
        (True, False, False, False, False, False),
    ],
)
def test_the_recommendation_rehydrator_rebuilds_contexts_whenever_trimodal_is_on(
    monkeypatch, database, rehydrate, trimodal, built, reads_postgres, rebuilds
):
    from video_commerce.common.config import RecommendationConfig
    from video_commerce.services.recommendation import api

    monkeypatch.setattr(api, "feature_store", object())
    runtime = SimpleNamespace(
        config=SimpleNamespace(
            recommendation_config=RecommendationConfig(
                content_features_rehydrate_enabled=rehydrate
            ),
            ranking_config=SimpleNamespace(trimodal_enabled=trimodal),
        ),
        observability=None,
    )
    system_store = object() if database else None

    rehydrator = api._build_content_feature_rehydrator(runtime, system_store)

    assert (rehydrator is not None) == built
    if rehydrator is not None:
        assert (rehydrator._system_store is not None) == reads_postgres
        assert (rehydrator._multimodal_context_loader is not None) == rebuilds


def test_contexts_are_decoded_and_packed_off_the_event_loop(tmp_path, monkeypatch):
    import threading

    from video_commerce.ml import content_artifacts, content_multimodal_cache

    threads = {}
    decode = content_artifacts.decode_content_feature_artifact
    pack = content_multimodal_cache.pack_content_features

    def recording_decode(*args, **kwargs):
        threads["decode"] = threading.current_thread()
        return decode(*args, **kwargs)

    def recording_pack(*args, **kwargs):
        threads["pack"] = threading.current_thread()
        return pack(*args, **kwargs)

    monkeypatch.setattr(
        content_artifacts, "decode_content_feature_artifact", recording_decode
    )
    monkeypatch.setattr(content_multimodal_cache, "pack_content_features", recording_pack)
    view = content_serving_view(_publish(tmp_path))

    async def exercise():
        return threading.current_thread(), await (
            content_multimodal_cache.build_content_multimodal_context(
                view, object_storage=_storage(tmp_path)
            )
        )

    loop_thread, context = asyncio.run(exercise())

    assert context["visual"]["rows"] == 3
    assert threads["decode"] is not loop_thread
    assert threads["pack"] is not loop_thread
