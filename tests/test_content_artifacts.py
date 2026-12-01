import asyncio
import hashlib
import io
import json
import warnings

import numpy as np
import pytest

from video_commerce.common.config import ObjectStorageConfig
from video_commerce.common.models import (
    AudioFeatures,
    ContentFeatures,
    ContentFeaturesServingViewError,
)
from video_commerce.data_plane.object_storage import ObjectStorage
from video_commerce.ml.content_artifacts import (
    CONTENT_ARTIFACT_SCHEMA_VERSION_V3,
    CONTENT_ARTIFACT_SCHEMA_VERSION_V4,
    canonical_content_feature_bytes,
    content_artifact_reference,
    decode_content_feature_artifact,
    encode_content_feature_artifact_v4,
    estimated_decoded_size,
    load_content_feature_artifact,
    persist_content_features,
    publish_content_feature_artifact,
)


def test_publish_content_feature_artifact_is_canonical_and_attaches_reference(tmp_path):
    storage = ObjectStorage(
        ObjectStorageConfig(backend="local", download_dir=str(tmp_path / "objects"))
    )
    features = ContentFeatures(
        content_id="content-1",
        visual_embedding=[0.1, 0.2],
        frame_embeddings=[[0.1, 0.2]],
        frame_timestamps_seconds=[1.25],
        text_embedding_model="intfloat/multilingual-e5-small",
        text_embedding_revision="pinned",
    )

    published = asyncio.run(publish_content_feature_artifact(storage, features))

    assert published.artifact_schema_version == "content_feature_artifact_v2"
    assert published.artifact_sha256
    assert published.artifact_uri
    payload_bytes = open(published.artifact_uri, "rb").read()
    assert hashlib.sha256(payload_bytes).hexdigest() == published.artifact_sha256
    payload = json.loads(payload_bytes)
    assert payload["schema_version"] == "content_feature_artifact_v2"
    assert payload["features"]["content_id"] == "content-1"
    assert payload["features"]["artifact_uri"] is None
    assert payload["features"]["artifact_sha256"] is None


def test_persist_content_features_publishes_durable_artifact_before_current_pointer(
    tmp_path,
):
    events = []

    class SystemStore:
        async def upsert_content_feature_artifact(
            self, content_id, features, *, schema_version
        ):
            events.append(
                ("postgres", content_id, schema_version, features["artifact_sha256"])
            )

    class FeatureStore:
        async def store_content_features(self, content_id, features):
            events.append(("redis", content_id, features.artifact_sha256))

    storage = ObjectStorage(
        ObjectStorageConfig(backend="local", download_dir=str(tmp_path / "objects"))
    )
    features = ContentFeatures(content_id="content-1", visual_embedding=[1.0])

    published = asyncio.run(
        persist_content_features(
            features,
            object_storage=storage,
            system_store=SystemStore(),
            feature_store=FeatureStore(),
        )
    )

    assert published.artifact_sha256
    assert [event[0] for event in events] == ["postgres", "redis"]
    assert events[0][3] == events[1][2] == published.artifact_sha256


def test_content_artifact_reference_contains_only_immutable_lineage():
    features = ContentFeatures(
        content_id="content-1",
        visual_embedding=[1.0],
        artifact_uri="s3://bucket/content/hash.json",
        artifact_sha256="abc123",
        artifact_schema_version="content_feature_artifact_v2",
        artifact_created_at=123.0,
    )

    assert content_artifact_reference(features) == {
        "content_id": "content-1",
        "uri": "s3://bucket/content/hash.json",
        "sha256": "abc123",
        "schema_version": "content_feature_artifact_v2",
        "created_at": 123.0,
    }
    assert (
        content_artifact_reference(
            ContentFeatures(content_id="missing", visual_embedding=[1.0])
        )
        is None
    )


def test_load_content_feature_artifact_verifies_checksum_and_schema(tmp_path):
    features = ContentFeatures(
        content_id="content-1", visual_embedding=[1.0], created_at=10.0
    )
    payload = canonical_content_feature_bytes(features)
    path = tmp_path / "artifact.json"
    path.write_bytes(payload)
    reference = {
        "content_id": "content-1",
        "uri": str(path),
        "sha256": __import__("hashlib").sha256(payload).hexdigest(),
        "schema_version": "content_feature_artifact_v2",
        "created_at": 10.0,
    }

    storage = ObjectStorage(
        ObjectStorageConfig(backend="local", download_dir=str(tmp_path))
    )
    loaded = asyncio.run(load_content_feature_artifact(storage, reference))
    assert loaded.content_id == "content-1"
    reference["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="checksum"):
        asyncio.run(load_content_feature_artifact(storage, reference))


def test_content_artifact_v3_round_trip_preserves_retrieval_lineage(tmp_path):
    storage = ObjectStorage(
        ObjectStorageConfig(backend="local", download_dir=str(tmp_path / "objects"))
    )
    features = ContentFeatures(
        content_id="content-v3",
        visual_embedding=[1.0, 0.0],
        frame_embeddings=[[1.0, 0.0]],
        frame_timestamps_seconds=[0.0],
        retrieval_visual_embedding=[0.0, 1.0],
        retrieval_model_version="retrieval-7",
        retrieval_product_index_version="products-42",
        multimodal_schema_version="temporal_multimodal_v3",
        created_at=10.0,
    )

    published = asyncio.run(publish_content_feature_artifact(storage, features))
    reference = content_artifact_reference(published)
    loaded = asyncio.run(load_content_feature_artifact(storage, reference))

    assert published.artifact_schema_version == "content_feature_artifact_v3"
    assert loaded.retrieval_visual_embedding == [0.0, 1.0]
    assert loaded.retrieval_model_version == "retrieval-7"
    assert loaded.retrieval_product_index_version == "products-42"


# --- v4: npz archive ------------------------------------------------------------


def _float32_row(seed, width):
    """Model outputs are float32, so artifact values are float32 values."""
    rng = np.random.default_rng(seed)
    return rng.standard_normal(width).astype(np.float32).tolist()


def _rich_features(**overrides):
    values = dict(
        content_id="content-v4",
        visual_embedding=_float32_row(1, 8),
        frame_embeddings=[_float32_row(10 + index, 8) for index in range(3)],
        frame_timestamps_seconds=[0.0, 1.25, 2.5],
        retrieval_visual_embedding=_float32_row(2, 8),
        retrieval_model_version="retrieval-7",
        multimodal_schema_version="temporal_multimodal_v3",
        ocr_tracks=[
            {
                "text": "SALE",
                "polygon": [[0, 0], [1, 0], [1, 1]],
                "first_seen_seconds": 0.0,
                "last_seen_seconds": 1.0,
                "text_embedding": _float32_row(20, 4),
            },
            # No text model loaded: an empty embedding.
            {"text": "x", "first_seen_seconds": 1.0, "text_embedding": []},
            # Written before tracks had embeddings.
            {"text": "legacy", "first_seen_seconds": 2.0},
            {
                "text": "$9",
                "first_seen_seconds": 2.0,
                "last_seen_seconds": 2.5,
                "text_embedding": _float32_row(21, 4),
            },
        ],
        audio_features=AudioFeatures(
            has_audio=True,
            audio_transcript="hello world",
            asr_segments=[
                {
                    "text": "hello",
                    "start_seconds": 0.0,
                    "end_seconds": 0.5,
                    "text_embedding": _float32_row(30, 4),
                },
                {
                    "text": "world",
                    "start_seconds": 0.5,
                    "end_seconds": 1.0,
                    "text_embedding": _float32_row(31, 4),
                },
            ],
            imported_score=0.25,  # AudioFeatures keeps unknown fields
        ),
        created_at=1_700_000_000.5,
    )
    values.update(overrides)
    return ContentFeatures(**values)


def _v4_members(features=None):
    payload = encode_content_feature_artifact_v4(features or _rich_features())
    with np.load(io.BytesIO(payload), allow_pickle=False) as archive:
        return {name: archive[name] for name in archive.files}


def test_v4_artifact_round_trips_exactly_and_encodes_deterministically():
    features = _rich_features()

    payload = encode_content_feature_artifact_v4(features)

    assert payload == encode_content_feature_artifact_v4(features)
    decoded, created_at = decode_content_feature_artifact(
        payload, CONTENT_ARTIFACT_SCHEMA_VERSION_V4
    )
    assert decoded.dict() == features.dict()
    assert created_at == 1_700_000_000.5


def test_v4_round_trips_features_without_frames_or_text():
    features = ContentFeatures(
        content_id="bare", visual_embedding=[0.5], created_at=5.0
    )

    decoded, _ = decode_content_feature_artifact(
        encode_content_feature_artifact_v4(features),
        CONTENT_ARTIFACT_SCHEMA_VERSION_V4,
    )

    assert decoded.dict() == features.dict()


def test_v4_archive_holds_heavy_fields_as_arrays_and_the_rest_as_json():
    members = _v4_members()

    assert {
        name: (str(array.dtype), array.shape) for name, array in members.items()
    } == {
        "frame_embeddings": ("float32", (3, 8)),
        "frame_timestamps": ("float64", (3,)),
        "ocr_embeddings": ("float32", (2, 4)),
        "ocr_embedding_track_index": ("int64", (2,)),
        "asr_embeddings": ("float32", (2, 4)),
        "asr_embedding_segment_index": ("int64", (2,)),
        "features_json": ("uint8", members["features_json"].shape),
    }
    # Rows map to the tracks that had an embedding.
    assert members["ocr_embedding_track_index"].tolist() == [0, 3]
    stored = json.loads(members["features_json"].tobytes())
    assert stored["schema_version"] == "content_feature_artifact_v4"
    fields = stored["features"]
    assert "frame_embeddings" not in fields
    assert "frame_timestamps_seconds" not in fields
    assert "heavy_fields_externalized" not in fields
    assert fields["artifact_uri"] is None
    assert [track.get("text_embedding") for track in fields["ocr_tracks"]] == [
        None,
        [],
        None,
        None,
    ]
    assert not any(
        "text_embedding" in segment
        for segment in fields["audio_features"]["asr_segments"]
    )


@pytest.mark.parametrize("encoding", ["json", "npz"])
def test_load_resolves_json_and_npz_artifacts_by_reference(tmp_path, encoding):
    features = _rich_features()
    if encoding == "npz":
        payload = encode_content_feature_artifact_v4(features)
        schema = CONTENT_ARTIFACT_SCHEMA_VERSION_V4
    else:
        payload = canonical_content_feature_bytes(features)
        schema = CONTENT_ARTIFACT_SCHEMA_VERSION_V3
    path = tmp_path / f"artifact.{encoding}"
    path.write_bytes(payload)
    reference = {
        "content_id": "content-v4",
        "uri": str(path),
        "sha256": hashlib.sha256(payload).hexdigest(),
        "schema_version": schema,
        "created_at": 42.0,
    }
    storage = ObjectStorage(
        ObjectStorageConfig(backend="local", download_dir=str(tmp_path))
    )

    loaded = asyncio.run(load_content_feature_artifact(storage, reference))

    expected = features.copy(
        update={
            "artifact_uri": str(path),
            "artifact_sha256": reference["sha256"],
            "artifact_schema_version": schema,
            "artifact_created_at": 42.0,
        }
    )
    assert loaded.dict() == expected.dict()
    # The reference pins the encoding as well as the bytes.
    other = (
        CONTENT_ARTIFACT_SCHEMA_VERSION_V3
        if encoding == "npz"
        else CONTENT_ARTIFACT_SCHEMA_VERSION_V4
    )
    with pytest.raises(ValueError):
        asyncio.run(
            load_content_feature_artifact(
                storage, {**reference, "schema_version": other}
            )
        )


@pytest.mark.parametrize(
    "overrides, message",
    [
        # 0.1 is not a float32 value: float32 would change it.
        ({"frame_embeddings": [[0.1, 0.2]]}, "float32"),
        ({"frame_embeddings": [[1.0, 2.0], [3.0]]}, "one length"),
        ({"frame_timestamps_seconds": [float("nan")]}, "finite"),
        ({"ocr_tracks": [{"text_embedding": [float("inf")]}]}, "finite"),
        # Beyond float32's range.
        ({"ocr_tracks": [{"text_embedding": [1e300]}]}, "float32"),
        # Untyped dict values that numpy would turn into floats.
        ({"ocr_tracks": [{"text_embedding": ["0.5"]}]}, "floats"),
        ({"ocr_tracks": [{"text_embedding": [1, 2]}]}, "floats"),
        ({"ocr_tracks": [{"text_embedding": [True, 0.5]}]}, "floats"),
        ({"ocr_tracks": [{"text_embedding": [10**400]}]}, "floats"),
        ({"ocr_tracks": [{"text_embedding": [[0.5]]}]}, "floats"),
    ],
)
def test_v4_encoder_refuses_features_it_cannot_round_trip(overrides, message):
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # a numpy warning must not escape
        with pytest.raises(ValueError, match=message):
            encode_content_feature_artifact_v4(_rich_features(**overrides))


def test_a_serving_view_is_never_published_as_an_artifact(tmp_path):
    view = _rich_features(
        heavy_fields_externalized=True,
        frame_embeddings=[],
        frame_timestamps_seconds=[],
        ocr_tracks=[],
    )
    storage = ObjectStorage(
        ObjectStorageConfig(backend="local", download_dir=str(tmp_path / "objects"))
    )

    with pytest.raises(ContentFeaturesServingViewError):
        asyncio.run(publish_content_feature_artifact(storage, view))
    with pytest.raises(ContentFeaturesServingViewError):
        canonical_content_feature_bytes(view)
    with pytest.raises(ContentFeaturesServingViewError):
        encode_content_feature_artifact_v4(view)
    assert not (tmp_path / "objects").exists() or not any(
        path.is_file() for path in (tmp_path / "objects").rglob("*")
    )


@pytest.mark.parametrize("with_object_storage", [False, True])
def test_a_serving_view_is_never_persisted(tmp_path, with_object_storage):
    writes = []

    class SystemStore:
        async def upsert_content_feature_artifact(self, *args, **kwargs):
            writes.append("postgres")

    class FeatureStore:
        async def store_content_features(self, *args, **kwargs):
            writes.append("redis")

    storage = (
        ObjectStorage(
            ObjectStorageConfig(
                backend="local", download_dir=str(tmp_path / "objects")
            )
        )
        if with_object_storage
        else None
    )
    view = _rich_features(
        heavy_fields_externalized=True, frame_embeddings=[], ocr_tracks=[]
    )

    with pytest.raises(ContentFeaturesServingViewError):
        asyncio.run(
            persist_content_features(
                view,
                object_storage=storage,
                system_store=SystemStore(),
                feature_store=FeatureStore(),
            )
        )
    assert writes == []


def test_json_artifacts_leave_out_the_serving_view_flag():
    # Keeps v2/v3 bytes, and their checksums, as they were before the flag.
    payload = json.loads(canonical_content_feature_bytes(_rich_features()))

    assert "heavy_fields_externalized" not in payload["features"]


def test_an_artifact_holding_a_serving_view_is_rejected():
    payload = json.loads(canonical_content_feature_bytes(_rich_features()))
    payload["features"]["heavy_fields_externalized"] = True

    with pytest.raises(ValueError, match="serving view"):
        decode_content_feature_artifact(
            json.dumps(payload).encode("utf-8"), CONTENT_ARTIFACT_SCHEMA_VERSION_V3
        )


def _archive(members):
    buffer = io.BytesIO()
    np.savez(buffer, **members)
    return buffer.getvalue()


def _with_features_json(members, change):
    payload = json.loads(members["features_json"].tobytes())
    change(payload)
    encoded = np.frombuffer(json.dumps(payload).encode("utf-8"), dtype=np.uint8)
    return {**members, "features_json": encoded}


def _index(*positions):
    return np.asarray(positions, dtype=np.int64)


_CORRUPTIONS = {
    "not an archive": lambda m: canonical_content_feature_bytes(_rich_features()),
    "member missing": lambda m: _archive(
        {name: array for name, array in m.items() if name != "asr_embeddings"}
    ),
    "member added": lambda m: _archive({**m, "notes": np.zeros(1)}),
    "float64 frames": lambda m: _archive(
        {**m, "frame_embeddings": m["frame_embeddings"].astype(np.float64)}
    ),
    "pickled member": lambda m: _archive(
        {**m, "frame_timestamps": np.array([object()], dtype=object)}
    ),
    "non-finite frames": lambda m: _archive(
        {**m, "frame_embeddings": np.full_like(m["frame_embeddings"], np.nan)}
    ),
    "index out of range": lambda m: _archive(
        {**m, "ocr_embedding_track_index": _index(0, 9)}
    ),
    "index not increasing": lambda m: _archive(
        {**m, "ocr_embedding_track_index": _index(3, 0)}
    ),
    "index shorter than rows": lambda m: _archive(
        {**m, "asr_embedding_segment_index": _index(0)}
    ),
    "track already has one": lambda m: _archive(
        {**m, "ocr_embedding_track_index": _index(1, 3)}
    ),
    "frames also in json": lambda m: _archive(
        _with_features_json(
            m, lambda p: p["features"].__setitem__("frame_embeddings", [])
        )
    ),
    "other schema in json": lambda m: _archive(
        _with_features_json(
            m, lambda p: p.__setitem__("schema_version", "content_feature_artifact_v3")
        )
    ),
    "json not utf-8": lambda m: _archive(
        {**m, "features_json": np.frombuffer(b"\xff\xfe", dtype=np.uint8)}
    ),
}


@pytest.mark.parametrize("corruption", sorted(_CORRUPTIONS))
def test_v4_decoder_rejects_malformed_archives(corruption):
    payload = _CORRUPTIONS[corruption](_v4_members())

    with pytest.raises(ValueError):
        decode_content_feature_artifact(payload, CONTENT_ARTIFACT_SCHEMA_VERSION_V4)


def test_decoded_size_is_counted_the_same_for_every_encoding():
    features = _rich_features()
    from_json, _ = decode_content_feature_artifact(
        canonical_content_feature_bytes(features), CONTENT_ARTIFACT_SCHEMA_VERSION_V3
    )
    from_npz, _ = decode_content_feature_artifact(
        encode_content_feature_artifact_v4(features),
        CONTENT_ARTIFACT_SCHEMA_VERSION_V4,
    )
    # visual, retrieval, timestamps, frames, OCR (two rows), ASR (two rows)
    values = 8 + 8 + 3 + 3 * 8 + 2 * 4 + 2 * 4

    assert estimated_decoded_size(from_json) == estimated_decoded_size(from_npz)
    assert estimated_decoded_size(from_npz) == 16 * 1024 + 32 * values
