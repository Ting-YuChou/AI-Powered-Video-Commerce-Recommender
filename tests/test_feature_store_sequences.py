import json

import pytest

from video_commerce.common.cache_codec import pack_cache_payload
from video_commerce.common.config import CacheConfig, RedisConfig
from video_commerce.data_plane import feature_store as feature_store_module
from video_commerce.data_plane.feature_store import FeatureStore
from video_commerce.common.models import ContentFeatures


class FakePipeline:
    def __init__(self, client):
        self.client = client
        self.ops = []

    def lpush(self, key, *values):
        self.ops.append(("lpush", key, values))

    def ltrim(self, key, start, end):
        self.ops.append(("ltrim", key, start, end))

    def expire(self, key, ttl):
        self.ops.append(("expire", key, ttl))

    def setex(self, key, ttl, value):
        self.ops.append(("setex", key, ttl, value))

    def get(self, key):
        self.ops.append(("get", key))
        self.client.get_calls.append(key)

    def zrange(self, key, start, end):
        self.ops.append(("zrange", key, start, end))

    def zrevrangebyscore(self, key, maximum, minimum, start=0, num=None):
        self.ops.append(("zrevrangebyscore", key, maximum, minimum, start, num))

    def zadd(self, key, mapping):
        self.ops.append(("zadd", key, mapping))

    def zremrangebyrank(self, key, start, end):
        self.ops.append(("zremrangebyrank", key, start, end))

    async def execute(self):
        results = []
        for op in self.ops:
            if op[0] == "lpush":
                _, key, values = op
                bucket = self.client.data.setdefault(key, [])
                for value in values:
                    bucket.insert(0, value)
            elif op[0] == "ltrim":
                _, key, start, end = op
                self.client.data[key] = self.client.data.get(key, [])[start : end + 1]
            elif op[0] == "setex":
                _, key, _ttl, value = op
                self.client.data[key] = value
            elif op[0] == "get":
                _, key = op
                results.append(self.client.data.get(key))
            elif op[0] == "zrange":
                _, key, start, end = op
                values = self.client.data.get(key, [])
                results.append(values[start:] if end == -1 else values[start : end + 1])
            elif op[0] == "zrevrangebyscore":
                _, key, maximum, minimum, start, num = op
                max_value = float(str(maximum).lstrip("("))
                exclusive = str(maximum).startswith("(")
                eligible = []
                for value in self.client.data.get(key, []):
                    try:
                        payload = json.loads(value)
                        score = float(
                            payload.get("occurred_at", payload.get("timestamp", 0))
                        )
                    except (TypeError, ValueError, json.JSONDecodeError):
                        score = 0.0
                    if score >= float(minimum) and (
                        score < max_value if exclusive else score <= max_value
                    ):
                        eligible.append((score, value))
                eligible.sort(key=lambda item: item[0], reverse=True)
                selected = [value for _, value in eligible]
                results.append(
                    selected[start : start + num] if num else selected[start:]
                )
            elif op[0] == "zadd":
                _, key, mapping = op
                bucket = self.client.data.setdefault(key, [])
                bucket.extend(mapping)
            elif op[0] == "zremrangebyrank":
                _, key, start, end = op
                bucket = self.client.data.get(key, [])
                if end < 0:
                    end = len(bucket) + end
                if end >= start:
                    del bucket[start : end + 1]
        return results


class FakeRedis:
    def __init__(self):
        self.data = {}
        self.lrange_calls = []
        self.get_calls = []
        self.eval_calls = []

    def pipeline(self, transaction=False):
        return FakePipeline(self)

    async def lrange(self, key, start, end):
        self.lrange_calls.append((key, start, end))
        return self.data.get(key, [])[start : end + 1]

    async def zrange(self, key, start, end):
        values = self.data.get(key, [])
        if end == -1:
            return values[start:]
        return values[start : end + 1]

    async def zrevrange(self, key, start, end):
        values = list(reversed(self.data.get(key, [])))
        if end == -1:
            return values[start:]
        return values[start : end + 1]

    async def get(self, key):
        self.get_calls.append(key)
        return self.data.get(key)

    async def eval(self, script, numkeys, *args):
        self.eval_calls.append((script, numkeys, args))
        assert numkeys == 2
        return [self.data.get(args[0]), self.data.get(args[1])]

    async def mget(self, keys):
        self.get_calls.extend(keys)
        return [self.data.get(key) for key in keys]

    async def scan_iter(self, match=None, count=None):
        prefix = (match or "").rstrip("*")
        for key in list(self.data):
            if not match or key.startswith(prefix):
                yield key

    async def setex(self, key, ttl, value):
        self.data[key] = value


@pytest.mark.asyncio
async def test_log_user_interactions_batch_preserves_sequence_fields():
    store = FeatureStore(RedisConfig(), CacheConfig())
    fake = FakeRedis()
    store.redis_client = fake

    await store.log_user_interactions_batch(
        "u1",
        [
            {
                "event_id": "e1",
                "schema_version": 1,
                "product_id": "p1",
                "action": "view",
                "timestamp": 1.0,
                "occurred_at": 1.0,
                "context": {"page": "home"},
            },
            {
                "event_id": "e2",
                "schema_version": 1,
                "product_id": "p2",
                "action": "click",
                "timestamp": 2.0,
                "occurred_at": 2.0,
                "context": {"page": "home"},
            },
        ],
    )

    newest = json.loads(fake.data["ui:u1"][0])
    assert newest["event_id"] == "e2"
    assert newest["occurred_at"] == 2.0
    assert newest["schema_version"] == 1
    assert len(fake.data["uiza:click:u1"]) == 1
    assert "uiza:view:u1" not in fake.data


@pytest.mark.asyncio
async def test_get_user_sequence_returns_positive_events_oldest_to_newest():
    store = FeatureStore(RedisConfig(), CacheConfig())
    fake = FakeRedis()
    store.redis_client = fake
    fake.data["ui:u1"] = [
        json.dumps(
            {
                "product_id": "p4",
                "action": "purchase",
                "timestamp": 4.0,
                "occurred_at": 4.0,
                "event_id": "e4",
            }
        ),
        "not-json",
        json.dumps(
            {
                "product_id": "p3",
                "action": "remove_from_cart",
                "timestamp": 3.0,
                "occurred_at": 3.0,
                "event_id": "e3",
            }
        ),
        json.dumps(
            {
                "product_id": "p2",
                "action": "click",
                "timestamp": 2.0,
                "occurred_at": 2.0,
                "event_id": "e2",
            }
        ),
        json.dumps(
            {
                "product_id": "p1",
                "action": "view",
                "timestamp": 1.0,
                "occurred_at": 1.0,
                "event_id": "e1",
            }
        ),
    ]

    sequence = await store.get_user_sequence("u1", limit=10)

    assert [event["product_id"] for event in sequence] == ["p1", "p2", "p4"]
    assert [event["event_id"] for event in sequence] == ["e1", "e2", "e4"]


@pytest.mark.asyncio
async def test_get_din_behavior_sequences_reads_action_zsets_in_one_pipeline():
    store = FeatureStore(RedisConfig(), CacheConfig())
    fake = FakeRedis()
    store.redis_client = fake
    fake.data["uiza:click:u1"] = [
        json.dumps(
            {
                "product_id": "p1",
                "action": "click",
                "occurred_at": 10.0,
                "available_at": 10.0,
                "event_id": "e1",
            }
        )
    ]
    fake.data["uiza:cart:u1"] = [
        json.dumps(
            {
                "product_id": "p2",
                "action": "add_to_cart",
                "occurred_at": 20.0,
                "available_at": 20.0,
                "event_id": "e2",
            }
        )
    ]

    sequences = await store.get_din_behavior_sequences("u1", as_of_ts=30.0, last_n=2)

    assert sequences.actions["click"].product_ids == ("", "p1")
    assert sequences.actions["cart"].product_ids == ("", "p2")
    assert sequences.actions["purchase"].mask == (False, False)


@pytest.mark.asyncio
async def test_get_din_behavior_sequences_fails_closed_on_official_corruption():
    store = FeatureStore(RedisConfig(), CacheConfig())
    fake = FakeRedis()
    store.redis_client = fake
    fake.data["uiza:click:u1"] = ["not-json"]

    with pytest.raises(RuntimeError, match="invalid data"):
        await store.get_din_behavior_sequences("u1", as_of_ts=30.0, last_n=2)

    assert store.din_sequence_decode_failures == 1


@pytest.mark.asyncio
async def test_get_din_behavior_sequences_filters_by_score_before_last_n():
    store = FeatureStore(RedisConfig(), CacheConfig())
    fake = FakeRedis()
    store.redis_client = fake
    fake.data["uiza:click:u1"] = [
        json.dumps(
            {
                "product_id": product_id,
                "action": "click",
                "occurred_at": occurred_at,
                "event_id": product_id,
            }
        )
        for product_id, occurred_at in (
            ("valid-1", 10.0),
            ("valid-2", 20.0),
            ("future-1", 40.0),
            ("future-2", 50.0),
        )
    ]

    sequences = await store.get_din_behavior_sequences("u1", as_of_ts=30.0, last_n=2)

    assert sequences.actions["click"].product_ids == ("valid-1", "valid-2")


@pytest.mark.asyncio
async def test_user_sequence_token_changes_after_new_positive_event():
    store = FeatureStore(RedisConfig(), CacheConfig())
    fake = FakeRedis()
    store.redis_client = fake
    fake.data["ui:u1"] = [
        json.dumps(
            {
                "product_id": "p1",
                "action": "view",
                "timestamp": 1.0,
                "occurred_at": 1.0,
                "event_id": "e1",
            }
        ),
    ]

    first = await store.get_user_sequence_token("u1")
    fake.data["ui:u1"].insert(
        0,
        json.dumps(
            {
                "product_id": "p2",
                "action": "click",
                "timestamp": 2.0,
                "occurred_at": 2.0,
                "event_id": "e2",
            }
        ),
    )
    second = await store.refresh_user_sequence_token("u1")

    assert first != second
    assert second["length"] == 2
    assert second["latest_event_id"] == "e2"


@pytest.mark.asyncio
async def test_user_sequence_token_uses_compact_cached_token_without_lrange():
    store = FeatureStore(RedisConfig(), CacheConfig())
    fake = FakeRedis()
    store.redis_client = fake
    fake.data["ust:200:u1"] = json.dumps(
        {
            "length": 2,
            "latest_event_id": "e2",
            "latest_occurred_at": 2.0,
            "latest_product_id": "p2",
            "latest_action": "click",
        }
    )
    fake.data["ui:u1"] = [
        json.dumps(
            {
                "product_id": "p1",
                "action": "view",
                "timestamp": 1.0,
                "occurred_at": 1.0,
                "event_id": "e1",
            }
        ),
    ]

    token = await store.get_user_sequence_token("u1")

    assert token["latest_event_id"] == "e2"
    assert token["latest_product_id"] == "p2"


@pytest.mark.asyncio
async def test_log_user_interactions_batch_refreshes_compact_sequence_token():
    store = FeatureStore(RedisConfig(), CacheConfig())
    fake = FakeRedis()
    store.redis_client = fake

    await store.log_user_interactions_batch(
        "u1",
        [
            {
                "event_id": "e1",
                "product_id": "p1",
                "action": "view",
                "timestamp": 1.0,
                "occurred_at": 1.0,
            },
            {
                "event_id": "e2",
                "product_id": "p2",
                "action": "click",
                "timestamp": 2.0,
                "occurred_at": 2.0,
            },
        ],
    )

    token = json.loads(fake.data["ust:200:u1"])
    assert token["length"] == 2
    assert token["latest_event_id"] == "e2"


@pytest.mark.asyncio
async def test_get_user_interactions_reads_flink_zset_newest_first():
    store = FeatureStore(RedisConfig(), CacheConfig())
    fake = FakeRedis()
    store.redis_client = fake
    fake.data["uiz:u1"] = [
        json.dumps(
            {
                "product_id": "p1",
                "action": "view",
                "timestamp": 1.0,
                "occurred_at": 1.0,
                "event_id": "e1",
            }
        ),
        json.dumps(
            {
                "product_id": "p2",
                "action": "click",
                "timestamp": 2.0,
                "occurred_at": 2.0,
                "event_id": "e2",
            }
        ),
    ]

    interactions = await store.get_user_interactions("u1", limit=10)

    assert [event["event_id"] for event in interactions] == ["e2", "e1"]


@pytest.mark.asyncio
async def test_get_realtime_window_features_decodes_flink_payloads():
    store = FeatureStore(RedisConfig(), CacheConfig())
    fake = FakeRedis()
    store.redis_client = fake
    fake.data["rtwf:user:u1:5m"] = json.dumps(
        {
            "schema_version": 1,
            "entity_type": "user",
            "entity_id": "u1",
            "window": "5m",
            "views": 10,
            "clicks": 2,
            "add_to_cart": 1,
            "purchases": 1,
            "total_events": 14,
            "click_through_rate": 0.2,
            "conversion_rate": 0.5,
            "window_start": 100.0,
            "window_end": 400.0,
        }
    )

    features = await store.get_realtime_window_features("user", "u1")

    assert features["5m"].views == 10
    assert features["5m"].click_through_rate == 0.2


@pytest.mark.asyncio
async def test_get_realtime_window_features_uses_official_namespace_by_default():
    store = FeatureStore(RedisConfig(), CacheConfig())
    fake = FakeRedis()
    store.redis_client = fake

    await store.get_realtime_window_features("user", "u1", windows=("5m",))

    assert fake.get_calls == ["rtwf:user:u1:5m"]


@pytest.mark.asyncio
async def test_get_realtime_window_features_can_read_shadow_namespace_explicitly():
    store = FeatureStore(RedisConfig(), CacheConfig())
    fake = FakeRedis()
    store.redis_client = fake

    await store.get_realtime_window_features(
        "user", "u1", namespace="shadow", windows=("5m",)
    )

    assert fake.get_calls == ["flink:shadow:rtwf:user:u1:5m"]


@pytest.mark.asyncio
async def test_cold_user_serving_context_does_not_fallback_to_lrange():
    store = FeatureStore(RedisConfig(), CacheConfig())
    fake = FakeRedis()
    store.redis_client = fake

    features, token = await store.get_user_serving_context("cold-user")

    assert features.user_id == "cold-user"
    assert token["length"] == 0
    assert fake.lrange_calls == []


@pytest.mark.asyncio
async def test_serving_context_reads_feature_and_token_atomically_with_lua():
    store = FeatureStore(RedisConfig(), CacheConfig())
    fake = FakeRedis()
    store.redis_client = fake
    fake.data["uf:warm-user"] = pack_cache_payload(
        "user_features",
        {"user_id": "warm-user", "total_interactions": 1},
    )
    fake.data["ust:200:warm-user"] = json.dumps(
        {
            "length": 1,
            "latest_event_id": "e1",
            "latest_occurred_at": 1.0,
            "latest_product_id": "p1",
            "latest_action": "click",
            "state_epoch": 3,
            "generation": 8,
            "snapshot_digest": "abc",
        }
    )

    features, token = await store.get_user_serving_context("warm-user")

    assert features.total_interactions == 1
    assert token["state_epoch"] == 3
    assert token["generation"] == 8
    assert token["snapshot_digest"] == "abc"
    assert len(fake.eval_calls) == 1
    assert fake.get_calls == []


@pytest.mark.asyncio
async def test_unknown_user_snapshot_skips_feature_and_token_reads():
    store = FeatureStore(RedisConfig(), CacheConfig())
    fake = FakeRedis()
    store.redis_client = fake
    store._known_user_snapshot_loaded_at = 1.0

    features, token = await store.get_user_serving_context("cold-user")

    assert features.user_id == "cold-user"
    assert token["length"] == 0
    assert fake.get_calls == []
    assert fake.lrange_calls == []


@pytest.mark.asyncio
async def test_warm_user_missing_sequence_token_keeps_lrange_fallback():
    store = FeatureStore(RedisConfig(), CacheConfig())
    fake = FakeRedis()
    store.redis_client = fake
    await store._set_user_features(
        "warm-user", store._default_user_features("warm-user")
    )
    fake.data["ui:warm-user"] = [
        json.dumps(
            {
                "product_id": "p1",
                "action": "view",
                "timestamp": 1.0,
                "occurred_at": 1.0,
                "event_id": "e1",
            }
        )
    ]

    _, token = await store.get_user_serving_context("warm-user")

    assert token["length"] == 1
    assert fake.lrange_calls


@pytest.mark.asyncio
async def test_content_feature_snapshot_skips_unknown_content_redis_read():
    store = FeatureStore(RedisConfig(), CacheConfig())
    fake = FakeRedis()
    store.redis_client = fake
    store.configure_content_feature_snapshot(enabled=True, max_items=100)
    await store.refresh_content_feature_snapshot()

    result = await store.get_content_features("missing-content")

    assert result is None
    assert "cf:missing-content" not in fake.get_calls


@pytest.mark.asyncio
async def test_content_feature_snapshot_serves_known_content_from_memory():
    store = FeatureStore(RedisConfig(), CacheConfig())
    fake = FakeRedis()
    store.redis_client = fake
    features = ContentFeatures(
        content_id="content-1",
        visual_embedding=[0.1, 0.2],
        audio_features={
            "has_audio": True,
            "audio_transcript": "手機 headphones",
            "transcription_status": "completed",
            "speech_categories": ["electronics"],
        },
    )
    fake.data["cf:content-1"] = pack_cache_payload("content_features", features.dict())
    store.configure_content_feature_snapshot(enabled=True, max_items=100)

    count = await store.refresh_content_feature_snapshot()
    fake.get_calls.clear()
    result = await store.get_content_features("content-1")

    assert count == 1
    assert result == features
    assert result.audio_features.audio_transcript == "手機 headphones"
    assert fake.get_calls == []


class KnownUserMissingSpy:
    def __init__(self):
        self.count = 0

    def record_known_user_features_missing(self):
        self.count += 1


@pytest.mark.asyncio
async def test_known_user_with_expired_uf_key_is_counted():
    spy = KnownUserMissingSpy()
    store = FeatureStore(RedisConfig(), CacheConfig(), observability=spy)
    fake = FakeRedis()
    store.redis_client = fake
    fake.data["ust:200:returning-user"] = json.dumps(
        {"length": 3, "latest_event_id": "e3", "latest_occurred_at": 3.0}
    )
    store.mark_user_known("snapshot-user")

    features, _ = await store.get_user_serving_context("returning-user")
    await store.get_user_serving_context("snapshot-user")
    await store.get_user_serving_context("cold-user")

    assert features.total_interactions == 0
    assert spy.count == 2


@pytest.mark.asyncio
async def test_known_user_with_uf_key_is_not_counted():
    spy = KnownUserMissingSpy()
    store = FeatureStore(RedisConfig(), CacheConfig(), observability=spy)
    fake = FakeRedis()
    store.redis_client = fake
    fake.data["uf:warm-user"] = pack_cache_payload(
        "user_features",
        {"user_id": "warm-user", "total_interactions": 1},
    )
    store.mark_user_known("warm-user")

    await store.get_user_serving_context("warm-user")

    assert spy.count == 0


def test_known_user_missing_counter_is_exported():
    from video_commerce.common.observability import ObservabilityManager

    observability = ObservabilityManager()
    observability.record_known_user_features_missing()

    assert (
        observability.registry.get_sample_value(
            "video_commerce_user_features_missing_known_user_total"
        )
        == 1.0
    )


def _content(index):
    return ContentFeatures(content_id=f"c{index}", visual_embedding=[float(index)])


@pytest.mark.asyncio
async def test_content_features_in_memory_are_bounded_without_a_snapshot(
    monkeypatch,
):
    # Content workers and backfills store every video they process and never
    # load a snapshot: only recently used features stay in memory.
    monkeypatch.setattr(feature_store_module, "CONTENT_FEATURES_MEMORY_CACHE_ITEMS", 3)
    store = FeatureStore(RedisConfig(), CacheConfig())
    fake = FakeRedis()
    store.redis_client = fake

    for index in range(5):
        await store.store_content_features(f"c{index}", _content(index))
    assert list(store._content_features_memory_cache) == ["c2", "c3", "c4"]

    # Reading an entry keeps it; storing another drops the least recent.
    assert (await store.get_content_features("c2")).visual_embedding == [2.0]
    await store.store_content_features("c5", _content(5))
    assert list(store._content_features_memory_cache) == ["c4", "c2", "c5"]

    # A dropped entry is read from Redis again.
    fake.get_calls.clear()
    assert (await store.get_content_features("c0")).visual_embedding == [0.0]
    assert fake.get_calls == ["cf:c0"]
    assert list(store._content_features_memory_cache) == ["c2", "c5", "c0"]


@pytest.mark.asyncio
async def test_recommendation_keeps_as_many_features_as_its_snapshot(monkeypatch):
    # With the snapshot turned off, the cache still serves repeated reads.
    monkeypatch.setattr(feature_store_module, "CONTENT_FEATURES_MEMORY_CACHE_ITEMS", 2)
    store = FeatureStore(RedisConfig(), CacheConfig())
    store.redis_client = FakeRedis()
    store.configure_content_feature_snapshot(enabled=False, max_items=4)

    for index in range(5):
        await store.store_content_features(f"c{index}", _content(index))

    assert list(store._content_features_memory_cache) == ["c1", "c2", "c3", "c4"]


@pytest.mark.asyncio
async def test_without_a_snapshot_limit_only_an_enabled_snapshot_is_unbounded(
    monkeypatch,
):
    monkeypatch.setattr(feature_store_module, "CONTENT_FEATURES_MEMORY_CACHE_ITEMS", 2)
    store = FeatureStore(RedisConfig(), CacheConfig())
    store.redis_client = FakeRedis()

    store.configure_content_feature_snapshot(enabled=False, max_items=0)
    for index in range(4):
        await store.store_content_features(f"c{index}", _content(index))
    assert list(store._content_features_memory_cache) == ["c2", "c3"]

    # An unlimited snapshot fills the cache with all of Redis.
    store.configure_content_feature_snapshot(enabled=True, max_items=0)
    for index in range(4):
        await store.store_content_features(f"c{index}", _content(index))
    assert len(store._content_features_memory_cache) == 4


@pytest.mark.asyncio
async def test_known_content_ids_are_kept_only_once_a_snapshot_has_loaded():
    # Content workers never load a snapshot: their id set must not grow.
    store = FeatureStore(RedisConfig(), CacheConfig())
    fake = FakeRedis()
    store.redis_client = fake
    for index in range(3):
        await store.store_content_features(f"c{index}", _content(index))
    assert store._known_content_feature_ids == set()

    store.configure_content_feature_snapshot(enabled=True, max_items=100)
    await store.refresh_content_feature_snapshot()
    await store.store_content_features("c3", _content(3))
    assert store._known_content_feature_ids == {"c0", "c1", "c2", "c3"}


@pytest.mark.asyncio
async def test_a_refresh_keeps_content_stored_while_it_ran(monkeypatch):
    store = FeatureStore(RedisConfig(), CacheConfig())

    class StoreDuringRefresh(FakeRedis):
        stored = False

        async def mget(self, keys):
            values = await super().mget(keys)
            if not self.stored:
                # SCAN has passed: "late" is not among the keys it loads.
                self.stored = True
                await store.store_content_features("late", _content(9))
                # A newer copy than the one this batch read for c0.
                await store.store_content_features(
                    "c0", ContentFeatures(content_id="c0", visual_embedding=[7.0])
                )
            return values

    fake = StoreDuringRefresh()
    store.redis_client = fake
    for index in range(2):
        fake.data[f"cf:c{index}"] = pack_cache_payload(
            "content_features", _content(index).dict()
        )
    store.configure_content_feature_snapshot(enabled=True, max_items=100)

    await store.refresh_content_feature_snapshot()  # the first load
    assert store._known_content_feature_ids == {"c0", "c1", "late"}
    fake.get_calls.clear()
    assert (await store.get_content_features("late")).visual_embedding == [9.0]
    assert (await store.get_content_features("c0")).visual_embedding == [7.0]
    assert fake.get_calls == []
    assert list(store._content_features_memory_cache)[-2:] == ["late", "c0"]

    # A later refresh, with the snapshot already loaded, keeps them too.
    fake.stored = False
    del fake.data["cf:late"]  # stored again during the refresh below
    await store.refresh_content_feature_snapshot()
    assert "late" in store._known_content_feature_ids
    assert (await store.get_content_features("late")).visual_embedding == [9.0]
    assert store._content_feature_refresh_marks == []


@pytest.mark.asyncio
async def test_a_refresh_without_configuration_keeps_its_snapshot(monkeypatch):
    monkeypatch.setattr(feature_store_module, "CONTENT_FEATURES_MEMORY_CACHE_ITEMS", 2)
    store = FeatureStore(RedisConfig(), CacheConfig())
    fake = FakeRedis()
    store.redis_client = fake
    for index in range(5):
        fake.data[f"cf:c{index}"] = pack_cache_payload(
            "content_features", _content(index).dict()
        )

    assert await store.refresh_content_feature_snapshot() == 5
    await store.store_content_features("c5", _content(5))

    assert list(store._content_features_memory_cache) == [
        "c0",
        "c1",
        "c2",
        "c3",
        "c4",
        "c5",
    ]


@pytest.mark.asyncio
async def test_a_loaded_snapshot_sets_the_memory_bound(monkeypatch):
    monkeypatch.setattr(feature_store_module, "CONTENT_FEATURES_MEMORY_CACHE_ITEMS", 2)
    store = FeatureStore(RedisConfig(), CacheConfig())
    fake = FakeRedis()
    store.redis_client = fake
    for index in range(4):
        fake.data[f"cf:c{index}"] = pack_cache_payload(
            "content_features", _content(index).dict()
        )
    store.configure_content_feature_snapshot(enabled=True, max_items=5)

    assert await store.refresh_content_feature_snapshot() == 4
    # The snapshot is larger than the default bound and stays whole.
    assert list(store._content_features_memory_cache) == ["c0", "c1", "c2", "c3"]

    await store.store_content_features("c4", _content(4))
    await store.store_content_features("c5", _content(5))
    assert list(store._content_features_memory_cache) == [
        "c1",
        "c2",
        "c3",
        "c4",
        "c5",
    ]
