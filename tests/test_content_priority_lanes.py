"""Priority lanes: topic routing, lane-ordered consumption, and queue metrics."""

import re
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from aiokafka.errors import CommitFailedError, ConsumerStoppedError, IllegalStateError

from video_commerce.common.config import Config, KafkaConfig
from video_commerce.common.content_priority import (
    content_priority_rank,
    normalize_content_priority,
)
from video_commerce.common.observability import ObservabilityManager
from video_commerce.data_plane import kafka_client
from video_commerce.data_plane.kafka_client import (
    KafkaConsumerClient,
    KafkaManager,
    NonRetryableProcessingError,
    PriorityLaneConsumer,
    TopicPartition,
)
from video_commerce.data_plane.system_store import prepare_content_task
from video_commerce.services.content_task_publisher.main import ContentTaskPublisher
from video_commerce.services.content_worker import video_processor

ROOT = Path(__file__).resolve().parents[1]
HIGH, NORMAL, LOW = (
    "video-processing-tasks-high",
    "video-processing-tasks",
    "video-processing-tasks-low",
)
LANES = [HIGH, NORMAL, LOW]


def _kafka_config(**overrides):
    """KafkaConfig with the lane settings pinned (CI runs with the Compose env)."""
    values = {
        "enable": True,
        "consumer_enable_auto_commit": False,
        "video_processing_high_topic": HIGH,
        "video_processing_topic": NORMAL,
        "video_processing_low_topic": LOW,
        "video_priority_lanes_enabled": False,
        "video_priority_lanes_consumer_enabled": False,
        "priority_starvation_limit": 8,
        "consumer_group_id": "video-commerce-group",
    }
    values.update(overrides)
    return KafkaConfig(**values)


# --- Priorities and config ----------------------------------------------------


@pytest.mark.parametrize(
    "priority, expected, rank",
    [
        ("high", "high", 0),
        ("normal", "normal", 1),
        ("low", "low", 2),
        (" HIGH ", "high", 0),
        ("urgent", "normal", 1),
        (None, "normal", 1),
    ],
)
def test_priorities_normalize_to_a_known_lane(priority, expected, rank):
    assert normalize_content_priority(priority) == expected
    assert content_priority_rank(priority) == rank


def test_lanes_off_route_every_priority_to_the_single_topic():
    config = _kafka_config()

    assert config.video_processing_lane_topics() == LANES
    assert config.video_processing_consumed_topics() == [NORMAL]
    for priority in ("high", "normal", "low", None):
        assert config.video_processing_topic_for(priority) == NORMAL


def test_lanes_on_route_by_priority_and_workers_consume_every_lane():
    config = _kafka_config(video_priority_lanes_enabled=True)

    assert config.video_processing_topic_for("high") == HIGH
    assert config.video_processing_topic_for("normal") == NORMAL
    assert config.video_processing_topic_for("low") == LOW
    assert config.video_processing_topic_for("unknown") == NORMAL
    assert config.video_processing_consumed_topics() == LANES


def test_consumer_flag_alone_consumes_lanes_without_routing_to_them():
    config = _kafka_config(video_priority_lanes_consumer_enabled=True)

    assert config.video_processing_consumed_topics() == LANES
    assert config.video_processing_topic_for("high") == NORMAL


def test_starvation_limit_must_be_positive():
    with pytest.raises(ValueError):
        _kafka_config(priority_starvation_limit=0)


def test_lane_topics_must_differ_only_when_lanes_are_used(monkeypatch):
    monkeypatch.setenv("KAFKA_VIDEO_PROCESSING_TOPIC", NORMAL)
    monkeypatch.setenv("KAFKA_VIDEO_PROCESSING_LOW_TOPIC", LOW)
    monkeypatch.setenv("KAFKA_VIDEO_PROCESSING_HIGH_TOPIC", NORMAL)
    monkeypatch.setenv("KAFKA_VIDEO_PRIORITY_LANES_ENABLED", "false")
    monkeypatch.setenv("KAFKA_VIDEO_PRIORITY_LANES_CONSUMER_ENABLED", "false")
    Config()  # lanes off: the high topic is unused

    monkeypatch.setenv("KAFKA_VIDEO_PRIORITY_LANES_CONSUMER_ENABLED", "true")
    with pytest.raises(ValueError):
        Config()

    monkeypatch.setenv("KAFKA_VIDEO_PRIORITY_LANES_CONSUMER_ENABLED", "false")
    monkeypatch.setenv("KAFKA_VIDEO_PRIORITY_LANES_ENABLED", "true")
    with pytest.raises(ValueError):
        Config()


@pytest.mark.parametrize(
    "env_name, field, helm_key",
    [
        (
            "KAFKA_VIDEO_PRIORITY_LANES_ENABLED",
            "video_priority_lanes_enabled",
            "videoPriorityLanesEnabled",
        ),
        (
            "KAFKA_VIDEO_PRIORITY_LANES_CONSUMER_ENABLED",
            "video_priority_lanes_consumer_enabled",
            "videoPriorityLanesConsumerEnabled",
        ),
        (
            "KAFKA_PRIORITY_STARVATION_LIMIT",
            "priority_starvation_limit",
            "priorityStarvationLimit",
        ),
    ],
)
def test_lane_defaults_match_compose_helm_and_env_example(env_name, field, helm_key):
    default = KafkaConfig.__fields__[field].default
    rendered = str(default).lower() if isinstance(default, bool) else str(default)

    compose = (ROOT / "docker-compose.yml").read_text()
    assert f"{env_name}: ${{{env_name}:-{rendered}}}" in compose
    values = yaml.safe_load((ROOT / "charts/video-commerce/values.yaml").read_text())
    assert values["external"]["kafka"][helm_key] == default
    configmap = (
        ROOT / "charts/video-commerce/templates/backend-configmap.yaml"
    ).read_text()
    assert (
        f"{env_name}: {{{{ .Values.external.kafka.{helm_key} | quote }}}}" in configmap
    )
    assert f"\n{env_name}={rendered}\n" in (ROOT / ".env.example").read_text()


def test_compose_and_helm_create_every_lane_topic():
    compose = (ROOT / "docker-compose.yml").read_text()
    values = yaml.safe_load((ROOT / "charts/video-commerce/values.yaml").read_text())
    helm_topics = values["kafkaTopicInitJob"]["topics"]

    for topic in LANES:
        assert (
            f"--create --if-not-exists --topic {topic} --partitions 12" in compose
        ), topic
        # A lane that already exists with fewer partitions is grown too.
        assert f"--alter --topic {topic} --partitions 12 2>/dev/null || true" in (
            compose
        ), topic
        assert helm_topics[topic]["partitions"] == 12, topic
        assert helm_topics[topic]["alterPartitions"] is True, topic


# --- Producer routing ---------------------------------------------------------


class _RecordingProducer:
    def __init__(self):
        self.sent = []

    async def send(self, *, topic, value, key, headers):
        self.sent.append((topic, value["priority"]))
        return True


def _task_payload(priority):
    return prepare_content_task(
        content_id=f"content-{priority}",
        pipeline_version="pipeline-v1",
        storage_path=f"s3://bucket/raw/content-{priority}.mp4",
        filename="clip.mp4",
        user_id="user-1",
        priority=priority,
        request_id="request-1",
        timestamp=100.0,
    ).payload


@pytest.mark.asyncio
@pytest.mark.parametrize("lanes_enabled", [False, True])
async def test_staged_tasks_and_legacy_sends_route_by_priority(lanes_enabled):
    manager = KafkaManager(_kafka_config(video_priority_lanes_enabled=lanes_enabled))
    manager.producer = _RecordingProducer()

    for priority in ("high", "normal", "low"):
        assert await manager.publish_video_processing_task_payload(
            _task_payload(priority)
        )
        assert await manager.send_video_processing_task(
            content_id=f"legacy-{priority}",
            file_path="/tmp/clip.mp4",
            priority=priority,
        )

    expected = {"high": HIGH, "normal": NORMAL, "low": LOW}
    for topic, priority in manager.producer.sent:
        assert topic == (expected[priority] if lanes_enabled else NORMAL)
    assert len(manager.producer.sent) == 6


# --- Lane consumer --------------------------------------------------------------


class _FakeLaneConsumer:
    """aiokafka's getmany() over per-partition logs with fetch positions.

    ``arrivals`` are produced during idle waits (no partitions given; with none
    left the wait stops the consumer), ``during_wait`` during waits for
    partitions being fetched again (with none left the wait times out).
    """

    def __init__(self, partitions):
        self.assigned = set(partitions)
        self.log = {}
        self.position = {}
        self.idle_order = []
        self.arrivals = []
        self.during_wait = []
        self.calls = []
        self.waits = []
        self.commits = []
        self.lost_commits = set()
        self.seeks = []

    def produce(self, topic, partition, name):
        tp = TopicPartition(topic, partition)
        records = self.log.setdefault(tp, [])
        self.position.setdefault(tp, 0)
        records.append(
            SimpleNamespace(
                topic=topic,
                partition=partition,
                offset=len(records),
                key=name,
                value={"content_id": name},
                headers=[],
            )
        )

    def assignment(self):
        return set(self.assigned)

    def highwater(self, tp):
        # Everything produced counts as fetched.
        return len(self.log.get(tp, []))

    def _take(self, partitions):
        for tp in partitions:
            if tp in self.assigned and self.position.get(tp, 0) < len(
                self.log.get(tp, [])
            ):
                record = self.log[tp][self.position[tp]]
                self.position[tp] += 1
                return {tp: [record]}
        return {}

    async def getmany(self, *partitions, timeout_ms=0, max_records=None):
        assert max_records == 1
        self.calls.append((tuple(partitions), timeout_ms))
        wanted = partitions or self.idle_order or sorted(self.assigned)
        taken = self._take(wanted)
        if taken or not timeout_ms:
            return taken
        if partitions:
            self.waits.append((tuple(partitions), timeout_ms))
            batch = self.during_wait.pop(0) if self.during_wait else []
        elif self.arrivals:
            batch = self.arrivals.pop(0)
        else:
            raise ConsumerStoppedError()  # ends consume()
        for topic, partition, name in batch:
            self.produce(topic, partition, name)
        return self._take(wanted)

    async def commit(self, offsets):
        [(tp, offset)] = offsets.items()
        if self.log[tp][offset - 1].key in self.lost_commits:
            raise CommitFailedError("the group rebalanced")
        self.commits.append(offsets)

    def seek(self, tp, offset):
        if tp not in self.assigned:
            raise IllegalStateError(f"No current assignment for partition {tp}")
        self.seeks.append((tp, offset))
        self.position[tp] = offset


def _lane_consumer(fake, *, limit=8, handler=None, dead_letter=False):
    config = _kafka_config(
        dead_letter_enable=dead_letter,
        consumer_handler_retries=1,
    )
    client = PriorityLaneConsumer(
        config, LANES, group_id="content-processor", starvation_limit=limit
    )
    client.consumer = fake
    client.is_connected = True
    processed = []

    async def record(topic, key, value, headers):
        processed.append(value["content_id"])
        if handler is not None:
            await handler(value["content_id"])

    for topic in LANES:
        client.register_handler(topic, record)
    return client, processed


def _all_lanes(partitions=1):
    return [
        TopicPartition(topic, partition)
        for topic in LANES
        for partition in range(partitions)
    ]


@pytest.mark.asyncio
async def test_lane_consumer_takes_the_highest_ready_lane_first():
    fake = _FakeLaneConsumer(_all_lanes(partitions=2))
    fake.produce(LOW, 0, "low-1")
    fake.produce(NORMAL, 1, "normal-1")
    fake.produce(HIGH, 1, "high-1")
    fake.produce(LOW, 1, "low-2")
    fake.produce(HIGH, 0, "high-2")
    client, processed = _lane_consumer(fake)

    await client.consume()

    assert processed[:2] == ["high-1", "high-2"] or processed[:2] == [
        "high-2",
        "high-1",
    ]
    assert processed[2] == "normal-1"
    assert sorted(processed[3:]) == ["low-1", "low-2"]
    # Every record's offset was committed after it was handled.
    committed = [offsets for offsets in fake.commits]
    assert len(committed) == 5
    assert {TopicPartition(HIGH, 1): 1} in committed
    assert client.is_running is False


@pytest.mark.asyncio
async def test_lane_consumer_serves_a_waiting_lower_lane_after_the_starvation_limit():
    fake = _FakeLaneConsumer(_all_lanes())
    for index in range(7):
        fake.produce(HIGH, 0, f"high-{index}")
    fake.produce(LOW, 0, "low-0")
    fake.produce(LOW, 0, "low-1")
    client, processed = _lane_consumer(fake, limit=3)

    await client.consume()

    assert processed == [
        "high-0",
        "high-1",
        "high-2",
        "low-0",
        "high-3",
        "high-4",
        "high-5",
        "low-1",
        "high-6",
    ]


@pytest.mark.asyncio
async def test_lane_consumer_serves_normal_before_low_when_both_starve():
    fake = _FakeLaneConsumer(_all_lanes())
    for index in range(6):
        fake.produce(HIGH, 0, f"high-{index}")
    fake.produce(NORMAL, 0, "normal-0")
    fake.produce(LOW, 0, "low-0")
    client, processed = _lane_consumer(fake, limit=2)

    await client.consume()

    assert processed == [
        "high-0",
        "high-1",
        "normal-0",
        "low-0",
        "high-2",
        "high-3",
        "high-4",
        "high-5",
    ]


@pytest.mark.asyncio
async def test_lane_consumer_regroups_partitions_after_a_rebalance():
    # No normal partition is assigned to this worker at all.
    fake = _FakeLaneConsumer([TopicPartition(HIGH, 0), TopicPartition(LOW, 0)])
    fake.produce(HIGH, 0, "high-p0-a")
    fake.produce(HIGH, 0, "high-p0-b")
    fake.produce(HIGH, 1, "high-p1")
    fake.produce(LOW, 0, "low-p0")

    async def rebalance(name):
        if name == "high-p0-a":
            fake.assigned = {TopicPartition(HIGH, 1), TopicPartition(LOW, 0)}

    client, processed = _lane_consumer(fake, handler=rebalance)

    await client.consume()

    # high-p0-b moved to another worker with its partition.
    assert processed == ["high-p0-a", "high-p1", "low-p0"]
    assert TopicPartition(HIGH, 0) not in client._taken_to
    # A lane without assigned partitions is skipped: getmany() without
    # partitions would read every lane.
    assert all(partitions for partitions, timeout in fake.calls if timeout == 0)


@pytest.mark.asyncio
async def test_idle_wait_puts_back_a_lower_record_fetched_with_a_higher_one():
    fake = _FakeLaneConsumer(_all_lanes())
    fake.idle_order = [TopicPartition(LOW, 0), TopicPartition(HIGH, 0)]
    fake.arrivals = [[(LOW, 0, "low-0"), (HIGH, 0, "high-0")]]
    client, processed = _lane_consumer(fake)

    await client.consume()

    assert processed == ["high-0", "low-0"]
    assert fake.seeks == [(TopicPartition(LOW, 0), 0)]
    # The put-back record was committed once, after it was handled.
    assert fake.commits == [
        {TopicPartition(HIGH, 0): 1},
        {TopicPartition(LOW, 0): 1},
    ]


@pytest.mark.asyncio
async def test_idle_wait_record_without_a_higher_one_is_handled_directly():
    fake = _FakeLaneConsumer(_all_lanes())
    fake.arrivals = [[(NORMAL, 0, "normal-0")]]
    client, processed = _lane_consumer(fake)

    await client.consume()

    assert processed == ["normal-0"]
    assert fake.seeks == []


class _LazyFetchConsumer:
    """aiokafka's batching: a used-up batch is noticed, and fetched again,
    only on the next read of its partition; the fetch completes while a task
    runs or while the consumer waits for that partition (``fetch``). A batch
    holds at most ``batch_limit`` records (max_partition_fetch_bytes)."""

    def __init__(self, partitions, batch_limit=100):
        self.assigned = set(partitions)
        self.batch_limit = batch_limit
        self.broker = {tp: [] for tp in partitions}
        self.batch = {tp: [] for tp in partitions}
        self.used_up = {tp: False for tp in partitions}
        self.refetch = set()
        self.consumed = {tp: 0 for tp in partitions}
        self.fetched_to = {tp: 0 for tp in partitions}
        self.log_end = {tp: 0 for tp in partitions}
        self.waits = []
        self.commits = []

    def produce(self, topic, partition, name):
        tp = TopicPartition(topic, partition)
        self.broker[tp].append(
            SimpleNamespace(
                topic=topic,
                partition=partition,
                offset=len(self.broker[tp]),
                key=name,
                value={"content_id": name},
                headers=[],
            )
        )

    def fetch(self):
        """The background fetch: refetch partitions whose batch was used up."""
        for tp in list(self.refetch):
            start = self.fetched_to[tp]
            new = self.broker[tp][start : start + self.batch_limit]
            # The highwater is the log end when the batch was fetched.
            self.log_end[tp] = len(self.broker[tp])
            if new:
                self.batch[tp] = list(new)
                self.fetched_to[tp] = start + len(new)
                self.refetch.discard(tp)

    def assignment(self):
        return set(self.assigned)

    def highwater(self, tp):
        return self.log_end[tp]

    def _read(self, partitions):
        for tp in partitions:
            if self.batch[tp]:
                record = self.batch[tp].pop(0)
                self.consumed[tp] = record.offset + 1
                self.used_up[tp] = not self.batch[tp]
                return {tp: [record]}
            if self.used_up[tp]:
                # Noticed only now: fetch this partition again.
                self.used_up[tp] = False
                self.refetch.add(tp)
        return {}

    async def getmany(self, *partitions, timeout_ms=0, max_records=None):
        records = self._read(partitions or sorted(self.assigned))
        if records or not timeout_ms:
            return records
        if not partitions:
            raise ConsumerStoppedError()  # an idle wait ends consume()
        # Waiting for these partitions: their fetch completes meanwhile.
        self.waits.append((tuple(partitions), timeout_ms))
        self.fetch()
        return self._read(partitions)

    async def commit(self, offsets):
        self.commits.append(offsets)

    def seek(self, tp, offset):
        raise AssertionError("no put-back expected")


@pytest.mark.asyncio
async def test_a_used_up_partition_is_fetched_again_while_the_task_runs():
    high, low = TopicPartition(HIGH, 0), TopicPartition(LOW, 0)
    fake = _LazyFetchConsumer([high, low])
    fake.produce(HIGH, 0, "high-1")
    fake.produce(LOW, 0, "low-1")
    for tp in (high, low):
        fake.refetch.add(tp)
    fake.fetch()

    async def task_runs(name):
        if name == "high-1":
            # Another high task arrives while the first one is processed.
            fake.produce(HIGH, 0, "high-2")
        fake.fetch()

    client, processed = _lane_consumer(fake, handler=task_runs)

    await client.consume()

    # Without fetching high-1's partition again right after taking it, its
    # lane looked empty when the next task was chosen, and low-1 went first.
    assert processed == ["high-1", "high-2", "low-1"]


@pytest.mark.asyncio
async def test_a_fast_task_waits_for_its_lane_being_fetched_again():
    # aiokafka fetches a partition again only after its fetched records ran
    # out, and that fetch can wait behind one in flight (fetch_max_wait_ms).
    # A task shorter than that must not hand the next turn to a lower lane.
    fake = _FakeLaneConsumer(_all_lanes())
    fake.produce(HIGH, 0, "high-0")
    fake.produce(LOW, 0, "low-0")
    fake.during_wait = [[(HIGH, 0, "high-1")]]
    client, processed = _lane_consumer(fake)

    await client.consume()

    assert processed == ["high-0", "high-1", "low-0"]
    # Bounded waits, on the high lane only (nothing is lower than low).
    assert fake.waits
    for partitions, timeout_ms in fake.waits:
        assert {tp.topic for tp in partitions} == {HIGH}
        assert 0 < timeout_ms <= client.refetch_wait_ms


@pytest.mark.asyncio
async def test_a_refetch_that_brings_nothing_lets_the_lower_lane_go():
    fake = _FakeLaneConsumer(_all_lanes())
    fake.produce(HIGH, 0, "high-0")
    fake.produce(NORMAL, 0, "normal-0")
    client, processed = _lane_consumer(fake)

    await client.consume()

    assert processed == ["high-0", "normal-0"]
    # The high lane was waited for once, then counted as caught up.
    assert [
        {tp.topic for tp in partitions} for partitions, _timeout in fake.waits
    ] == [{HIGH}, {NORMAL}]


@pytest.mark.asyncio
async def test_a_cut_off_batch_is_fetched_again_before_a_lower_lane_runs():
    # A fetch returns at most max_partition_fetch_bytes per partition. Records
    # past the batch exist (the highwater says so) even though the batch ran
    # out; the lane waits for them instead of handing its turn down.
    high, low = TopicPartition(HIGH, 0), TopicPartition(LOW, 0)
    fake = _LazyFetchConsumer([high, low], batch_limit=2)
    for index in range(3):
        fake.produce(HIGH, 0, f"high-{index}")
    fake.produce(LOW, 0, "low-0")
    fake.refetch.update({high, low})
    fake.fetch()

    async def task_runs(_name):
        fake.fetch()

    client, processed = _lane_consumer(fake, handler=task_runs)

    await client.consume()

    assert processed == ["high-0", "high-1", "high-2", "low-0"]
    assert [partitions for partitions, _timeout in fake.waits][0] == (high,)


@pytest.mark.asyncio
async def test_a_commit_lost_to_a_rebalance_does_not_stop_the_worker():
    fake = _FakeLaneConsumer(_all_lanes())
    fake.produce(HIGH, 0, "high-0")
    fake.produce(LOW, 0, "low-0")
    fake.lost_commits = {"high-0"}
    client, processed = _lane_consumer(fake)

    await client.consume()

    # The partition's new owner reads high-0 again from the committed offset.
    assert processed == ["high-0", "low-0"]
    assert fake.commits == [{TopicPartition(LOW, 0): 1}]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [
        CommitFailedError("the group rebalanced"),
        IllegalStateError("No current assignment for partition"),
    ],
)
async def test_any_consumer_skips_a_commit_for_a_partition_it_lost(error, caplog):
    class Consumer:
        async def commit(self, offsets):
            raise error

    client = KafkaConsumerClient(_kafka_config(), group_id="content-processor")
    client.consumer = Consumer()
    record = SimpleNamespace(topic=HIGH, partition=3, offset=9)

    with caplog.at_level("WARNING", logger=kafka_client.logger.name):
        await client._commit_message(record)

    [warning] = [
        r for r in caplog.records if r.msg == "kafka_commit_skipped_after_rebalance"
    ]
    assert warning.offset == 9


def test_put_back_ignores_a_revoked_partition():
    fake = _FakeLaneConsumer([TopicPartition(HIGH, 0)])
    client, _processed = _lane_consumer(fake)
    record = SimpleNamespace(topic=LOW, partition=0, offset=4)

    client._put_back(fake, record)

    assert fake.seeks == []
    assert TopicPartition(LOW, 0) not in client._taken_to


@pytest.mark.asyncio
async def test_lane_consumer_dead_letters_and_moves_on(monkeypatch):
    fake = _FakeLaneConsumer(_all_lanes())
    fake.produce(HIGH, 0, "poison")
    fake.produce(LOW, 0, "fine")

    async def fail_poison(name):
        if name == "poison":
            raise NonRetryableProcessingError("cannot decode")

    client, processed = _lane_consumer(fake, handler=fail_poison, dead_letter=True)
    sent = []

    class _DeadLetterProducer:
        async def send_and_wait(self, **kwargs):
            sent.append(kwargs)

    client.dlq_producer = _DeadLetterProducer()

    await client.consume()

    assert processed == ["poison", "fine"]
    assert [item["value"]["source_topic"] for item in sent] == [HIGH]
    assert fake.commits == [
        {TopicPartition(HIGH, 0): 1},
        {TopicPartition(LOW, 0): 1},
    ]


def test_lane_consumer_rejects_duplicate_or_missing_lanes():
    with pytest.raises(ValueError):
        PriorityLaneConsumer(_kafka_config(), [HIGH, HIGH])
    with pytest.raises(ValueError):
        PriorityLaneConsumer(_kafka_config(), [])


@pytest.mark.asyncio
async def test_lane_consumer_subscribes_by_pattern_and_reports_missing_lanes(
    monkeypatch, caplog
):
    # Subscribing by name makes aiokafka's start() wait for every topic and
    # then fail when one is missing; a pattern matches the lanes that exist.
    captured = {}

    class FakeConsumer:
        def __init__(self, *topics, **kwargs):
            captured["topics"] = topics
            captured["options"] = kwargs

        def subscribe(self, topics=(), pattern=None, listener=None):
            captured["subscribed"] = (tuple(topics), pattern)

        async def start(self):
            return None

        async def topics(self):
            return {HIGH, NORMAL, "video-processing-tasks.dlq"}

    monkeypatch.setattr(kafka_client, "AIOKafkaConsumer", FakeConsumer)
    client = PriorityLaneConsumer(
        _kafka_config(dead_letter_enable=False), LANES, group_id="content-processor"
    )

    with caplog.at_level("ERROR", logger=kafka_client.logger.name):
        await client.start(list(LANES))

    assert captured["topics"] == ()
    topics, pattern = captured["subscribed"]
    assert topics == ()
    candidates = LANES + [
        "video-processing-tasks.dlq",
        "video-processing-tasks-high-retry",
        "xvideo-processing-tasks",
        "video-processing-tasksXhigh",
    ]
    assert [name for name in candidates if re.match(pattern, name)] == LANES
    # Refetch waits assume this fetch wait; a lane created later is found on
    # the next metadata refresh.
    assert captured["options"]["fetch_max_wait_ms"] == (
        kafka_client.PRIORITY_LANE_FETCH_MAX_WAIT_MS
    )
    assert captured["options"]["metadata_max_age_ms"] == client.metadata_max_age_ms
    assert captured["options"]["group_id"] == "content-processor"
    [error] = [r for r in caplog.records if r.msg == "priority_lane_topics_missing"]
    assert error.missing_topics == [LOW]


@pytest.mark.asyncio
async def test_lane_consumer_only_starts_on_its_own_lanes():
    client = PriorityLaneConsumer(_kafka_config(), LANES)

    with pytest.raises(ValueError):
        await client.start([NORMAL])


# --- Content worker -------------------------------------------------------------


def test_content_worker_uses_one_topic_until_lanes_are_enabled():
    consumer = video_processor.create_content_task_consumer(_kafka_config())

    assert type(consumer) is KafkaConsumerClient
    assert consumer.group_id == "video-commerce-group-video-processor"


def test_content_worker_consumes_lanes_in_the_same_group():
    config = _kafka_config(
        video_priority_lanes_consumer_enabled=True, priority_starvation_limit=5
    )

    consumer = video_processor.create_content_task_consumer(config)

    assert isinstance(consumer, PriorityLaneConsumer)
    assert consumer.lane_topics == tuple(LANES)
    assert consumer.starvation_limit == 5
    assert consumer.group_id == "video-commerce-group-video-processor"


# --- Queue metrics ----------------------------------------------------------------


def test_queue_metrics_are_exposed_per_priority():
    manager = ObservabilityManager()

    manager.update_content_oldest_queued({"high": 12.5, "low": -3.0})
    manager.record_content_queue_wait("high", 42.0)
    manager.record_content_queue_wait("bogus", 7.0)

    payload = manager.prometheus_payload().decode("utf-8")
    assert (
        'video_commerce_content_oldest_queued_seconds{priority="high"} 12.5' in payload
    )
    assert (
        'video_commerce_content_oldest_queued_seconds{priority="normal"} 0.0'
        in payload
    )
    assert 'video_commerce_content_oldest_queued_seconds{priority="low"} 0.0' in payload
    assert (
        'video_commerce_content_queue_wait_seconds_count{priority="high"} 1.0'
        in payload
    )
    assert (
        'video_commerce_content_queue_wait_seconds_count{priority="normal"} 1.0'
        in payload
    )


@pytest.mark.asyncio
async def test_publisher_reports_the_oldest_queued_job_per_priority():
    reported = []

    class Store:
        async def get_content_oldest_queued_seconds(self):
            return {"high": 400.0, "normal": 5.0, "low": 0.0}

    class Observability:
        def update_content_oldest_queued(self, ages):
            reported.append(ages)

    publisher = ContentTaskPublisher(
        system_store=Store(),
        kafka_manager=None,
        config=SimpleNamespace(content_processing_reaper_interval_seconds=15),
        worker_id="publisher-1",
        observability=Observability(),
    )

    stages = {
        stage: (interval, action)
        for stage, interval, action in publisher.maintenance_stages()
    }
    interval, action = stages["queue_stats"]
    await action()

    assert interval == 15.0
    assert reported == [{"high": 400.0, "normal": 5.0, "low": 0.0}]


# --- Re-runs ------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_temporal_backfill_enqueues_at_low_priority(monkeypatch):
    from scripts import backfill_temporal_multimodal as backfill

    sent = []
    selections = []

    class Store:
        def __init__(self, _config):
            pass

        async def initialize(self):
            return None

        async def close(self):
            return None

        async def list_content_jobs_missing_feature_artifact(self, **kwargs):
            selections.append(kwargs)
            return [
                {
                    "content_id": "content-1",
                    "storage_path": "s3://bucket/raw/content-1.mp4",
                    "filename": "clip.mp4",
                    "user_id": "user-1",
                    "priority": "high",
                }
            ]

    class Kafka:
        def __init__(self, _config):
            pass

        async def start(self):
            return None

        async def stop(self):
            return None

        async def send_video_processing_task(self, **kwargs):
            sent.append(kwargs)
            return True

    monkeypatch.setattr(backfill, "SystemStore", Store)
    monkeypatch.setattr(backfill, "KafkaManager", Kafka)

    assert await backfill.run(limit=10, enqueue=True) == 0
    assert [item["priority"] for item in sent] == ["low"]
    # Videos already at v3 have the temporal fields and are not re-run.
    [selection] = selections
    assert set(selection["current_schema_versions"]) == {
        "temporal_multimodal_v2",
        "temporal_multimodal_v3",
    }
