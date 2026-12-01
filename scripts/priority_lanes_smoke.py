"""Exercise content priority lanes against a real Kafka broker.

Creates three throwaway lane topics and its own consumer groups, so it never
touches the configured lanes or a running content worker, then checks:

1. A missing lane does not stop a worker: it starts while the low lane does
   not exist, processes the other lanes, and consumes the low lane once it is
   created.
2. Routing: a task's priority picks its lane topic.
3. No waiting behind a backlog: while the worker processes the first of
   several low tasks, a high task arrives and is the next one processed.
4. Starvation guard: with high tasks waiting, a low task still runs after at
   most ``KAFKA_PRIORITY_STARVATION_LIMIT`` (here 3) consecutive high ones.

The topics and consumer groups are deleted afterwards. Needs only Kafka
(KAFKA_BOOTSTRAP_SERVERS).
"""

from __future__ import annotations

import asyncio
import json
import logging
import sys
import time
import uuid

from aiokafka import AIOKafkaConsumer
from aiokafka.admin import AIOKafkaAdminClient, NewTopic
from aiokafka.protocol.admin import DeleteGroupsRequest_v0

from video_commerce.common.config import KafkaConfig
from video_commerce.data_plane import kafka_client
from video_commerce.data_plane.kafka_client import KafkaManager, PriorityLaneConsumer
from video_commerce.data_plane.system_store import prepare_content_task

STARVATION_LIMIT = 3
TIMEOUT_SECONDS = 60.0
# Long enough for the fetcher to buffer records produced meanwhile.
FETCH_SETTLE_SECONDS = 2.0
# Each task takes a moment, as real ones do (seconds to minutes).
TASK_SECONDS = 1.0
# How soon the worker notices a lane created after it started.
METADATA_MAX_AGE_MS = 2000
# Kafka error codes a group deletion can end with when nothing is left.
GROUP_DELETED = (0, 69)  # none, GROUP_ID_NOT_FOUND
NON_EMPTY_GROUP = 68


def _task(run: str, name: str, priority: str) -> dict:
    content_id = f"smoke-lanes-{run}-{name}"
    return prepare_content_task(
        content_id=content_id,
        pipeline_version="smoke-lanes",
        storage_path=f"/nonexistent/{content_id}.mp4",
        filename=f"{content_id}.mp4",
        user_id="smoke-user",
        priority=priority,
        request_id=f"request-{content_id}",
        timestamp=time.time(),
    ).payload


async def _wait_for(predicate, what: str) -> None:
    deadline = time.monotonic() + TIMEOUT_SECONDS
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError(f"timed out waiting for {what}")
        await asyncio.sleep(0.1)


async def _create_topics(admin: AIOKafkaAdminClient, topics: list) -> None:
    created = await admin.create_topics(
        [NewTopic(name=topic, num_partitions=3, replication_factor=1) for topic in topics]
    )
    errors = [error for error in created.topic_errors if error[1] != 0]
    assert not errors, errors


async def _delete_groups(admin: AIOKafkaAdminClient, groups: list) -> list:
    """Delete consumer groups; returns the ones that could not be deleted.

    aiokafka's admin client has no call for this, so the request goes to each
    group's coordinator directly. A group can still have its member for a
    moment after the consumer stopped, so a non-empty group is retried.
    """
    left = []
    for group in groups:
        deadline = time.monotonic() + 10.0
        while True:
            try:
                coordinator = await admin.find_coordinator(group)
                response = await admin._send_request(
                    DeleteGroupsRequest_v0(groups_names=[group]), coordinator
                )
                [(_name, error_code)] = response.results
            except Exception as exc:  # report, keep cleaning up
                left.append(f"{group}: {exc}")
                break
            if error_code in GROUP_DELETED:
                break
            if error_code != NON_EMPTY_GROUP or time.monotonic() > deadline:
                left.append(f"{group}: Kafka error {error_code}")
                break
            await asyncio.sleep(0.5)
    return left


async def _lane_of_each_task(config: KafkaConfig, group: str, wanted: set) -> dict:
    consumer = AIOKafkaConsumer(
        *config.video_processing_lane_topics(),
        bootstrap_servers=config.bootstrap_servers,
        group_id=group,
        auto_offset_reset="earliest",
        enable_auto_commit=False,
        value_deserializer=lambda value: json.loads(value.decode("utf-8")),
    )
    lanes: dict = {}
    await consumer.start()
    try:
        deadline = time.monotonic() + TIMEOUT_SECONDS
        while not wanted <= set(lanes) and time.monotonic() < deadline:
            batches = await consumer.getmany(timeout_ms=1000)
            for records in batches.values():
                for record in records:
                    lanes[record.value["content_id"]] = record.topic
    finally:
        await consumer.stop()
    return lanes


def _longest_high_run(order: list, priorities: dict) -> int:
    longest = current = 0
    for content_id in order:
        current = current + 1 if priorities[content_id] == "high" else 0
        longest = max(longest, current)
    return longest


class _MissingLaneLog(logging.Handler):
    def __init__(self):
        super().__init__(level=logging.ERROR)
        self.missing: list = []

    def emit(self, record: logging.LogRecord) -> None:
        if record.msg == "priority_lane_topics_missing":
            self.missing.append(record.missing_topics)


async def main() -> int:
    run = uuid.uuid4().hex[:8]
    base = KafkaConfig()
    config = base.copy(
        update={
            "video_processing_high_topic": f"smoke-lanes-{run}-high",
            "video_processing_topic": f"smoke-lanes-{run}-normal",
            "video_processing_low_topic": f"smoke-lanes-{run}-low",
            "video_priority_lanes_enabled": True,
            "priority_starvation_limit": STARVATION_LIMIT,
            "consumer_group_id": f"smoke-lanes-{run}",
            "consumer_auto_offset_reset": "earliest",
            "consumer_enable_auto_commit": False,
            "dead_letter_enable": False,
        }
    )
    topics = config.video_processing_lane_topics()
    high_topic, normal_topic, low_topic = topics
    routing_group = f"{config.consumer_group_id}-routing"
    worker_group = f"{config.consumer_group_id}-worker"
    admin = AIOKafkaAdminClient(bootstrap_servers=config.bootstrap_servers)
    await admin.start()
    kafka = KafkaManager(config)
    worker = PriorityLaneConsumer(
        config,
        topics,
        group_id=worker_group,
        starvation_limit=STARVATION_LIMIT,
        metadata_max_age_ms=METADATA_MAX_AGE_MS,
    )
    missing_log = _MissingLaneLog()
    kafka_client.logger.addHandler(missing_log)
    processed: list = []
    gate_open = asyncio.Event()
    consume_task = None
    try:
        await kafka.start()

        # The worker blocks on the first task of a phase until the gate opens,
        # like a worker busy with a long video.
        async def handle(_topic, _key, value, _headers):
            processed.append(value["content_id"])
            if value["content_id"].endswith("-gate"):
                await gate_open.wait()
            else:
                await asyncio.sleep(TASK_SECONDS)

        for topic in topics:
            worker.register_handler(topic, handle)

        # 1. The low lane is missing when the worker starts.
        await _create_topics(admin, [high_topic, normal_topic])
        await worker.start()
        assert missing_log.missing == [[low_topic]], missing_log.missing
        consume_task = asyncio.create_task(worker.consume())
        early = [_task(run, f"early-{priority}", priority) for priority in ("high", "normal")]
        for task in early:
            assert await kafka.publish_video_processing_task_payload(task)
        await _wait_for(
            lambda: {task["content_id"] for task in early} <= set(processed),
            "the lanes that exist",
        )
        await _create_topics(admin, [low_topic])
        await _wait_for(
            lambda: any(tp.topic == low_topic for tp in worker.consumer.assignment()),
            "the worker to consume the new lane",
        )

        # 2. Routing, now with every lane.
        routed = {
            priority: _task(run, f"route-{priority}", priority)
            for priority in ("high", "normal", "low")
        }
        for task in routed.values():
            assert await kafka.publish_video_processing_task_payload(task)
        await _wait_for(
            lambda: {task["content_id"] for task in routed.values()} <= set(processed),
            "the routed tasks",
        )
        lanes = await _lane_of_each_task(
            config, routing_group, {task["content_id"] for task in routed.values()}
        )
        for priority, task in routed.items():
            expected_topic = config.video_processing_topic_for(priority)
            actual = lanes.get(task["content_id"])
            assert actual == expected_topic, (priority, actual, expected_topic)
        processed.clear()

        # 3. A high task arriving behind a low backlog goes next.
        gate = _task(run, "backlog-gate", "low")
        assert await kafka.publish_video_processing_task_payload(gate)
        await _wait_for(lambda: len(processed) >= 1, "the backlog gate")
        backlog = [_task(run, f"backlog-{index}", "low") for index in range(4)]
        urgent = _task(run, "urgent", "high")
        for task in [*backlog, urgent]:
            assert await kafka.publish_video_processing_task_payload(task)
        await asyncio.sleep(FETCH_SETTLE_SECONDS)
        gate_open.set()
        await _wait_for(lambda: len(processed) >= len(backlog) + 2, "the backlog")
        backlog_order = list(processed)
        assert backlog_order[0] == gate["content_id"], backlog_order
        assert backlog_order[1] == urgent["content_id"], backlog_order

        # 4. Low tasks are not starved by a stream of high ones.
        processed.clear()
        gate_open.clear()
        gate = _task(run, "starve-gate", "high")
        assert await kafka.publish_video_processing_task_payload(gate)
        await _wait_for(lambda: len(processed) >= 1, "the starvation gate")
        highs = [_task(run, f"starve-high-{index}", "high") for index in range(8)]
        lows = [_task(run, f"starve-low-{index}", "low") for index in range(2)]
        for task in highs + lows:
            assert await kafka.publish_video_processing_task_payload(task)
        await asyncio.sleep(FETCH_SETTLE_SECONDS)
        gate_open.set()
        expected = 1 + len(highs) + len(lows)
        await _wait_for(lambda: len(processed) >= expected, "the starvation tasks")
        starvation_order = list(processed)
        priorities = {
            task["content_id"]: task["priority"] for task in [gate, *highs, *lows]
        }
        low_positions = [
            index
            for index, content_id in enumerate(starvation_order)
            if priorities[content_id] == "low"
        ]
        last_high = max(
            index
            for index, content_id in enumerate(starvation_order)
            if priorities[content_id] == "high"
        )
        assert low_positions[0] < last_high, starvation_order
        # While a low task waits, at most STARVATION_LIMIT high ones run in a row.
        assert (
            _longest_high_run(starvation_order[: low_positions[-1] + 1], priorities)
            <= STARVATION_LIMIT
        ), starvation_order

        prefix = f"smoke-lanes-{run}-"
        result = {
            "status": "passed",
            "missing_lane_at_start": low_topic.removeprefix(prefix),
            "routed_lanes": {
                priority: lanes[task["content_id"]].removeprefix(prefix)
                for priority, task in routed.items()
            },
            "backlog_order": [
                content_id.removeprefix(prefix) for content_id in backlog_order
            ],
            "starvation_order": [
                priorities[content_id] for content_id in starvation_order
            ],
        }
    finally:
        gate_open.set()
        await worker.stop()
        if consume_task is not None:
            await asyncio.gather(consume_task, return_exceptions=True)
        await kafka.stop()
        kafka_client.logger.removeHandler(missing_log)
        try:
            left = await _delete_groups(admin, [worker_group, routing_group])
            await admin.delete_topics(topics)
        finally:
            await admin.close()
    if left:
        print(f"could not delete consumer groups: {left}", file=sys.stderr)
    result["deleted_groups"] = not left
    print(json.dumps(result, sort_keys=True))
    return 0 if not left else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
