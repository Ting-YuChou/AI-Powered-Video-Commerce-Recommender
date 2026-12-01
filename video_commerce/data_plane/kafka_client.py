"""
AI-Powered Video Commerce Recommender - Kafka Client
=====================================================

This module provides async Kafka producer and consumer functionality
for event streaming in the video commerce recommendation system.

Features:
- Async producer for high-throughput message publishing
- Async consumer for processing messages from topics
- Automatic serialization/deserialization of JSON messages
- Connection management and health checks
- Graceful shutdown handling
"""

import json
import asyncio
import logging
import random
import re
from typing import Dict, Any, Optional, Callable, List, Sequence
from datetime import datetime
import time
import uuid

from aiokafka import AIOKafkaProducer, AIOKafkaConsumer
from aiokafka.errors import (
    CommitFailedError,
    ConsumerStoppedError,
    IllegalStateError,
    KafkaConnectionError,
    KafkaError,
    KafkaTimeoutError,
    MessageSizeTooLargeError,
)

try:
    from aiokafka import TopicPartition
except ImportError:
    from kafka.structs import TopicPartition

from video_commerce.common.config import KafkaConfig
from video_commerce.common.feature_history_contracts import (
    FEATURE_HISTORY_PAYLOAD_SCHEMA_VERSION,
    RANKING_LTR_FEATURE_DEFINITION_VERSION,
    payload_sha256,
)
from video_commerce.common.observability import request_id_ctx_var
from video_commerce.common.telemetry import inject_trace_headers, kafka_consumer_span

logger = logging.getLogger(__name__)

EVENT_SCHEMA_VERSION = 1


class KafkaPublishError(RuntimeError):
    """A publish that did not reach the broker, classified for outbox retry."""

    reason = "publish_failed"
    retryable = True

    def __init__(self, message: str, *, transient: bool = False) -> None:
        super().__init__(message)
        # Broker unreachable / timed out: an outage, not a property of the
        # record, so it must not use up the outbox attempt cap.
        self.transient = transient


class KafkaMessageTooLargeError(KafkaPublishError):
    """The serialized record exceeds max_request_size or the broker limit.

    Retrying the same payload can never succeed, so outbox dispatchers mark the
    row terminal instead of backing off forever.
    """

    reason = "message_too_large"
    retryable = False


def _build_event_payload(
    event_type: str,
    *,
    event_id: Optional[str] = None,
    request_id: Optional[str] = None,
    occurred_at: Optional[float] = None,
    **payload: Any,
) -> Dict[str, Any]:
    event_time = time.time() if occurred_at is None else float(occurred_at)
    return {
        "schema_version": EVENT_SCHEMA_VERSION,
        "event_id": str(event_id or uuid.uuid4()),
        "event_type": event_type,
        "request_id": request_id,
        "occurred_at": event_time,
        **payload,
    }


def _build_headers(request_id: Optional[str], event_id: str) -> List[tuple]:
    headers = [
        ("x-event-id", event_id.encode("utf-8")),
        ("x-schema-version", str(EVENT_SCHEMA_VERSION).encode("utf-8")),
    ]
    if request_id:
        headers.append(("x-request-id", request_id.encode("utf-8")))
    return inject_trace_headers(headers)


def _add_interaction_history_lineage(
    event: Dict[str, Any],
    *,
    user_id: str,
    product_id: str,
    action: str,
    context: Dict[str, Any],
    event_time: float,
    available_at: float,
) -> None:
    event.update(
        {
            "payload_schema_version": FEATURE_HISTORY_PAYLOAD_SCHEMA_VERSION,
            "feature_definition_version": RANKING_LTR_FEATURE_DEFINITION_VERSION,
            "event_time": event_time,
            "available_at": available_at,
            "source_event_id": event["event_id"],
            "source_version": "interaction-v1",
            "payload_hash": payload_sha256(
                {
                    "user_id": user_id,
                    "product_id": product_id,
                    "action": action,
                    "context": context,
                }
            ),
        }
    )


def _extract_header(headers: Optional[List[tuple]], name: str) -> Optional[str]:
    if not headers:
        return None
    for key, value in headers:
        if key == name and value is not None:
            return value.decode("utf-8")
    return None


def _serialize_headers(headers: Optional[List[tuple]]) -> Dict[str, str]:
    if not headers:
        return {}
    serialized = {}
    for key, value in headers:
        if value is None:
            serialized[key] = ""
        elif isinstance(value, bytes):
            serialized[key] = value.decode("utf-8", errors="replace")
        else:
            serialized[key] = str(value)
    return serialized


class KafkaProducerClient:
    """
    Async Kafka producer for publishing messages to topics.

    Provides high-throughput, async message publishing with automatic
    JSON serialization and delivery confirmation.
    """

    def __init__(self, config: KafkaConfig, observability=None):
        """Initialize the Kafka producer with configuration."""
        self.config = config
        self.observability = observability
        self.producer: Optional[AIOKafkaProducer] = None
        self.is_connected = False
        self._lock = asyncio.Lock()
        # Set by an owner that reconnects in the background (the supervisor).
        # Without it an unreachable broker never marks the producer down.
        self.on_unreachable: Optional[Callable[[], None]] = None
        self._retiring: set = set()

        logger.info(
            f"KafkaProducerClient initialized with servers: {config.bootstrap_servers}"
        )

    async def start(self):
        """Start the Kafka producer connection."""
        if not self.config.enable:
            logger.info("Kafka is disabled, skipping producer initialization")
            return

        async with self._lock:
            if self.is_connected:
                return

            try:
                self.producer = AIOKafkaProducer(
                    bootstrap_servers=self.config.bootstrap_servers,
                    acks=self.config.producer_acks,
                    max_batch_size=self.config.producer_batch_size,
                    linger_ms=self.config.producer_linger_ms,
                    compression_type=self.config.producer_compression_type,
                    request_timeout_ms=self.config.request_timeout_ms,
                    retry_backoff_ms=self.config.retry_backoff_ms,
                    max_request_size=self.config.producer_max_request_size,
                    key_serializer=lambda k: k.encode("utf-8") if k else None,
                    value_serializer=lambda v: json.dumps(v).encode("utf-8"),
                )

                await self.producer.start()
                self.is_connected = True
                logger.info("Kafka producer connected successfully")

            except KafkaConnectionError as e:
                logger.error(f"Failed to connect Kafka producer: {e}")
                await self._discard_unstarted_producer()
                raise
            except Exception as e:
                logger.error(f"Unexpected error starting Kafka producer: {e}")
                await self._discard_unstarted_producer()
                raise

    async def _discard_unstarted_producer(self) -> None:
        """Close a producer whose start() failed so retries do not leak it."""
        producer, self.producer = self.producer, None
        self.is_connected = False
        if producer is None:
            return
        try:
            await producer.stop()
        except Exception as exc:
            logger.debug("kafka_producer_discard_failed: %s", exc)

    def _note_send_failure(self, producer, exc: BaseException) -> None:
        """Mark the producer down once aiokafka gave up reaching the broker.

        aiokafka keeps a started producer through a broker outage and fails
        each buffered send only after its batch expires, so ``is_connected``
        would otherwise stay True for the whole outage. With a reconnecting
        owner, drop the producer (stopping it flushes or fails its other
        buffered sends) and let the owner start a fresh one.
        """
        if self.on_unreachable is None or producer is None:
            return
        if self.producer is not producer:
            return
        if not (
            isinstance(exc, (KafkaConnectionError, KafkaTimeoutError))
            or getattr(exc, "retriable", False)
        ):
            return
        logger.warning("Kafka broker unreachable, dropping producer: %r", exc)
        self.producer = None
        self.is_connected = False
        task = asyncio.create_task(self._stop_retired(producer))
        self._retiring.add(task)
        task.add_done_callback(self._retiring.discard)
        self.on_unreachable()

    async def _stop_retired(self, producer) -> None:
        try:
            await producer.stop()
        except Exception as exc:
            logger.debug("kafka_retired_producer_stop_failed: %s", exc)

    async def stop(self):
        """Stop the Kafka producer connection."""
        async with self._lock:
            if self.producer:
                try:
                    await self.producer.stop()
                    logger.info("Kafka producer stopped")
                except Exception as e:
                    logger.error(f"Error stopping Kafka producer: {e}")
                finally:
                    self.producer = None
                    self.is_connected = False

    async def send(
        self,
        topic: str,
        value: Dict[str, Any],
        key: Optional[str] = None,
        headers: Optional[List[tuple]] = None,
    ) -> bool:
        """
        Send a message to a Kafka topic.

        Args:
            topic: Target topic name
            value: Message payload (will be JSON serialized)
            key: Optional partition key
            headers: Optional message headers

        Returns:
            True if message was sent successfully, False otherwise
        """
        if not self.config.enable:
            logger.debug(f"Kafka disabled, skipping message to topic: {topic}")
            self._record_produce(topic, "disabled")
            return True

        if not self.is_connected or not self.producer:
            logger.warning("Kafka producer not connected, attempting to reconnect...")
            try:
                await self.start()
            except Exception as e:
                logger.error(f"Failed to reconnect Kafka producer: {e}")
                self._record_produce(topic, "error")
                return False

        producer = self.producer
        try:
            # Add timestamp to message
            value["_kafka_timestamp"] = datetime.utcnow().isoformat()
            value["_kafka_topic"] = topic

            # Send message
            await producer.send_and_wait(
                topic=topic, value=value, key=key, headers=headers
            )

            logger.debug(f"Message sent to topic '{topic}' with key '{key}'")
            self._record_produce(topic, "success")
            return True

        except KafkaError as e:
            logger.error(f"Failed to send message to topic '{topic}': {e}")
            self._record_produce(topic, "error")
            self._note_send_failure(producer, e)
            return False
        except Exception as e:
            logger.error(f"Unexpected error sending message: {e}")
            self._record_produce(topic, "error")
            return False

    async def send_or_raise(
        self,
        topic: str,
        value: Dict[str, Any],
        key: Optional[str] = None,
        headers: Optional[List[tuple]] = None,
    ) -> None:
        """Send and wait for the broker ack, raising a classified error.

        Unlike ``send`` this never returns False: callers that own a durable
        outbox need to tell an oversized record (never retryable) apart from a
        transient broker failure. It never (re)starts the producer inline: a
        disconnected producer fails fast as transient, so an outage costs one
        cheap error per row instead of a reconnect per row; reconnecting is the
        owner's (supervisor's) job.
        """
        if not self.config.enable:
            self._record_produce(topic, "disabled")
            return

        if not self.is_connected or not self.producer:
            self._record_produce(topic, "error")
            raise KafkaPublishError("Kafka producer not connected", transient=True)

        value["_kafka_timestamp"] = datetime.utcnow().isoformat()
        value["_kafka_topic"] = topic
        producer = self.producer
        try:
            await producer.send_and_wait(
                topic=topic, value=value, key=key, headers=headers
            )
        except MessageSizeTooLargeError as exc:
            self._record_produce(topic, "message_too_large")
            raise KafkaMessageTooLargeError(
                f"record for topic '{topic}' exceeds the producer or broker "
                f"size limit: {exc}"
            ) from exc
        except Exception as exc:
            self._record_produce(topic, "error")
            transient = isinstance(
                exc, (KafkaConnectionError, KafkaTimeoutError, asyncio.TimeoutError)
            ) or bool(getattr(exc, "retriable", False))
            self._note_send_failure(producer, exc)
            raise KafkaPublishError(
                f"Failed to send message to topic '{topic}': {exc}",
                transient=transient,
            ) from exc
        self._record_produce(topic, "success")

    async def send_nowait(
        self,
        topic: str,
        value: Dict[str, Any],
        key: Optional[str] = None,
        headers: Optional[List[tuple]] = None,
    ) -> bool:
        """Enqueue a message to Kafka without waiting for broker acknowledgment."""
        if not self.config.enable:
            logger.debug(f"Kafka disabled, skipping async enqueue to topic: {topic}")
            self._record_produce(topic, "disabled")
            return True

        if not self.is_connected or not self.producer:
            logger.warning("Kafka producer not connected, attempting to reconnect...")
            try:
                await self.start()
            except Exception as e:
                logger.error(f"Failed to reconnect Kafka producer: {e}")
                self._record_produce(topic, "error")
                return False

        try:
            value["_kafka_timestamp"] = datetime.utcnow().isoformat()
            value["_kafka_topic"] = topic
            await self.producer.send(
                topic=topic,
                value=value,
                key=key,
                headers=headers,
            )
            logger.debug(f"Message enqueued to topic '{topic}' with key '{key}'")
            self._record_produce(topic, "success")
            return True
        except KafkaError as e:
            logger.error(f"Failed to enqueue message to topic '{topic}': {e}")
            self._record_produce(topic, "error")
            return False
        except Exception as e:
            logger.error(f"Unexpected error enqueueing message: {e}")
            self._record_produce(topic, "error")
            return False

    async def send_batch(
        self,
        topic: str,
        messages: List[Dict[str, Any]],
        key_field: Optional[str] = None,
    ) -> int:
        """
        Send multiple messages to a Kafka topic.

        Args:
            topic: Target topic name
            messages: List of message payloads
            key_field: Optional field name to use as partition key

        Returns:
            Number of successfully sent messages
        """
        if not self.config.enable:
            return len(messages)

        success_count = 0
        for msg in messages:
            key = msg.get(key_field) if key_field else None
            if await self.send(topic, msg, key):
                success_count += 1

        return success_count

    async def health_check(self) -> Dict[str, Any]:
        """Check the health of the Kafka producer."""
        return {
            "status": "healthy" if self.is_connected else "unhealthy",
            "connected": self.is_connected,
            "bootstrap_servers": self.config.bootstrap_servers,
            "enabled": self.config.enable,
        }

    def _record_produce(self, topic: str, status: str) -> None:
        if self.observability is not None:
            self.observability.record_kafka_produce(topic, status)


class NonRetryableProcessingError(Exception):
    """A handler failure that retrying cannot fix; the message goes to the DLQ.

    Examples: a task for another pipeline version, a source object that no longer
    exists, or a video that cannot be decoded.
    """


def handler_retry_backoff_seconds(
    attempt: int,
    *,
    base_ms: int,
    max_ms: int,
    jitter: Callable[[], float] = random.random,
) -> float:
    """Exponential backoff with equal jitter: delay/2 + U(0, delay/2)."""
    exponent = min(max(0, int(attempt) - 1), 16)
    delay_ms = min(max(0, int(max_ms)), max(0, int(base_ms)) * (2**exponent))
    half = delay_ms / 2.0
    return (half + half * float(jitter())) / 1000.0


class KafkaConsumerClient:
    """
    Async Kafka consumer for processing messages from topics.

    Provides message consumption with automatic JSON deserialization
    and callback-based message handling.
    """

    def __init__(
        self, config: KafkaConfig, group_id: Optional[str] = None, observability=None
    ):
        """Initialize the Kafka consumer with configuration."""
        self.config = config
        self.group_id = group_id or config.consumer_group_id
        self.observability = observability
        self.consumer: Optional[AIOKafkaConsumer] = None
        self.dlq_producer: Optional[AIOKafkaProducer] = None
        self.is_connected = False
        self.is_running = False
        self._lock = asyncio.Lock()
        self._handlers: Dict[str, Callable] = {}

        logger.info(f"KafkaConsumerClient initialized with group: {self.group_id}")

    def register_handler(self, topic: str, handler: Callable):
        """
        Register a message handler for a topic.

        Args:
            topic: Topic to handle
            handler: Async callback function that receives (topic, key, value, headers)
        """
        self._handlers[topic] = handler
        logger.info(f"Registered handler for topic: {topic}")

    def _consumer_options(self) -> Dict[str, Any]:
        return {
            "bootstrap_servers": self.config.bootstrap_servers,
            "group_id": self.group_id,
            "auto_offset_reset": self.config.consumer_auto_offset_reset,
            "enable_auto_commit": self.config.consumer_enable_auto_commit,
            "auto_commit_interval_ms": self.config.consumer_auto_commit_interval_ms,
            "max_poll_records": self.config.consumer_max_poll_records,
            "max_poll_interval_ms": self.config.consumer_max_poll_interval_ms,
            "session_timeout_ms": self.config.session_timeout_ms,
            "request_timeout_ms": self.config.request_timeout_ms,
            "key_deserializer": lambda k: k.decode("utf-8") if k else None,
            "value_deserializer": lambda v: json.loads(v.decode("utf-8")),
        }

    def _create_consumer(self, topics: List[str]) -> AIOKafkaConsumer:
        return AIOKafkaConsumer(*topics, **self._consumer_options())

    async def start(self, topics: List[str]):
        """Start the Kafka consumer and subscribe to topics."""
        if not self.config.enable:
            logger.info("Kafka is disabled, skipping consumer initialization")
            return

        async with self._lock:
            if self.is_connected:
                return

            try:
                self.consumer = self._create_consumer(topics)

                await self.consumer.start()
                if self.config.dead_letter_enable:
                    self.dlq_producer = AIOKafkaProducer(
                        bootstrap_servers=self.config.bootstrap_servers,
                        acks=self.config.producer_acks,
                        max_batch_size=self.config.producer_batch_size,
                        linger_ms=self.config.producer_linger_ms,
                        compression_type=self.config.producer_compression_type,
                        request_timeout_ms=self.config.request_timeout_ms,
                        retry_backoff_ms=self.config.retry_backoff_ms,
                        key_serializer=lambda k: k.encode("utf-8") if k else None,
                        value_serializer=lambda v: json.dumps(v).encode("utf-8"),
                    )
                    await self.dlq_producer.start()
                self.is_connected = True
                logger.info(f"Kafka consumer connected, subscribed to topics: {topics}")

            except KafkaConnectionError as e:
                logger.error(f"Failed to connect Kafka consumer: {e}")
                self.is_connected = False
                raise
            except Exception as e:
                logger.error(f"Unexpected error starting Kafka consumer: {e}")
                self.is_connected = False
                raise

    async def stop(self):
        """Stop the Kafka consumer."""
        self.is_running = False

        async with self._lock:
            if self.consumer:
                try:
                    await self.consumer.stop()
                    logger.info("Kafka consumer stopped")
                except Exception as e:
                    logger.error(f"Error stopping Kafka consumer: {e}")
                finally:
                    self.consumer = None
            if self.dlq_producer:
                try:
                    await self.dlq_producer.stop()
                    logger.info("Kafka DLQ producer stopped")
                except Exception as e:
                    logger.error(f"Error stopping Kafka DLQ producer: {e}")
                finally:
                    self.dlq_producer = None
            self.is_connected = False

    async def consume(self):
        """
        Start consuming messages from subscribed topics.

        This method runs indefinitely, processing messages as they arrive.
        """
        if not self.config.enable or not self.is_connected:
            logger.warning("Kafka consumer not ready, cannot consume")
            return

        self.is_running = True
        logger.info("Starting message consumption loop")

        try:
            async for message in self.consumer:
                if not self.is_running:
                    break

                await self._handle_and_commit(message)

        except asyncio.CancelledError:
            logger.info("Consumer loop cancelled")
        except Exception as e:
            logger.error(f"Error in consumer loop: {e}")
        finally:
            self.is_running = False

    async def _handle_and_commit(self, message) -> None:
        """Handle one message (retries, then DLQ) and commit its offset."""
        handled = await self._process_message_with_retries(message)
        if not handled:
            raise RuntimeError(
                f"Message processing failed without DLQ commit: "
                f"{message.topic}[{message.partition}]@{message.offset}"
            )
        if not self.config.consumer_enable_auto_commit:
            await self._commit_message(message)

    async def _process_message_with_retries(self, message) -> bool:
        max_attempts = max(1, int(self.config.consumer_handler_retries))
        # All attempts of one message must finish inside max.poll.interval, or
        # the broker rebalances the partition away mid-retry.
        retry_budget_seconds = 0.9 * (
            max(0, int(getattr(self.config, "consumer_max_poll_interval_ms", 0) or 0))
            / 1000.0
        )
        started_at = time.monotonic()
        longest_attempt = 0.0
        last_error: Optional[Exception] = None
        for attempt in range(1, max_attempts + 1):
            attempt_started = time.monotonic()
            try:
                await self._process_message_once(message)
                return True
            except Exception as exc:
                last_error = exc
                longest_attempt = max(
                    longest_attempt, time.monotonic() - attempt_started
                )
                retryable = not isinstance(exc, NonRetryableProcessingError)
                logger.error(
                    "Error processing Kafka message",
                    extra={
                        "topic": message.topic,
                        "partition": message.partition,
                        "offset": message.offset,
                        "attempt": attempt,
                        "max_attempts": max_attempts,
                        "retryable": retryable,
                        "error": str(exc),
                    },
                )
                if not retryable:
                    break
                if attempt < max_attempts:
                    backoff = handler_retry_backoff_seconds(
                        attempt,
                        base_ms=self.config.consumer_handler_retry_backoff_ms,
                        max_ms=getattr(
                            self.config,
                            "consumer_handler_retry_max_backoff_ms",
                            10000,
                        ),
                    )
                    projected = (
                        time.monotonic() - started_at + backoff + longest_attempt
                    )
                    if retry_budget_seconds and projected > retry_budget_seconds:
                        logger.error(
                            "Kafka handler retry budget exhausted",
                            extra={
                                "topic": message.topic,
                                "partition": message.partition,
                                "offset": message.offset,
                                "attempt": attempt,
                                "budget_seconds": retry_budget_seconds,
                            },
                        )
                        break
                    if self.observability is not None:
                        self.observability.record_kafka_retry(
                            message.topic, self.group_id
                        )
                    await asyncio.sleep(backoff)

        if last_error and self.config.dead_letter_enable:
            return await self._publish_dead_letter(message, last_error)
        return False

    async def _process_message_once(self, message) -> None:
        started_at = time.perf_counter()
        topic = message.topic
        key = message.key
        value = message.value
        headers = message.headers
        request_id = _extract_header(headers, "x-request-id")
        if not request_id and isinstance(value, dict):
            request_id = value.get("request_id")
        request_id_token = request_id_ctx_var.set(request_id or "-")
        try:
            with kafka_consumer_span(
                topic=topic, group_id=self.group_id, headers=headers
            ):
                handler = self._handlers.get(topic)
                if not handler:
                    logger.warning(f"No handler registered for topic: {topic}")
                    if self.observability is not None:
                        self.observability.record_kafka_consume(
                            topic,
                            self.group_id,
                            "unhandled",
                            time.perf_counter() - started_at,
                        )
                    return
                await handler(topic, key, value, headers)
            if self.observability is not None:
                self.observability.record_kafka_consume(
                    topic,
                    self.group_id,
                    "success",
                    time.perf_counter() - started_at,
                )
        except Exception:
            if self.observability is not None:
                self.observability.record_kafka_consume(
                    topic,
                    self.group_id,
                    "error",
                    time.perf_counter() - started_at,
                )
            raise
        finally:
            request_id_ctx_var.reset(request_id_token)

    async def _commit_message(self, message) -> None:
        if not self.consumer:
            return
        topic_partition = TopicPartition(message.topic, message.partition)
        try:
            await self.consumer.commit({topic_partition: message.offset + 1})
        except (CommitFailedError, IllegalStateError) as exc:
            # The partition moved to another consumer (a rebalance) while the
            # message was handled. Its new owner reads the message again from
            # the last committed offset, as it would after a restart, so keep
            # consuming instead of ending the loop (and the process).
            logger.warning(
                "kafka_commit_skipped_after_rebalance",
                extra={
                    "topic": message.topic,
                    "partition": message.partition,
                    "offset": message.offset,
                    "group_id": self.group_id,
                    "error": str(exc),
                },
            )

    async def _publish_dead_letter(self, message, exc: Exception) -> bool:
        if not self.dlq_producer:
            return False
        request_id = _extract_header(message.headers, "x-request-id") or (
            message.value.get("request_id") if isinstance(message.value, dict) else None
        )
        payload = {
            "schema_version": EVENT_SCHEMA_VERSION,
            "event_id": str(uuid.uuid4()),
            "event_type": "dead_letter",
            "request_id": request_id,
            "source_topic": message.topic,
            "source_partition": message.partition,
            "source_offset": message.offset,
            "source_key": message.key,
            "source_value": message.value,
            "source_headers": _serialize_headers(message.headers),
            "error_type": type(exc).__name__,
            "error_message": str(exc),
            "occurred_at": time.time(),
        }
        try:
            await self.dlq_producer.send_and_wait(
                topic=self.config.dead_letter_topic,
                value=payload,
                key=f"{message.topic}:{message.partition}:{message.offset}",
                headers=_build_headers(request_id, payload["event_id"]),
            )
            if self.observability is not None:
                self.observability.record_kafka_dead_letter(
                    message.topic,
                    self.config.dead_letter_topic,
                )
            logger.error(
                "Kafka message sent to DLQ",
                extra={
                    "source_topic": message.topic,
                    "source_partition": message.partition,
                    "source_offset": message.offset,
                    "dead_letter_topic": self.config.dead_letter_topic,
                },
            )
            return True
        except Exception as dlq_exc:
            logger.error(f"Failed to publish Kafka message to DLQ: {dlq_exc}")
            return False

    async def consume_batch(self, timeout_ms: int = 1000) -> List[Dict[str, Any]]:
        """
        Consume a batch of messages.

        Args:
            timeout_ms: Timeout for polling in milliseconds

        Returns:
            List of consumed messages
        """
        if not self.config.enable or not self.is_connected:
            return []

        messages = []
        try:
            data = await self.consumer.getmany(timeout_ms=timeout_ms)
            for tp, records in data.items():
                for record in records:
                    messages.append(
                        {
                            "topic": record.topic,
                            "partition": record.partition,
                            "offset": record.offset,
                            "key": record.key,
                            "value": record.value,
                            "timestamp": record.timestamp,
                        }
                    )
        except Exception as e:
            logger.error(f"Error consuming batch: {e}")

        return messages

    async def health_check(self) -> Dict[str, Any]:
        """Check the health of the Kafka consumer."""
        return {
            "status": "healthy" if self.is_connected else "unhealthy",
            "connected": self.is_connected,
            "running": self.is_running,
            "group_id": self.group_id,
            "topics": list(self._handlers.keys()),
            "enabled": self.config.enable,
        }


# How long a lane consumer waits for a record when no lane has one fetched.
PRIORITY_LANE_IDLE_POLL_MS = 1000
# The broker holds a fetch this long when it has nothing new (aiokafka's
# fetch_max_wait_ms). A partition fetched again after its batch ran out may
# have to wait for such a fetch first.
PRIORITY_LANE_FETCH_MAX_WAIT_MS = 500
# So records for it can take this long to arrive (the fetch wait plus a round
# trip); a lower lane waits that long for them.
PRIORITY_LANE_REFETCH_WAIT_MS = PRIORITY_LANE_FETCH_MAX_WAIT_MS + 200
# Lanes are matched against cluster metadata; one created after the worker
# started is picked up on the next metadata refresh.
PRIORITY_LANE_METADATA_MAX_AGE_MS = 60000


def _first_record(records: Dict[Any, List[Any]]):
    for batch in records.values():
        if batch:
            return batch[0]
    return None


class PriorityLaneConsumer(KafkaConsumerClient):
    """Consume several topics as priority lanes, highest lane first.

    One consumer group subscribes to every lane. Each step takes one record
    from the highest lane with a fetched record, so a high-priority task waits
    for the task the worker is already processing (there is no preemption).
    Lower lanes cannot starve: once ``starvation_limit`` records were taken
    from higher lanes, a lane that still has a record ready gets one.
    Handling, retries, the DLQ, and commits are the base client's.

    Fetched records stay in aiokafka's per-partition buffer (at most
    ``max_partition_fetch_bytes`` each) until they are taken. A partition whose
    fetched records ran out is fetched again; until those records can have
    arrived (``refetch_wait_ms``) a lower lane waits for them.
    """

    def __init__(
        self,
        config: KafkaConfig,
        lane_topics: Sequence[str],
        group_id: Optional[str] = None,
        observability=None,
        *,
        starvation_limit: int = 8,
        idle_poll_ms: int = PRIORITY_LANE_IDLE_POLL_MS,
        refetch_wait_ms: int = PRIORITY_LANE_REFETCH_WAIT_MS,
        metadata_max_age_ms: int = PRIORITY_LANE_METADATA_MAX_AGE_MS,
    ):
        super().__init__(config, group_id=group_id, observability=observability)
        topics = [str(topic) for topic in lane_topics]
        if not topics or len(set(topics)) != len(topics):
            raise ValueError("priority lanes need distinct topics")
        self.lane_topics = tuple(topics)
        self._lane_of_topic = {topic: lane for lane, topic in enumerate(topics)}
        self.starvation_limit = max(1, int(starvation_limit))
        self.idle_poll_ms = max(1, int(idle_poll_ms))
        self.refetch_wait_ms = max(1, int(refetch_wait_ms))
        self.metadata_max_age_ms = max(1000, int(metadata_max_age_ms))
        # Records taken from higher lanes since each lane was last served or
        # last found without a ready record.
        self._waited = [0] * len(topics)
        # Partitions being fetched again, and until when records may arrive.
        self._refetch_until: Dict[TopicPartition, float] = {}
        # The offset after the last record taken from each partition.
        self._taken_to: Dict[TopicPartition, int] = {}

    def _create_consumer(self, topics: List[str]) -> AIOKafkaConsumer:
        # A pattern matches only topics that exist. Subscribing to the names
        # would make start() wait for a missing lane and then fail (aiokafka
        # raises UnknownTopicOrPartitionError), stopping the normal lane too,
        # and could make a broker auto-create the lane with default partitions.
        options = self._consumer_options()
        options["fetch_max_wait_ms"] = PRIORITY_LANE_FETCH_MAX_WAIT_MS
        options["metadata_max_age_ms"] = self.metadata_max_age_ms
        consumer = AIOKafkaConsumer(**options)
        consumer.subscribe(
            pattern="^(?:" + "|".join(re.escape(topic) for topic in topics) + ")$"
        )
        return consumer

    async def start(self, topics: Optional[List[str]] = None):
        """Subscribe to the lanes that exist; log the ones that do not."""
        if topics is not None and list(topics) != list(self.lane_topics):
            raise ValueError("a priority lane consumer subscribes to its lanes")
        await super().start(list(self.lane_topics))
        await self._log_missing_lanes()

    async def _log_missing_lanes(self) -> None:
        if self.consumer is None:
            return
        try:
            existing = await self.consumer.topics()
        except Exception as exc:
            logger.warning(f"Could not list Kafka topics to check lanes: {exc}")
            return
        missing = [topic for topic in self.lane_topics if topic not in existing]
        if missing:
            # Consumed once created (next metadata refresh); until then tasks
            # for it cannot be published.
            logger.error(
                "priority_lane_topics_missing",
                extra={"missing_topics": missing, "group_id": self.group_id},
            )

    async def consume(self):
        """Take records lane by lane until stopped."""
        if not self.config.enable or not self.is_connected:
            logger.warning("Kafka consumer not ready, cannot consume")
            return

        self.is_running = True
        logger.info(
            "Starting priority lane consumption",
            extra={"lanes": list(self.lane_topics)},
        )
        try:
            while self.is_running:
                message = await self._next_message()
                if message is not None:
                    await self._handle_and_commit(message)
        except (asyncio.CancelledError, ConsumerStoppedError):
            logger.info("Priority lane consumer loop stopped")
        except Exception as e:
            logger.error(f"Error in priority lane consumer loop: {e}")
        finally:
            self.is_running = False

    async def _next_message(self):
        """One record from the highest lane that has one, or None after a wait."""
        consumer = self.consumer
        if consumer is None:
            return None
        assigned = consumer.assignment()
        self._forget_revoked(assigned)
        lanes = self._partitions_by_lane(assigned)
        # A lane that waited for starvation_limit records gets one it has
        # ready; it does not wait for records still being fetched.
        for lane in self._starving_lanes():
            message = await self._take_ready(consumer, lanes[lane])
            if message is not None:
                self._served(lane)
                return message
            self._waited[lane] = 0
        last = len(lanes) - 1
        for lane, partitions in enumerate(lanes):
            message = await self._take_ready(consumer, partitions)
            if message is None and lane < last:
                message = await self._take_refetched(consumer, partitions)
            if message is not None:
                self._served(lane)
                return message
            self._waited[lane] = 0

        message = _first_record(
            await consumer.getmany(timeout_ms=self.idle_poll_ms, max_records=1)
        )
        if message is None:
            return None
        await self._took(consumer, message)
        lane = self._lane_of_topic.get(message.topic, last)
        # A higher-lane record that arrived with this one (or is still on its
        # way) goes first; this one is put back and fetched again.
        lanes = self._partitions_by_lane(consumer.assignment())
        for higher in range(lane):
            ready = await self._take_ready(consumer, lanes[higher])
            if ready is None:
                ready = await self._take_refetched(consumer, lanes[higher])
            if ready is not None:
                self._put_back(consumer, message)
                self._served(higher)
                return ready
        self._served(lane)
        return message

    def _partitions_by_lane(self, assigned) -> List[List[TopicPartition]]:
        lanes: List[List[TopicPartition]] = [[] for _ in self.lane_topics]
        for tp in assigned:
            lane = self._lane_of_topic.get(tp.topic)
            if lane is not None:
                lanes[lane].append(tp)
        return lanes

    def _forget_revoked(self, assigned) -> None:
        # A partition assigned again later starts from its committed offset.
        for state in (self._refetch_until, self._taken_to):
            for tp in [tp for tp in state if tp not in assigned]:
                del state[tp]

    def _starving_lanes(self) -> List[int]:
        return [
            lane
            for lane in range(len(self.lane_topics))
            if self._waited[lane] >= self.starvation_limit
        ]

    async def _take_ready(self, consumer, partitions: List[TopicPartition]):
        """A record already fetched for one of these partitions, if any."""
        # getmany() without partitions means every partition, so a lane with
        # no assigned partition is skipped instead.
        if not partitions:
            return None
        message = _first_record(
            await consumer.getmany(*partitions, timeout_ms=0, max_records=1)
        )
        if message is not None:
            await self._took(consumer, message)
        return message

    async def _take_refetched(self, consumer, partitions: List[TopicPartition]):
        """Wait for records of partitions being fetched again, if any.

        A partition is being fetched again after this worker took its last
        fetched record, or when its last fetch ended before the partition's
        end (a batch is cut off at max_partition_fetch_bytes): records past
        what was taken then exist. Once the wait finds nothing, the partition
        counts as caught up.
        """
        now = time.monotonic()
        for tp in partitions:
            if self._refetch_until.get(tp, 0.0) > now:
                continue
            highwater = self._highwater(consumer, tp)
            taken_to = self._taken_to.get(tp)
            if highwater is not None and taken_to is not None and highwater > taken_to:
                self._refetch_until[tp] = now + self.refetch_wait_ms / 1000.0
        coming = [tp for tp in partitions if self._refetch_until.get(tp, 0.0) > now]
        if not coming:
            return None
        deadline = max(self._refetch_until[tp] for tp in coming)
        # Any partition of the lane may deliver meanwhile.
        message = _first_record(
            await consumer.getmany(
                *partitions,
                timeout_ms=max(1, int((deadline - now) * 1000)),
                max_records=1,
            )
        )
        if message is not None:
            await self._took(consumer, message)
            return message
        for tp in coming:
            self._refetch_until.pop(tp, None)
            highwater = self._highwater(consumer, tp)
            if highwater is not None:
                self._taken_to[tp] = max(self._taken_to.get(tp, 0), highwater)
        return None

    async def _took(self, consumer, message) -> None:
        """Bookkeeping for a taken record; refetch its partition if it ran out.

        aiokafka notices that a partition's fetched batch is used up only on
        the next read of that partition, and fetches it again only then, so
        the lane would look empty when the next task is chosen even with
        records on the broker. Reading the partition once more right away
        starts that fetch while the task runs. The highwater (the log end when
        the batch was fetched) tells whether this was the batch's last record.
        """
        tp = TopicPartition(message.topic, message.partition)
        self._taken_to[tp] = message.offset + 1
        self._refetch_until.pop(tp, None)
        highwater = self._highwater(consumer, tp)
        if highwater is None or message.offset + 1 < highwater:
            return  # later records follow in this batch (or a cut-off one)
        extra = _first_record(
            await consumer.getmany(tp, timeout_ms=0, max_records=1)
        )
        if extra is not None:
            # Not expected: the batch had more records after all. Keep it for
            # the next choice.
            self._put_back(consumer, extra)
            return
        self._refetch_until[tp] = time.monotonic() + self.refetch_wait_ms / 1000.0

    @staticmethod
    def _highwater(consumer, tp: TopicPartition) -> Optional[int]:
        try:
            return consumer.highwater(tp)
        except (IllegalStateError, AssertionError, AttributeError):
            return None  # revoked meanwhile

    def _served(self, lane: int) -> None:
        self._waited[lane] = 0
        for lower in range(lane + 1, len(self._waited)):
            self._waited[lower] += 1

    def _put_back(self, consumer, message) -> None:
        """Return a taken record: seek drops the batch and fetches it again."""
        tp = TopicPartition(message.topic, message.partition)
        try:
            consumer.seek(tp, message.offset)
        except (IllegalStateError, AssertionError):
            # The partition was revoked meanwhile (aiokafka asserts when no
            # assignment exists at all); its new owner reads the record from
            # the committed offset.
            return
        self._taken_to[tp] = message.offset
        self._refetch_until[tp] = time.monotonic() + self.refetch_wait_ms / 1000.0


class KafkaManager:
    """
    High-level Kafka manager for the video commerce system.

    Provides convenient methods for common operations like sending
    user interactions, video processing tasks, and recommendation events.
    """

    def __init__(self, config: KafkaConfig, observability=None):
        """Initialize the Kafka manager."""
        self.config = config
        self.observability = observability
        self.producer = KafkaProducerClient(config, observability=observability)
        self._consumers: Dict[str, KafkaConsumerClient] = {}

        logger.info("KafkaManager initialized")

    async def start(self):
        """Start the Kafka manager (producer only, consumers started separately)."""
        await self.producer.start()

    async def stop(self):
        """Stop the Kafka manager and all connections."""
        await self.producer.stop()
        for consumer in self._consumers.values():
            await consumer.stop()

    # ==================== User Interaction Events ====================

    async def send_user_interaction(
        self,
        user_id: str,
        product_id: str,
        action: str,
        event_id: Optional[str] = None,
        context: Optional[Dict[str, Any]] = None,
        timestamp: Optional[float] = None,
        event_time: Optional[float] = None,
        server_received_at: Optional[float] = None,
        request_id: Optional[str] = None,
        client_event_time: Optional[float] = None,
    ) -> bool:
        """
        Send a user interaction event to Kafka.

        Args:
            user_id: User identifier
            product_id: Product identifier
            action: Interaction type (view, click, purchase, etc.)
            context: Additional context data
            event_time: Server-bounded event time used as the PIT anchor
            client_event_time: Raw client-supplied time, kept for skew analysis

        Returns:
            True if sent successfully
        """
        resolved_event_time = (
            float(event_time)
            if event_time is not None
            else (float(timestamp) if timestamp is not None else time.time())
        )
        received_at = (
            time.time() if server_received_at is None else float(server_received_at)
        )
        event = _build_event_payload(
            "user_interaction",
            event_id=event_id,
            request_id=request_id,
            occurred_at=resolved_event_time,
            user_id=user_id,
            product_id=product_id,
            action=action,
            context=context or {},
            event_time=resolved_event_time,
            timestamp=resolved_event_time,
            server_received_at=received_at,
            client_event_time=(
                None if client_event_time is None else float(client_event_time)
            ),
        )
        _add_interaction_history_lineage(
            event,
            user_id=user_id,
            product_id=product_id,
            action=action,
            context=context or {},
            event_time=resolved_event_time,
            available_at=received_at,
        )

        return await self.producer.send(
            topic=self.config.user_interactions_topic,
            value=event,
            key=user_id,  # Partition by user for ordering
            headers=_build_headers(request_id, event["event_id"]),
        )

    async def send_user_interaction_async(
        self,
        user_id: str,
        product_id: str,
        action: str,
        event_id: Optional[str] = None,
        context: Optional[Dict[str, Any]] = None,
        timestamp: Optional[float] = None,
        event_time: Optional[float] = None,
        server_received_at: Optional[float] = None,
        request_id: Optional[str] = None,
        client_event_time: Optional[float] = None,
    ) -> bool:
        """Enqueue a user interaction event without waiting for broker ack."""
        resolved_event_time = (
            float(event_time)
            if event_time is not None
            else (float(timestamp) if timestamp is not None else time.time())
        )
        received_at = (
            time.time() if server_received_at is None else float(server_received_at)
        )
        event = _build_event_payload(
            "user_interaction",
            event_id=event_id,
            request_id=request_id,
            occurred_at=resolved_event_time,
            user_id=user_id,
            product_id=product_id,
            action=action,
            context=context or {},
            event_time=resolved_event_time,
            timestamp=resolved_event_time,
            server_received_at=received_at,
            client_event_time=(
                None if client_event_time is None else float(client_event_time)
            ),
        )
        _add_interaction_history_lineage(
            event,
            user_id=user_id,
            product_id=product_id,
            action=action,
            context=context or {},
            event_time=resolved_event_time,
            available_at=received_at,
        )

        return await self.producer.send_nowait(
            topic=self.config.user_interactions_topic,
            value=event,
            key=user_id,
            headers=_build_headers(request_id, event["event_id"]),
        )

    # ==================== Video Processing Tasks ====================

    async def send_video_processing_task(
        self,
        content_id: str,
        file_path: str,
        filename: Optional[str] = None,
        user_id: Optional[str] = None,
        priority: str = "normal",
        request_id: Optional[str] = None,
    ) -> bool:
        """
        Send a video processing task to Kafka.

        Args:
            content_id: Content identifier
            file_path: Path to the video file
            user_id: Optional user who uploaded the content
            priority: Task priority (low, normal, high); picks the lane topic
                when priority lanes are enabled

        Returns:
            True if sent successfully
        """
        task = _build_event_payload(
            "video_processing_task",
            request_id=request_id,
            content_id=content_id,
            file_path=file_path,
            filename=filename,
            user_id=user_id,
            priority=priority,
            timestamp=time.time(),
            status="pending",
        )

        return await self.producer.send(
            topic=self.config.video_processing_topic_for(priority),
            value=task,
            key=content_id,
            headers=_build_headers(request_id, task["event_id"]),
        )

    async def publish_video_processing_task_payload(
        self, event: Dict[str, Any]
    ) -> bool:
        """Publish a previously persisted content task without regenerating identity.

        With priority lanes the task's ``priority`` picks the topic, so a
        republished (redriven) task stays in its lane.
        """
        event_id = str(event.get("event_id") or "").strip()
        content_id = str(event.get("content_id") or "").strip()
        if not event_id or not content_id:
            raise ValueError("content task requires event_id and content_id")
        return await self.producer.send(
            topic=self.config.video_processing_topic_for(event.get("priority")),
            value=dict(event),
            key=content_id,
            headers=_build_headers(event.get("request_id"), event_id),
        )

    # ==================== Recommendation Events ====================

    async def send_recommendation_event(
        self,
        user_id: str,
        recommendations: List[str],
        response_time_ms: int,
        metadata: Optional[Dict[str, Any]] = None,
        request_id: Optional[str] = None,
        event_id: Optional[str] = None,
    ) -> bool:
        """
        Send a recommendation event to Kafka.

        Args:
            user_id: User identifier
            recommendations: List of recommended product IDs
            response_time_ms: Response time in milliseconds
            metadata: Additional metadata

        Returns:
            True if sent successfully
        """
        event = self.build_recommendation_event(
            user_id=user_id,
            recommendations=recommendations,
            response_time_ms=response_time_ms,
            metadata=metadata,
            request_id=request_id,
            event_id=event_id,
        )
        return await self.publish_recommendation_event_payload(event)

    def build_recommendation_event(
        self,
        *,
        user_id: str,
        recommendations: List[str],
        response_time_ms: int,
        metadata: Optional[Dict[str, Any]] = None,
        request_id: Optional[str] = None,
        event_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Build a stable recommendation event suitable for a durable outbox."""
        published_at = time.time()
        event_metadata = dict(metadata or {})
        observation_time = float(event_metadata.get("as_of_ts") or published_at)
        source_version = str(
            event_metadata.get("ranking_model_version")
            or event_metadata.get("model_version")
            or "unversioned"
        )
        event = _build_event_payload(
            "recommendation_served",
            event_id=event_id,
            request_id=request_id,
            occurred_at=published_at,
            user_id=user_id,
            recommendations=recommendations,
            num_recommendations=len(recommendations),
            response_time_ms=response_time_ms,
            metadata=event_metadata,
            timestamp=published_at,
        )
        event.update(
            {
                "payload_schema_version": FEATURE_HISTORY_PAYLOAD_SCHEMA_VERSION,
                "feature_definition_version": RANKING_LTR_FEATURE_DEFINITION_VERSION,
                "event_time": observation_time,
                "available_at": published_at,
                "source_event_id": event["event_id"],
                "source_version": source_version,
                "payload_hash": payload_sha256(
                    {
                        "user_id": user_id,
                        "recommendations": recommendations,
                        "response_time_ms": response_time_ms,
                        "metadata": event_metadata,
                    }
                ),
            }
        )

        return event

    async def publish_recommendation_event_payload(self, event: Dict[str, Any]) -> bool:
        """Publish a prebuilt event without changing its event identity."""
        return await self.producer.send(
            topic=self.config.recommendation_events_topic,
            value=event,
            key=str(event.get("user_id") or ""),
            headers=_build_headers(event.get("request_id"), event["event_id"]),
        )

    async def publish_recommendation_outbox_event(self, event: Dict[str, Any]) -> None:
        """Publish a staged outbox event, raising a classified ``KafkaPublishError``.

        ``KafkaMessageTooLargeError`` tells the dispatcher the row can never be
        delivered and must go terminal instead of retrying.
        """
        await self.producer.send_or_raise(
            topic=self.config.recommendation_events_topic,
            value=event,
            key=str(event.get("user_id") or ""),
            headers=_build_headers(event.get("request_id"), event["event_id"]),
        )

    async def send_recommendation_view(
        self,
        *,
        event_id: str,
        impression_id: str,
        user_id: str,
        product_id: str,
        position: int,
        viewed_at: float,
        context: Optional[Dict[str, Any]] = None,
        request_id: Optional[str] = None,
        client_viewed_at: Optional[float] = None,
        served_at: Optional[float] = None,
        server_received_at: Optional[float] = None,
    ) -> bool:
        """Publish a viewport-confirmed slate item.

        ``viewed_at`` is the server-bounded view time and becomes the PIT
        ``event_time``; ``client_viewed_at`` keeps the raw client clock value.
        """
        published_at = time.time()
        view_payload = {
            "impression_id": impression_id,
            "user_id": user_id,
            "product_id": product_id,
            "position": position,
            "context": dict(context or {}),
        }
        event = _build_event_payload(
            "recommendation_viewed",
            event_id=event_id,
            request_id=request_id,
            occurred_at=viewed_at,
            impression_id=impression_id,
            user_id=user_id,
            product_id=product_id,
            position=position,
            context=dict(context or {}),
            viewed_at=viewed_at,
            timestamp=viewed_at,
            client_viewed_at=(
                float(viewed_at) if client_viewed_at is None else float(client_viewed_at)
            ),
            served_at=None if served_at is None else float(served_at),
            server_received_at=(
                None if server_received_at is None else float(server_received_at)
            ),
        )
        event.update(
            {
                "payload_schema_version": FEATURE_HISTORY_PAYLOAD_SCHEMA_VERSION,
                "feature_definition_version": RANKING_LTR_FEATURE_DEFINITION_VERSION,
                "event_time": viewed_at,
                "available_at": published_at,
                "source_event_id": event["event_id"],
                "source_version": "client-view-v1",
                "payload_hash": payload_sha256(view_payload),
            }
        )
        return await self.producer.send(
            topic=self.config.recommendation_events_topic,
            value=event,
            key=user_id,
            headers=_build_headers(request_id, event["event_id"]),
        )

    # ==================== Feature Update Events ====================

    async def send_feature_update(
        self,
        entity_type: str,
        entity_id: str,
        feature_updates: Dict[str, Any],
        request_id: Optional[str] = None,
    ) -> bool:
        """
        Send a feature update event to Kafka.

        Args:
            entity_type: Type of entity (user, product, content)
            entity_id: Entity identifier
            feature_updates: Dictionary of feature updates

        Returns:
            True if sent successfully
        """
        event = _build_event_payload(
            "feature_update",
            request_id=request_id,
            entity_type=entity_type,
            entity_id=entity_id,
            updates=feature_updates,
            timestamp=time.time(),
        )

        return await self.producer.send(
            topic=self.config.feature_updates_topic,
            value=event,
            key=f"{entity_type}:{entity_id}",
            headers=_build_headers(request_id, event["event_id"]),
        )

    async def send_catalog_feature_event(self, event: Dict[str, Any]) -> bool:
        """Publish a pre-built deterministic catalog history event."""
        event_id = str(event.get("event_id") or "")
        entity_id = str(event.get("entity_id") or "")
        if not event_id or not entity_id:
            raise ValueError("catalog feature event requires event_id and entity_id")
        request_id = event.get("request_id")
        await self.producer.send_or_raise(
            topic=self.config.catalog_feature_events_topic,
            value=dict(event),
            key=entity_id,
            headers=_build_headers(request_id, event_id),
        )
        return True

    async def send_feature_history_backfill_event(
        self,
        *,
        topic: str,
        event: Dict[str, Any],
        key: str,
    ) -> bool:
        """Publish a prebuilt immutable history event to an isolated backfill topic."""
        event_id = str(
            event.get("event_id") or event.get("source_event_id") or ""
        ).strip()
        if not event_id or not key:
            raise ValueError("backfill event requires event_id and key")
        return await self.producer.send(
            topic=topic,
            value=dict(event),
            key=key,
            headers=_build_headers(event.get("request_id"), event_id),
        )

    # ==================== Consumer Management ====================

    def create_consumer(self, group_id: str) -> KafkaConsumerClient:
        """Create a new consumer with a specific group ID."""
        consumer = KafkaConsumerClient(
            self.config, group_id, observability=self.observability
        )
        self._consumers[group_id] = consumer
        return consumer

    # ==================== Health Check ====================

    async def health_check(self) -> Dict[str, Any]:
        """Check the health of the Kafka manager."""
        producer_health = await self.producer.health_check()
        consumer_health = {}

        for group_id, consumer in self._consumers.items():
            consumer_health[group_id] = await consumer.health_check()

        return {
            "producer": producer_health,
            "consumers": consumer_health,
            "enabled": self.config.enable,
        }


# Global Kafka manager instance
_kafka_manager: Optional[KafkaManager] = None


def get_kafka_manager(
    config: Optional[KafkaConfig] = None, observability=None
) -> KafkaManager:
    """Get the global Kafka manager instance."""
    global _kafka_manager

    if _kafka_manager is None:
        if config is None:
            from video_commerce.common.config import get_kafka_config

            config = get_kafka_config()
        _kafka_manager = KafkaManager(config, observability=observability)
    elif (
        observability is not None
        and getattr(_kafka_manager, "observability", None) is None
    ):
        _kafka_manager.observability = observability
        _kafka_manager.producer.observability = observability

    return _kafka_manager


async def init_kafka(config: KafkaConfig, observability=None) -> KafkaManager:
    """Initialize and start the global Kafka manager."""
    manager = get_kafka_manager(config, observability=observability)
    await manager.start()
    return manager


# A dropped producer means the broker was up a moment ago, so poll for it more
# often than the startup retry does; failed attempts are cheap.
RECONNECT_MAX_BACKOFF_SECONDS = 5.0


class KafkaProducerSupervisor:
    """Start a service's Kafka manager and keep retrying in the background.

    Services used to set their manager to None forever when Kafka was briefly
    unavailable at startup, which left the pod unready (or uploads failing)
    until someone restarted it. ``start`` returns the manager when the first
    attempt succeeds; otherwise it returns None and keeps retrying with
    exponential backoff, calling ``on_connected`` once a later attempt works.
    """

    def __init__(
        self,
        config: KafkaConfig,
        *,
        service_name: str,
        observability=None,
        on_connected: Optional[Callable[["KafkaManager"], None]] = None,
        initial_backoff_seconds: float = 1.0,
        max_backoff_seconds: float = 60.0,
    ) -> None:
        self.config = config
        self.service_name = service_name
        self.observability = observability
        self.on_connected = on_connected
        self.initial_backoff_seconds = initial_backoff_seconds
        self.max_backoff_seconds = max_backoff_seconds
        self.manager: Optional[KafkaManager] = None
        self._task: Optional[asyncio.Task] = None

    @property
    def connected(self) -> bool:
        return self.manager is not None

    async def _attempt(self) -> bool:
        try:
            manager = await init_kafka(self.config, observability=self.observability)
        except Exception as exc:
            logger.warning("%s Kafka init failed: %s", self.service_name, exc)
            return False
        self.manager = manager
        manager.producer.on_unreachable = self.reconnect_in_background
        if self.on_connected is not None:
            self.on_connected(manager)
        return True

    async def start(self) -> Optional["KafkaManager"]:
        if not self.config.enable:
            return None
        if await self._attempt():
            return self.manager
        self._task = asyncio.create_task(self._retry_loop())
        return None

    async def _retry_loop(self) -> None:
        delay = self.initial_backoff_seconds
        while True:
            await asyncio.sleep(delay)
            if await self._attempt():
                logger.info("%s Kafka producer connected after retry", self.service_name)
                return
            delay = min(self.max_backoff_seconds, delay * 2)

    def reconnect_in_background(self) -> None:
        """Restart a started manager's dropped producer off the request path.

        The producer calls this when it drops itself after the broker became
        unreachable, and callers that fail fast on ``producer.is_connected``
        call it too, since they never reach the inline reconnect in
        ``KafkaProducerClient.send``. Repeated calls share one loop.
        """
        if not self.config.enable or self.manager is None:
            return
        if self.manager.producer.is_connected:
            return
        if self._task is not None and not self._task.done():
            return
        self._task = asyncio.create_task(self._reconnect_loop(self.manager))

    async def _reconnect_loop(self, manager: "KafkaManager") -> None:
        delay = self.initial_backoff_seconds
        while not manager.producer.is_connected:
            try:
                await manager.producer.start()
            except Exception as exc:
                logger.warning(
                    "%s Kafka producer reconnect failed: %s", self.service_name, exc
                )
                await asyncio.sleep(delay)
                delay = min(
                    self.max_backoff_seconds, RECONNECT_MAX_BACKOFF_SECONDS, delay * 2
                )
        logger.info("%s Kafka producer reconnected", self.service_name)

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None
        if self.manager is not None:
            await close_kafka()
            self.manager = None


async def close_kafka():
    """Close the global Kafka manager."""
    global _kafka_manager
    if _kafka_manager:
        await _kafka_manager.stop()
        _kafka_manager = None
