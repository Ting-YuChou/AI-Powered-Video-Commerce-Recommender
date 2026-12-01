"""Content processing priorities, highest first.

The order is the Kafka lane order (``KAFKA_VIDEO_PRIORITY_LANES_ENABLED``) and
the content outbox claim order (``content_task_outbox.priority_rank``).
"""

from typing import Any

CONTENT_PRIORITIES = ("high", "normal", "low")
DEFAULT_CONTENT_PRIORITY = "normal"
CONTENT_PRIORITY_RANKS = {
    priority: rank for rank, priority in enumerate(CONTENT_PRIORITIES)
}


def normalize_content_priority(priority: Any) -> str:
    """A known priority as is; anything else (missing, legacy, typo) is normal."""
    value = str(priority or "").strip().lower()
    return value if value in CONTENT_PRIORITY_RANKS else DEFAULT_CONTENT_PRIORITY


def content_priority_rank(priority: Any) -> int:
    """0 for high, 1 for normal, 2 for low."""
    return CONTENT_PRIORITY_RANKS[normalize_content_priority(priority)]
