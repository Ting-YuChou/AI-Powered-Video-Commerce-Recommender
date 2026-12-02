"""Trimodal ranking context for content stored as a serving view (``cfmm:``).

A serving view leaves the frame and OCR/ASR text embeddings in the v4
artifact. Trimodal ranking (``RANKING_TRIMODAL_ENABLED``) therefore reads
their packed form, ``pack_content_features`` of the full features, from
Redis under ``cfmm:<content_id>:<artifact_sha256>``. Content workers write it
with the features; on a miss the recommendation service rebuilds it from the
artifact.
"""

from __future__ import annotations

import asyncio
from typing import Any, Dict, Optional

from video_commerce.common.models import ContentFeatures, stored_as_serving_view
from video_commerce.ml.content_artifacts import (
    content_artifact_reference,
    load_content_feature_artifact,
)
from video_commerce.ml.temporal_multimodal import (
    MULTIMODAL_CONTEXT_SCHEMA_VERSION,
    pack_content_features,
)


def uses_multimodal_context_cache(features: ContentFeatures) -> bool:
    """Whether trimodal ranking reads this content's context from ``cfmm:``.

    True for a serving view and for full features that are stored as one.
    Content stored whole is packed directly at ranking time.
    """
    return bool(features.heavy_fields_externalized) or stored_as_serving_view(
        features
    )


def is_current_multimodal_context(context: Any) -> bool:
    """Whether a cached context has the wire format ranking expects now.

    An entry written by a version with another format counts as missing.
    """
    return (
        isinstance(context, dict)
        and context.get("schema_version") == MULTIMODAL_CONTEXT_SCHEMA_VERSION
    )


async def build_content_multimodal_context(
    features: ContentFeatures, *, object_storage: Any
) -> Dict[str, Any]:
    """``pack_content_features`` of the full features; loads a view's artifact.

    Decoding and packing run in a thread: the recommendation service rebuilds
    on the event loop that serves its requests.
    """
    if features.heavy_fields_externalized:
        reference = content_artifact_reference(features)
        if reference is None or object_storage is None:
            raise ValueError(
                f"serving view {features.content_id} has no loadable artifact"
            )
        features = await load_content_feature_artifact(object_storage, reference)
    return await asyncio.to_thread(pack_content_features, features)


async def cache_content_multimodal_context(
    feature_store: Any, features: ContentFeatures, *, object_storage: Any = None
) -> Optional[Dict[str, Any]]:
    """Write the ``cfmm:`` context of content stored as a serving view.

    Returns the context, or None without writing for content stored whole.
    """
    if not uses_multimodal_context_cache(features):
        return None
    context = await build_content_multimodal_context(
        features, object_storage=object_storage
    )
    await feature_store.store_content_multimodal_context(
        features.content_id, str(features.artifact_sha256), context
    )
    return context
