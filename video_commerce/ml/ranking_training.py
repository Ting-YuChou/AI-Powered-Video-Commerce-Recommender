"""Typed ranking examples and versioned training-label construction."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

from video_commerce.common.models import (
    ContentFeatures,
    require_full_content_features,
)
from video_commerce.ml.ranking_features import FeatureBundle


# v2: PIT feedback is attributed per impression (context.impression_id) to displayed,
# deduplicated observations only; must match PointInTimeFeatureJoinJob.
RANKING_LABEL_DEFINITION_VERSION = "ranking_labels_v2_impression"
GROSS_REVENUE_LABEL_DEFINITION_VERSION = "ranking_labels_v2_gross_revenue"
# Graded relevance of an impression that was only viewed (no engagement).
VIEW_RELEVANCE = 1.0
_ATTRIBUTION_ACTIONS = {"view", "click", "add_to_cart", "purchase"}


@dataclass(frozen=True)
class AttributionFacts:
    attributed_action: str
    attributed_click: bool
    attributed_purchase: bool
    attributed_value: Optional[float] = None
    attributed_value_source: Optional[str] = None
    attributed_value_currency: Optional[str] = None
    attributed_value_conflict: bool = False

    def __post_init__(self) -> None:
        action = str(self.attributed_action or "").strip().lower()
        object.__setattr__(self, "attributed_action", action)
        if action not in _ATTRIBUTION_ACTIONS:
            raise ValueError(f"unsupported attributed action: {action}")
        if self.attributed_purchase and not self.attributed_click:
            raise ValueError("purchase attribution must also be click-attributed")
        if action == "purchase" and not self.attributed_purchase:
            raise ValueError("purchase action requires purchase attribution")
        if action in {"click", "add_to_cart"} and not self.attributed_click:
            raise ValueError(f"{action} action requires click attribution")
        if self.attributed_value is not None:
            value = float(self.attributed_value)
            if not math.isfinite(value) or value < 0:
                raise ValueError("attributed value must be finite and non-negative")
            if not self.attributed_purchase:
                raise ValueError("attributed value requires purchase attribution")
            if not str(self.attributed_value_source or "").strip():
                raise ValueError("attributed value requires a source")
            object.__setattr__(self, "attributed_value", value)


@dataclass(frozen=True)
class TrainingLabels:
    label_definition_version: str
    ctr: float
    cvr: float
    ctcvr: float
    cvr_mask: float
    business_value: float
    value_mask: float
    relevance: float
    value_rejection_reason: Optional[str] = None


@dataclass(frozen=True)
class RankingTrainingExample:
    observation_id: str
    impression_id: str
    bundle: FeatureBundle
    attribution: AttributionFacts
    is_slate_sample: bool = True
    multimodal_content: Optional[ContentFeatures] = None
    candidate_embeddings: Optional[Mapping[str, Sequence[float]]] = None

    def __post_init__(self) -> None:
        if not str(self.observation_id or "").strip():
            raise ValueError("ranking training example requires observation_id")
        if not str(self.impression_id or "").strip():
            raise ValueError("PIT ranking training example requires impression_id")


@dataclass(frozen=True)
class RankingTrainingBatch:
    """One aligned ranking batch with model inputs kept separate from labels."""

    base_features: torch.Tensor
    labels: Dict[str, torch.Tensor]
    trimodal_inputs: Dict[str, torch.Tensor] = field(default_factory=dict)
    din_inputs: Dict[str, torch.Tensor] = field(default_factory=dict)


@dataclass(frozen=True)
class RankingTrainingTensors:
    """Full training tensors before deterministic impression-aware batching."""

    base_features: torch.Tensor
    labels: Dict[str, torch.Tensor]
    trimodal_inputs: Dict[str, torch.Tensor] = field(default_factory=dict)
    din_inputs: Dict[str, torch.Tensor] = field(default_factory=dict)

    def select(self, indices: torch.Tensor) -> RankingTrainingBatch:
        def select_group(values: Mapping[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
            return {
                key: value.index_select(0, indices) for key, value in values.items()
            }

        return RankingTrainingBatch(
            base_features=self.base_features.index_select(0, indices),
            labels=select_group(self.labels),
            trimodal_inputs=select_group(self.trimodal_inputs),
            din_inputs=select_group(self.din_inputs),
        )


class RankingLabelBuilder:
    """Produce model targets exclusively from finalized attribution facts."""

    version = RANKING_LABEL_DEFINITION_VERSION

    def __init__(
        self,
        *,
        target_policy: str = "legacy_preference",
        value_currency: str = "USD",
    ) -> None:
        normalized_policy = str(target_policy or "").strip().lower()
        if normalized_policy not in {"legacy_preference", "gross_revenue_v1"}:
            raise ValueError("unsupported ranking value target policy")
        normalized_currency = str(value_currency or "").strip().upper()
        if not normalized_currency:
            raise ValueError("ranking value currency is required")
        self.target_policy = normalized_policy
        self.value_currency = normalized_currency
        self.version = (
            GROSS_REVENUE_LABEL_DEFINITION_VERSION
            if normalized_policy == "gross_revenue_v1"
            else RANKING_LABEL_DEFINITION_VERSION
        )

    def build(self, facts: AttributionFacts) -> TrainingLabels:
        clicked = bool(facts.attributed_click)
        purchased = bool(facts.attributed_purchase)
        has_value = purchased and facts.attributed_value is not None
        rejection_reason: Optional[str] = None
        if purchased and not has_value and self.target_policy == "gross_revenue_v1":
            rejection_reason = "missing_value"
        if has_value and self.target_policy == "gross_revenue_v1":
            source = str(facts.attributed_value_source or "").strip().lower()
            currency = str(facts.attributed_value_currency or "").strip().upper()
            if facts.attributed_value_conflict:
                rejection_reason = "conflicting_gross_revenue_values"
            elif source not in {"purchase_value", "gmv"}:
                rejection_reason = "unsupported_value_source"
            elif currency != self.value_currency:
                rejection_reason = "currency_mismatch"
            if rejection_reason is not None:
                has_value = False
        value = float(facts.attributed_value) if has_value else 0.0
        relevance = {
            "view": VIEW_RELEVANCE,
            "click": 2.0,
            "add_to_cart": 3.0,
            "purchase": 4.0 + math.log1p(value),
        }[facts.attributed_action]
        labels = TrainingLabels(
            label_definition_version=self.version,
            ctr=1.0 if clicked else 0.0,
            cvr=1.0 if purchased else 0.0,
            ctcvr=1.0 if purchased else 0.0,
            cvr_mask=1.0 if clicked else 0.0,
            business_value=value,
            value_mask=1.0 if has_value else 0.0,
            relevance=relevance,
            value_rejection_reason=rejection_reason,
        )
        values = (
            labels.ctr,
            labels.cvr,
            labels.ctcvr,
            labels.cvr_mask,
            labels.business_value,
            labels.value_mask,
            labels.relevance,
        )
        if not np.isfinite(np.asarray(values, dtype=np.float64)).all():
            raise ValueError("ranking labels contain NaN or infinity")
        return labels


class TrainingTensorBuilder:
    """Assemble typed examples and versioned labels into model tensors."""

    def __init__(
        self,
        assembler,
        *,
        device: Optional[torch.device] = None,
        label_builder: Optional[RankingLabelBuilder] = None,
        value_bucket_id: Optional[Callable[[dict[str, Any]], int]] = None,
        fit_value_transform: Optional[Callable[[list[dict[str, Any]]], None]] = None,
        transform_value: Optional[Callable[[float, int], float]] = None,
    ) -> None:
        self.assembler = assembler
        self.device = device or torch.device("cpu")
        self.label_builder = label_builder or RankingLabelBuilder()
        self.value_bucket_id = value_bucket_id or (lambda _metadata: 0)
        self.fit_value_transform = fit_value_transform or (lambda _records: None)
        self.transform_value = transform_value or (lambda value, _bucket: value)

    def build(
        self,
        examples: Sequence[RankingTrainingExample],
        *,
        fit_value_transform: bool = True,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        if not examples:
            return torch.empty(0, device=self.device), {}
        features = self.assembler.build_many([example.bundle for example in examples])
        built_labels = [
            self.label_builder.build(example.attribution) for example in examples
        ]
        bucket_ids = [
            int(self.value_bucket_id(dict(example.bundle.product_metadata)))
            for example in examples
        ]
        value_records = [
            {"business_value": label.business_value, "value_bucket": bucket_id}
            for label, bucket_id in zip(built_labels, bucket_ids)
            if label.value_mask > 0.0
        ]
        if fit_value_transform:
            self.fit_value_transform(value_records)
        normalized_values = [
            self.transform_value(label.business_value, bucket_id)
            if label.value_mask > 0.0
            else 0.0
            for label, bucket_id in zip(built_labels, bucket_ids)
        ]
        group_mapping: dict[str, int] = {}
        group_ids = []
        for example in examples:
            group_id = group_mapping.setdefault(
                example.impression_id, len(group_mapping)
            )
            group_ids.append(group_id)

        def column(values: Sequence[float]) -> torch.Tensor:
            return torch.tensor(
                values, dtype=torch.float32, device=self.device
            ).unsqueeze(1)

        labels: Dict[str, torch.Tensor] = {
            "ctr": column([label.ctr for label in built_labels]),
            "cvr": column([label.cvr for label in built_labels]),
            "ctcvr": column([label.ctcvr for label in built_labels]),
            "cvr_mask": column([label.cvr_mask for label in built_labels]),
            "value": column(normalized_values),
            "business_value": column([label.business_value for label in built_labels]),
            "value_mask": column([label.value_mask for label in built_labels]),
            "value_bucket": torch.tensor(
                bucket_ids, dtype=torch.long, device=self.device
            ),
            "ranking_relevance": column([label.relevance for label in built_labels]),
            "pairwise_group": torch.tensor(
                group_ids, dtype=torch.long, device=self.device
            ),
            "ltr_group": torch.tensor(group_ids, dtype=torch.long, device=self.device),
            "ltr_is_slate_sample": torch.tensor(
                [example.is_slate_sample for example in examples],
                dtype=torch.bool,
                device=self.device,
            ),
        }
        labels["gmv"] = labels["value"]
        feature_tensor = torch.tensor(features, dtype=torch.float32, device=self.device)
        if not torch.isfinite(feature_tensor).all() or any(
            not torch.isfinite(value).all()
            for value in labels.values()
            if value.is_floating_point()
        ):
            raise ValueError("training tensors contain NaN or infinity")
        return feature_tensor, labels

    def build_trimodal(
        self,
        examples: Sequence[RankingTrainingExample],
        *,
        apply_modality_dropout: bool = False,
        modality_dropout_probability: float = 0.1,
        fit_value_transform: bool = True,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        features, labels = self.build(
            examples,
            fit_value_transform=fit_value_transform,
        )
        batch_size = len(examples)

        def allocate(capacity: int, dimension: int):
            return (
                torch.zeros(batch_size, capacity, dimension, device=self.device),
                torch.zeros(batch_size, capacity, device=self.device),
                torch.zeros(batch_size, capacity, device=self.device),
                torch.zeros(batch_size, capacity, dtype=torch.bool, device=self.device),
            )

        visual, visual_starts, visual_ends, visual_mask = allocate(16, 512)
        ocr, ocr_starts, ocr_ends, ocr_mask = allocate(32, 384)
        asr, asr_starts, asr_ends, asr_mask = allocate(64, 384)

        def copy_row(
            target: torch.Tensor,
            starts_target: torch.Tensor,
            ends_target: torch.Tensor,
            mask_target: torch.Tensor,
            row: int,
            records: Sequence[tuple[Sequence[float], float, float]],
            expected_dim: int,
        ) -> None:
            for index, (embedding, start, end) in enumerate(records[: target.shape[1]]):
                if len(embedding) != expected_dim:
                    raise ValueError(
                        f"temporal embedding dimension must be {expected_dim}"
                    )
                start_value, end_value = float(start), float(end)
                if not math.isfinite(start_value) or not math.isfinite(end_value):
                    raise ValueError("temporal timestamps must be finite")
                if start_value < 0 or end_value < start_value:
                    raise ValueError("temporal timestamp span is invalid")
                target[row, index] = torch.as_tensor(
                    embedding, dtype=torch.float32, device=self.device
                )
                starts_target[row, index] = start_value
                ends_target[row, index] = end_value
                mask_target[row, index] = True

        candidate_image = torch.zeros(batch_size, 512, device=self.device)
        candidate_text = torch.zeros(batch_size, 384, device=self.device)
        candidate_two_tower = torch.zeros(batch_size, 128, device=self.device)
        candidate_presence = torch.zeros(
            batch_size, 3, dtype=torch.bool, device=self.device
        )
        for row, example in enumerate(examples):
            content = example.multimodal_content
            if content is not None:
                require_full_content_features(content, "trimodal ranking training")
                frame_records = [
                    (embedding, timestamp, timestamp)
                    for embedding, timestamp in zip(
                        content.frame_embeddings[:16],
                        content.frame_timestamps_seconds[:16],
                    )
                ]
                copy_row(
                    visual,
                    visual_starts,
                    visual_ends,
                    visual_mask,
                    row,
                    frame_records,
                    512,
                )
                ocr_records = [
                    (
                        track.get("text_embedding") or [],
                        track.get("first_seen_seconds") or 0.0,
                        track.get("last_seen_seconds")
                        if track.get("last_seen_seconds") is not None
                        else track.get("first_seen_seconds") or 0.0,
                    )
                    for track in content.ocr_tracks[:32]
                ]
                copy_row(ocr, ocr_starts, ocr_ends, ocr_mask, row, ocr_records, 384)
                asr_records = [
                    (
                        segment.get("text_embedding") or [],
                        segment.get("start_seconds") or 0.0,
                        segment.get("end_seconds")
                        if segment.get("end_seconds") is not None
                        else segment.get("start_seconds") or 0.0,
                    )
                    for segment in (
                        content.audio_features.asr_segments[:64]
                        if content.audio_features is not None
                        else []
                    )
                ]
                copy_row(asr, asr_starts, asr_ends, asr_mask, row, asr_records, 384)
            candidate = dict(example.candidate_embeddings or {})
            for index, (name, target, dimension) in enumerate(
                (
                    ("image", candidate_image, 512),
                    ("text", candidate_text, 384),
                    ("two_tower", candidate_two_tower, 128),
                )
            ):
                value = candidate.get(name)
                if value is None:
                    continue
                if len(value) != dimension:
                    raise ValueError(
                        f"candidate {name} embedding dimension must be {dimension}"
                    )
                target[row] = torch.as_tensor(
                    value, dtype=torch.float32, device=self.device
                )
                candidate_presence[row, index] = True

        if apply_modality_dropout and modality_dropout_probability > 0:
            for embeddings, starts, ends, mask in (
                (ocr, ocr_starts, ocr_ends, ocr_mask),
                (asr, asr_starts, asr_ends, asr_mask),
            ):
                dropped = torch.rand(batch_size, device=self.device) < float(
                    modality_dropout_probability
                )
                embeddings[dropped] = 0
                starts[dropped] = 0
                ends[dropped] = 0
                mask[dropped] = False

        multimodal = {
            "visual_embeddings": visual,
            "visual_starts": visual_starts,
            "visual_ends": visual_ends,
            "visual_mask": visual_mask,
            "ocr_embeddings": ocr,
            "ocr_starts": ocr_starts,
            "ocr_ends": ocr_ends,
            "ocr_mask": ocr_mask,
            "asr_embeddings": asr,
            "asr_starts": asr_starts,
            "asr_ends": asr_ends,
            "asr_mask": asr_mask,
            "candidate_image": candidate_image,
            "candidate_text": candidate_text,
            "candidate_two_tower": candidate_two_tower,
            "candidate_presence": candidate_presence,
        }
        return features, labels, multimodal
