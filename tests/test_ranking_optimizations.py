import asyncio
import enum
import hashlib
import json
import time
from collections.abc import Mapping
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from fastapi import HTTPException
from starlette.responses import Response

from video_commerce.common.cache_codec import json_dumps
from video_commerce.common.config import RankingConfig, RecommendationConfig, VectorConfig
from video_commerce.data_plane.feature_store import FeatureStore
from video_commerce.common.models import (
    CandidateProduct,
    ContentFeatures,
    ProductRecommendation,
    RecommendationRequest,
    UserFeatures,
)
from video_commerce.services.model_trainer.main import ModelTrainerService
from video_commerce.services.model_trainer import main as model_trainer_module
from video_commerce.services.recommendation import api as recommendation_api_module
from video_commerce.ml.ranking import (
    RANKING_FEATURE_SCHEMA_VERSION,
    RANKING_TRAINING_DATA_SOURCE,
    RankingModel,
)
from video_commerce.ml.ranking_history import (
    RANKING_HISTORY_CONTEXT_KEY,
    RankingHistoryConfig,
    build_ranking_history_context,
)
from video_commerce.ml.ranking_features import FeatureBundle
from video_commerce.ml.pit_training_dataset import (
    PitTrainingDatasetError,
    PitTrainingDatasetUnavailable,
)
from video_commerce.ml.ranking_training import AttributionFacts, RankingTrainingExample
from video_commerce.ml import ranking as ranking_module
from video_commerce.services.recommendation.api import (
    _BestEffortTaskQueue,
    _await_candidate_cache_race,
    _await_recommendation_cache_race,
    _bounded_hot_path_read,
    _build_cache_freshness_context,
    _build_candidate_cache_context,
    _build_displayed_item_snapshots,
    _build_impression_context_snapshot,
    _build_rejected_candidate_snapshots,
    _ranker_scores_by_product,
    _build_recommendation_cache_context,
    _catalog_serving_version_context,
    _attach_ranking_history_embeddings,
    _count_candidate_source_tokens,
    _count_ranked_source_tokens,
    _content_feature_cache_token,
    _default_user_sequence_token,
    _filter_recommendable_candidates,
    _join_or_create_recommendation_singleflight,
    _resolve_recommendation_singleflight,
    _serving_version_context,
    _refresh_serving_version_context,
    _user_feature_cache_token,
)
from video_commerce.ml.recommender import RecommendationEngine, TwoTowerRetrievalEngine
from video_commerce.ml.vector_search import VectorSearchEngine
from video_commerce.ml.slate_diversity import select_mmr_recommendations


def _hash_context(context):
    return hashlib.md5(json.dumps(context, sort_keys=True).encode()).hexdigest()[:16]


def _recommendation(product_id: str, ranking_score: float) -> ProductRecommendation:
    return ProductRecommendation(
        product_id=product_id,
        title=f"Product {product_id}",
        price=10.0,
        confidence_score=0.8,
        ranking_score=ranking_score,
    )


def test_ranking_request_body_normalizes_non_string_mapping_keys():
    body = recommendation_api_module._ranking_request_body(
        candidates=[
            CandidateProduct(product_id="p1", combined_score=0.5, source="test")
        ],
        user_features=UserFeatures(
            user_id="u1",
            demographics={1: {2: "segment"}},
        ),
        context={"nested": {3: "context"}},
        product_metadata_map={"p1": {4: "metadata"}},
        k=1,
        request_id="request-1",
    )

    payload = json.loads(body)

    assert payload["user_features"]["demographics"] == {"1": {"2": "segment"}}
    assert payload["context"]["nested"] == {"3": "context"}
    assert payload["product_metadata_map"]["p1"] == {"4": "metadata"}


def test_ranking_request_body_preserves_nested_retrieval_signals():
    from video_commerce.ml.candidate_fusion import merge_candidates_rrf

    candidate = merge_candidates_rrf(
        {
            "cf": [CandidateProduct(product_id="p1", cf_score=0.9, source="cf")],
            "trending_pool": [
                CandidateProduct(
                    product_id="p1", popularity_score=0.4, source="trending_pool"
                )
            ],
        },
        limit=500,
    )[0]
    body = recommendation_api_module._ranking_request_body(
        candidates=[candidate],
        user_features=UserFeatures(user_id="u1"),
        context={},
        product_metadata_map={"p1": {}},
        k=1,
        request_id="source-test",
    )
    payload = json.loads(body)
    encoded = payload["candidates"][0]
    restored = CandidateProduct(**encoded)
    assert restored.retrieval_signals == candidate.retrieval_signals
    assert set(encoded["retrieval_signals"]) == {"two_tower", "trending"}
    assert encoded["retrieval_signals"]["two_tower"]["source_rank"] == 1
    assert encoded["fusion_policy_version"] == candidate.fusion_policy_version


def test_ranking_request_body_rejects_mapping_key_collisions():
    with pytest.raises(ValueError, match="JSON object key collision"):
        recommendation_api_module._ranking_request_body(
            candidates=[
                CandidateProduct(product_id="p1", combined_score=0.5, source="test")
            ],
            user_features=UserFeatures(user_id="u1"),
            context={"nested": {1: "numeric", "1": "string"}},
            product_metadata_map={"p1": {}},
            k=1,
            request_id="request-1",
        )


class _StrEnumKey(str, enum.Enum):
    MEMBER = "enum-value"


def test_normalize_json_object_keys_converts_str_subclass_keys():
    raw = {
        np.str_("p1"): {_StrEnumKey.MEMBER: "metadata"},
        "nested": [{np.str_("p2"): 1}],
    }

    normalized = recommendation_api_module._normalize_json_object_keys(raw)

    assert normalized == {
        "p1": {"enum-value": "metadata"},
        "nested": [{"p2": 1}],
    }
    assert {type(key) for key in normalized} == {str}
    assert type(next(iter(normalized["p1"]))) is str
    assert type(next(iter(normalized["nested"][0]))) is str
    # orjson rejects str-subclass keys with "Dict key must be str".
    assert json.loads(json_dumps(normalized)) == normalized


def test_ranking_request_body_accepts_random_fallback_candidate_ids():
    vector_search = VectorSearchEngine(VectorConfig(embedding_dim=2))
    vector_search.product_index_map = {0: "p1", 1: "p2", 2: "p3"}
    vector_search.product_metadata = {}

    candidates = vector_search.get_random_products_sync(k=3)

    assert sorted(candidate.product_id for candidate in candidates) == [
        "p1",
        "p2",
        "p3",
    ]
    assert all(type(candidate.product_id) is str for candidate in candidates)
    body = recommendation_api_module._ranking_request_body(
        candidates=candidates,
        user_features=UserFeatures(user_id="u1"),
        context={},
        product_metadata_map={
            candidate.product_id: {"title": candidate.product_id}
            for candidate in candidates
        },
        k=3,
        request_id="random-fallback",
    )
    payload = json.loads(body)
    assert set(payload["product_metadata_map"]) == {"p1", "p2", "p3"}
    assert sorted(item["product_id"] for item in payload["candidates"]) == [
        "p1",
        "p2",
        "p3",
    ]


def test_ranking_request_body_normalizes_numpy_str_metadata_keys():
    body = recommendation_api_module._ranking_request_body(
        candidates=[
            CandidateProduct(product_id="p1", combined_score=0.5, source="random")
        ],
        user_features=UserFeatures(user_id="u1"),
        context={},
        product_metadata_map={np.str_("p1"): {"title": "Product 1"}},
        k=1,
        request_id="numpy-key",
    )

    assert json.loads(body)["product_metadata_map"] == {"p1": {"title": "Product 1"}}


def test_build_recommendations_constructs_only_top_k_in_business_score_order():
    ranking = RankingModel(RankingConfig())
    candidates = [
        (
            CandidateProduct(product_id=f"p{i}", combined_score=0.1, source="test"),
            {
                "title": f"Product {i}",
                "price": float(i),
                "category": "cat",
                "brand": "brand",
            },
        )
        for i in range(5)
    ]
    predictions = {
        "ctr": np.array([0.1, 0.2, 0.3, 0.4, 0.5]),
        "cvr": np.array([0.1, 0.2, 0.3, 0.4, 0.5]),
        "ctcvr": np.array([0.01, 0.04, 0.09, 0.16, 0.25]),
        "gmv": np.array([10, 20, 30, 40, 50]),
        "predicted_value": np.array([10, 20, 30, 40, 50]),
        "business_score": np.array([0.1, 0.8, 0.1, 0.9, 0.3]),
        "ranking_score": np.array([0.2, 0.9, 0.1, 0.8, 0.3]),
    }

    recommendations, _ = ranking.build_recommendations_from_predictions(
        candidates,
        predictions,
        k=2,
    )

    assert [item.product_id for item in recommendations] == ["p3", "p1"]
    assert [item.ranking_score for item in recommendations] == pytest.approx([0.9, 0.8])


def test_build_recommendations_uses_business_score_over_raw_ranking_score():
    ranking = RankingModel(RankingConfig())
    candidates = [
        (
            CandidateProduct(product_id=f"p{i}", combined_score=0.1, source="test"),
            {
                "title": f"Product {i}",
                "price": 10.0,
                "category": "cat",
                "brand": "brand",
            },
        )
        for i in range(3)
    ]
    predictions = {
        "ctr": np.array([0.9, 0.2, 0.8]),
        "cvr": np.array([0.9, 0.2, 0.8]),
        "ctcvr": np.array([0.81, 0.04, 0.64]),
        "gmv": np.array([5.0, 100.0, 20.0]),
        "predicted_value": np.array([5.0, 100.0, 20.0]),
        "business_score": np.array([4.05, 4.0, 12.8]),
        "ranking_score": np.array([100.0, 200.0, 1.0]),
    }

    recommendations, _ = ranking.build_recommendations_from_predictions(
        candidates,
        predictions,
        k=2,
    )

    assert [item.product_id for item in recommendations] == ["p2", "p0"]
    assert [item.ranking_score for item in recommendations] == pytest.approx(
        [12.8, 4.05]
    )


def test_mmr_diversifies_high_relevance_duplicate_cluster():
    recommendations = [
        _recommendation("p1", 1.0),
        _recommendation("p2", 0.95),
        _recommendation("p3", 0.9),
    ]
    embeddings = {
        "p1": np.array([1.0, 0.0], dtype=np.float32),
        "p2": np.array([1.0, 0.0], dtype=np.float32),
        "p3": np.array([0.0, 1.0], dtype=np.float32),
    }

    selected = select_mmr_recommendations(
        recommendations,
        k=2,
        embedding_lookup=embeddings.get,
        lambda_weight=0.5,
    )

    assert [item.product_id for item in selected] == ["p1", "p3"]


def test_mmr_lambda_one_preserves_relevance_order():
    recommendations = [
        _recommendation("p1", 1.0),
        _recommendation("p2", 0.8),
        _recommendation("p3", 0.7),
    ]
    embeddings = {
        "p1": np.array([1.0, 0.0], dtype=np.float32),
        "p2": np.array([1.0, 0.0], dtype=np.float32),
        "p3": np.array([0.0, 1.0], dtype=np.float32),
    }

    selected = select_mmr_recommendations(
        recommendations,
        k=3,
        embedding_lookup=embeddings.get,
        lambda_weight=1.0,
    )

    assert [item.product_id for item in selected] == ["p1", "p2", "p3"]


def test_displayed_item_snapshots_include_top_k_ltr_features():
    recommendations = [
        ProductRecommendation(
            product_id="p1",
            title="Product p1",
            price=19.0,
            category="Shoes",
            brand="Brand A",
            confidence_score=0.8,
            ranking_score=0.91,
        ),
        ProductRecommendation(
            product_id="p2",
            title="Product p2",
            price=29.0,
            category="Bags",
            brand="Brand B",
            confidence_score=0.7,
            ranking_score=0.72,
        ),
    ]
    candidate_by_product = {
        "p1": CandidateProduct(
            product_id="p1",
            collaborative_score=0.4,
            content_similarity_score=0.3,
            popularity_score=0.2,
            combined_score=0.65,
            source="two_tower+content",
        ),
        "p2": CandidateProduct(
            product_id="p2",
            collaborative_score=0.1,
            content_similarity_score=0.5,
            popularity_score=0.4,
            combined_score=0.55,
            source="popular",
        ),
    }

    snapshots = _build_displayed_item_snapshots(
        recommendations,
        candidate_by_product=candidate_by_product,
        product_metadata_map={},
        max_items=1,
    )

    assert len(snapshots) == 1
    assert snapshots[0]["product_id"] == "p1"
    assert snapshots[0]["position"] == 1
    assert snapshots[0]["candidate_source"] == "two_tower+content"
    assert snapshots[0]["collaborative_score"] == 0.4
    assert snapshots[0]["content_similarity_score"] == 0.3
    assert snapshots[0]["popularity_score"] == 0.2
    assert snapshots[0]["combined_score"] == 0.65
    assert snapshots[0]["ranking_score"] == 0.91
    assert snapshots[0]["confidence_score"] == 0.8
    assert snapshots[0]["feature_snapshot"]["price"] == 19.0
    assert snapshots[0]["feature_snapshot"]["category"] == "Shoes"


def test_displayed_item_snapshots_restore_cached_candidate_scores():
    snapshots = _build_displayed_item_snapshots(
        [
            {
                "product_id": "p1",
                "price": 19.0,
                "ranking_score": 0.91,
                "confidence_score": 0.8,
                "source": "two_tower",
                "candidate_scores": {
                    "collaborative_score": 0.4,
                    "combined_score": 0.65,
                },
            }
        ],
        candidate_by_product={},
        product_metadata_map={},
        max_items=1,
    )

    assert snapshots[0]["candidate_source"] == "two_tower"
    assert snapshots[0]["collaborative_score"] == 0.4
    assert snapshots[0]["combined_score"] == 0.65
    assert snapshots[0]["ranking_score"] == 0.91


def test_displayed_item_snapshot_captures_versioned_observation_bundle():
    user_features = UserFeatures(
        user_id="u1",
        total_interactions=3,
        preferred_categories=["Shoes"],
    )
    snapshots = _build_displayed_item_snapshots(
        [
            ProductRecommendation(
                product_id="p1",
                title="Shoe",
                price=19.0,
                category="Shoes",
                brand="A",
                ranking_score=0.9,
                confidence_score=0.8,
            )
        ],
        candidate_by_product={
            "p1": CandidateProduct(
                product_id="p1", combined_score=0.7, source="two_tower"
            )
        },
        product_metadata_map={"p1": {"price": 19.0, "stock": 5}},
        max_items=1,
        user_id="u1",
        user_features=user_features,
        observation_context={"surface": "home"},
        as_of_ts=100.0,
    )

    item = snapshots[0]
    assert item["as_of_ts"] == 100.0
    assert item["feature_definition_version"] == "ranking_ltr_v1"
    assert item["feature_bundle_hash"]
    assert item["feature_snapshot"]["stock"] == 5
    assert item["item_snapshot_complete"] is True


def test_impression_context_snapshot_excludes_realtime_window_features():
    snapshot = _build_impression_context_snapshot(
        {
            "session_id": "session-1",
            "surface": "recommendations",
            "device": "web",
            "_realtime_window_features": {"p1": {"clicks": 12}},
            "unbounded": {"nested": "value"},
        },
        content_id="content-1",
    )

    assert snapshot == {
        "session_id": "session-1",
        "surface": "recommendations",
        "device": "web",
        "content_id": "content-1",
    }


def test_mmr_missing_embeddings_do_not_remove_products():
    recommendations = [
        _recommendation("p1", 1.0),
        _recommendation("p2", 0.9),
        _recommendation("p3", 0.8),
    ]
    embeddings = {"p1": np.array([1.0, 0.0], dtype=np.float32)}

    selected = select_mmr_recommendations(
        recommendations,
        k=3,
        embedding_lookup=embeddings.get,
        lambda_weight=0.5,
    )

    assert [item.product_id for item in selected] == ["p1", "p2", "p3"]


def test_prepare_request_matrix_reuses_static_product_features_without_changing_values(
    monkeypatch,
):
    fixed_now = 1_700_000_000.0
    monkeypatch.setattr(ranking_module.time, "time", lambda: fixed_now)

    ranking = RankingModel(RankingConfig(product_feature_cache_size=10))
    user_features = UserFeatures(
        user_id="u1",
        total_interactions=12,
        avg_session_length=120.0,
        preferred_categories=["cat"],
        last_active=fixed_now - 60,
    )
    context = {"device": "mobile", "session_position": 3, "time_on_page": 42}
    metadata = {
        "price": 25.0,
        "rating": 4.0,
        "num_reviews": 8,
        "in_stock": True,
        "created_at": fixed_now - 86400,
        "tags": ["a", "b"],
        "brand": "brand",
    }
    candidate = CandidateProduct(
        product_id="p1",
        collaborative_score=0.2,
        content_similarity_score=0.3,
        popularity_score=0.4,
        combined_score=0.5,
        source="test",
    )

    matrix, valid_candidates, _ = ranking.prepare_request_matrix(
        [candidate, candidate],
        user_features,
        context,
        product_metadata_map={"p1": metadata},
    )
    expected = ranking.feature_extractor.create_ranking_features(
        user_features,
        metadata,
        context,
        candidate,
    )

    assert len(valid_candidates) == 2
    assert len(ranking._product_feature_cache) == 1
    np.testing.assert_allclose(matrix[0], expected)
    np.testing.assert_allclose(matrix[1], expected)


def test_realtime_window_features_are_optional_and_zero_filled():
    base = RankingModel(RankingConfig())
    enabled = RankingModel(RankingConfig(realtime_window_features_enabled=True))
    assert base.feature_extractor.total_feature_dim == 28
    assert (
        enabled.feature_extractor.total_feature_dim
        > base.feature_extractor.total_feature_dim
    )

    user_features = UserFeatures(
        user_id="u1", total_interactions=1, last_active=time.time()
    )
    candidate = CandidateProduct(product_id="p1", combined_score=0.5, source="test")
    metadata = {"category": "cat", "brand": "brand", "price": 10.0}

    matrix, _, _ = enabled.prepare_request_matrix(
        [candidate],
        user_features,
        {},
        product_metadata_map={"p1": metadata},
    )

    assert matrix.shape[1] == enabled.feature_extractor.total_feature_dim
    np.testing.assert_allclose(
        matrix[0, -enabled.feature_extractor.realtime_window_feature_dim :],
        np.zeros(
            enabled.feature_extractor.realtime_window_feature_dim, dtype=np.float32
        ),
    )


def test_history_builder_separates_actions_and_applies_last_n_scale_and_coverage():
    now = 10 * 86400.0
    sequence = [
        {"product_id": "old_click", "action": "click", "occurred_at": now - 9 * 86400},
        {
            "product_id": "missing_click",
            "action": "click",
            "occurred_at": now - 4 * 86400,
        },
        {"product_id": "p_click", "action": "click", "occurred_at": now - 3 * 86400},
        {
            "product_id": "p_cart",
            "action": "add_to_cart",
            "occurred_at": now - 2 * 86400,
        },
        {
            "product_id": "p_purchase_1",
            "action": "purchase",
            "occurred_at": now - 2 * 86400,
        },
        {
            "product_id": "p_purchase_2",
            "action": "purchase",
            "occurred_at": now - 1 * 86400,
        },
    ]
    embeddings = {
        "old_click": np.array([9.0, 9.0], dtype=np.float32),
        "p_click": np.array([0.0, 1.0], dtype=np.float32),
        "p_cart": np.array([1.0, 1.0], dtype=np.float32),
        "p_purchase_1": np.array([2.0, 0.0], dtype=np.float32),
        "p_purchase_2": np.array([0.0, 2.0], dtype=np.float32),
    }
    context = build_ranking_history_context(
        sequence,
        embeddings,
        config=RankingHistoryConfig(
            embedding_dim=2,
            click_last_n=2,
            cart_last_n=1,
            purchase_last_n=2,
            purchase_scale=1.75,
        ),
        candidate_product_ids=["p_purchase_1"],
        current_time=now,
        two_tower_model_version="two-tower-test",
    )

    assert context["two_tower_model_version"] == "two-tower-test"
    assert context["actions"]["click"]["count"] == 2
    assert context["actions"]["click"]["covered_count"] == 1
    assert context["actions"]["click"]["coverage_ratio"] == 0.5
    np.testing.assert_allclose(
        context["actions"]["click"]["vector"],
        np.array([0.0, 1.0], dtype=np.float32),
    )
    np.testing.assert_allclose(
        context["actions"]["cart"]["vector"],
        np.array([1.25, 1.25], dtype=np.float32),
    )
    np.testing.assert_allclose(
        context["actions"]["purchase"]["vector"],
        np.array([1.75, 1.75], dtype=np.float32),
    )
    assert context["actions"]["purchase"]["recency_days_capped"] == 1.0
    assert context["candidate_similarities"]["p_purchase_1"]["purchase"] == 3.5


def test_history_builder_zero_fallback_when_embeddings_are_missing():
    context = build_ranking_history_context(
        [{"product_id": "missing", "action": "purchase", "occurred_at": 100.0}],
        {},
        config=RankingHistoryConfig(embedding_dim=2, purchase_last_n=1),
        candidate_product_ids=["missing"],
        current_time=100.0,
    )

    np.testing.assert_allclose(
        context["actions"]["purchase"]["vector"],
        np.zeros(2, dtype=np.float32),
    )
    assert context["actions"]["purchase"]["count"] == 1
    assert context["actions"]["purchase"]["coverage_ratio"] == 0.0
    assert context["actions"]["purchase"]["has_signal"] == 0.0
    assert context["candidate_similarities"]["missing"]["purchase"] == 0.0


def test_history_features_add_expected_v2_dimensions_without_realtime_shift():
    base = RankingModel(RankingConfig())
    history_enabled = RankingModel(RankingConfig(history_embeddings_enabled=True))
    both_enabled = RankingModel(
        RankingConfig(
            history_embeddings_enabled=True,
            realtime_window_features_enabled=True,
        )
    )

    assert base.feature_extractor.total_feature_dim == 28
    assert history_enabled.feature_extractor.history_embedding_feature_dim == 399
    assert history_enabled.feature_extractor.total_feature_dim == 28 + 399
    assert (
        both_enabled.feature_extractor.total_feature_dim
        == 28 + 399 + both_enabled.feature_extractor.realtime_window_feature_dim
    )


def test_history_feature_vector_uses_candidate_specific_similarity_by_product_id():
    ranking = RankingModel(
        RankingConfig(
            history_embeddings_enabled=True,
            history_embedding_dim=2,
            history_click_last_n=1,
            history_cart_last_n=0,
            history_purchase_last_n=0,
        )
    )
    context = build_ranking_history_context(
        [{"product_id": "hist", "action": "click", "occurred_at": 10.0}],
        {
            "hist": np.array([1.0, 1.0], dtype=np.float32),
            "p1": np.array([1.0, 0.0], dtype=np.float32),
            "p2": np.array([0.0, 2.0], dtype=np.float32),
        },
        config=RankingHistoryConfig(
            embedding_dim=2,
            click_last_n=1,
            cart_last_n=0,
            purchase_last_n=0,
        ),
        candidate_product_ids=["p1", "p2"],
        current_time=10.0,
    )

    p1_features = ranking.feature_extractor.extract_history_embedding_features(
        {RANKING_HISTORY_CONTEXT_KEY: context},
        CandidateProduct(product_id="p1", combined_score=0.1, source="test"),
    )
    p2_features = ranking.feature_extractor.extract_history_embedding_features(
        {RANKING_HISTORY_CONTEXT_KEY: context},
        CandidateProduct(product_id="p2", combined_score=0.1, source="test"),
    )

    click_similarity_index = ranking.config.history_embedding_dim + 4
    assert p1_features[click_similarity_index] == 1.0
    assert p2_features[click_similarity_index] == 2.0


def test_realtime_window_features_populate_ranking_vector():
    ranking = RankingModel(RankingConfig(realtime_window_features_enabled=True))
    user_features = UserFeatures(
        user_id="u1", total_interactions=1, last_active=time.time()
    )
    candidate = CandidateProduct(product_id="p1", combined_score=0.5, source="test")
    metadata = {"category": "cat", "brand": "brand", "price": 10.0}
    context = {
        "_realtime_window_features": {
            "user:u1": {
                "5m": {
                    "views": 10,
                    "clicks": 2,
                    "add_to_cart": 1,
                    "purchases": 1,
                    "click_through_rate": 0.2,
                    "conversion_rate": 0.5,
                }
            },
            "product:p1": {
                "5m": {
                    "views": 20,
                    "clicks": 5,
                    "add_to_cart": 2,
                    "purchases": 1,
                    "click_through_rate": 0.25,
                    "conversion_rate": 0.2,
                }
            },
        }
    }

    matrix, _, _ = ranking.prepare_request_matrix(
        [candidate],
        user_features,
        context,
        product_metadata_map={"p1": metadata},
    )

    tail = matrix[0, -ranking.feature_extractor.realtime_window_feature_dim :]
    assert tail[0] == pytest.approx(0.01)
    assert tail[1] == pytest.approx(0.002)
    product_offset = len(ranking.feature_extractor.WINDOW_FEATURE_NAMES) * len(
        ranking.feature_extractor.WINDOW_FEATURE_METRICS
    )
    assert tail[product_offset] == pytest.approx(0.02)


def test_prepare_batch_matrix_matches_request_matrix_rows(monkeypatch):
    fixed_now = 1_700_000_000.0
    monkeypatch.setattr(ranking_module.time, "time", lambda: fixed_now)

    ranking = RankingModel(RankingConfig(product_feature_cache_size=10))
    user_features_one = UserFeatures(
        user_id="u1",
        total_interactions=12,
        avg_session_length=120.0,
        preferred_categories=["cat"],
        last_active=fixed_now - 60,
    )
    user_features_two = UserFeatures(
        user_id="u2",
        total_interactions=3,
        avg_session_length=40.0,
        preferred_categories=["other"],
        last_active=fixed_now - 3600,
    )
    context_one = {"device": "mobile", "session_position": 3, "time_on_page": 42}
    context_two = {"device": "desktop", "session_position": 1, "time_on_page": 7}
    candidates_one = [
        CandidateProduct(product_id="p1", combined_score=0.5, source="test"),
        CandidateProduct(product_id="p2", combined_score=0.4, source="test"),
    ]
    candidates_two = [
        CandidateProduct(product_id="p3", combined_score=0.3, source="test")
    ]
    metadata = {
        "p1": {"price": 25.0, "category": "cat", "brand": "brand"},
        "p2": {"price": 35.0, "category": "cat", "brand": "brand"},
        "p3": {"price": 45.0, "category": "other", "brand": "other"},
    }

    matrix_one, _, _ = ranking.prepare_request_matrix(
        candidates_one,
        user_features_one,
        context_one,
        product_metadata_map=metadata,
    )
    matrix_two, _, _ = ranking.prepare_request_matrix(
        candidates_two,
        user_features_two,
        context_two,
        product_metadata_map=metadata,
    )
    batch_matrix, prepared, _ = ranking.prepare_batch_matrix(
        [
            {
                "index": 0,
                "candidates": candidates_one,
                "user_features": user_features_one,
                "context": context_one,
                "product_metadata_map": metadata,
                "k": 2,
            },
            {
                "index": 1,
                "candidates": candidates_two,
                "user_features": user_features_two,
                "context": context_two,
                "product_metadata_map": metadata,
                "k": 1,
            },
        ]
    )

    assert [item["row_start"] for item in prepared] == [0, 2]
    assert [item["row_end"] for item in prepared] == [2, 3]
    np.testing.assert_allclose(batch_matrix[:2], matrix_one)
    np.testing.assert_allclose(batch_matrix[2:], matrix_two)


def test_missing_metadata_fallback_reuses_product_feature_cache(monkeypatch):
    current_time = 1_700_000_000.0
    monkeypatch.setattr(ranking_module.time, "time", lambda: current_time)

    ranking = RankingModel(RankingConfig(product_feature_cache_size=10))
    user_features = UserFeatures(user_id="u1", last_active=current_time)
    context = {"device": "mobile", "session_position": 1, "time_on_page": 0}
    candidate = CandidateProduct(
        product_id="missing-metadata",
        collaborative_score=0.2,
        content_similarity_score=0.3,
        popularity_score=0.4,
        combined_score=0.5,
        source="test",
    )

    matrix_one, _, _ = ranking.prepare_request_matrix(
        [candidate],
        user_features,
        context,
        product_metadata_map={},
    )
    current_time += 60
    matrix_two, _, _ = ranking.prepare_request_matrix(
        [candidate],
        user_features,
        context,
        product_metadata_map={},
    )

    product_age_index = ranking.feature_extractor.user_feature_dim + 4
    assert len(ranking._product_feature_cache) == 1
    assert matrix_one[0, product_age_index] == pytest.approx(0.0)
    assert matrix_two[0, product_age_index] == pytest.approx(0.0)


def test_sasrec_candidate_keeps_existing_ranking_feature_dimension():
    ranking = RankingModel(RankingConfig())
    candidate = CandidateProduct(
        product_id="seq",
        collaborative_score=0.8,
        combined_score=0.32,
        source="sasrec",
    )

    candidate_features = ranking.feature_extractor.extract_candidate_features(candidate)

    assert ranking.feature_extractor.candidate_feature_dim == 4
    assert ranking.feature_extractor.total_feature_dim == 28
    assert candidate_features.shape == (4,)
    assert candidate_features.tolist() == [0.8, 0.0, 0.0, 0.32]


def test_pit_candidate_scores_reach_ranking_feature_vector():
    ranking = RankingModel(RankingConfig())

    candidate = ranking._training_candidate(
        {
            "product_id": "p1",
            "candidate_scores": {
                "collaborative_score": 0.8,
                "content_similarity_score": 0.7,
                "popularity_score": 0.6,
                "combined_score": 0.5,
            },
        }
    )

    assert ranking.feature_extractor.extract_candidate_features(candidate).tolist() == [
        0.8,
        0.7,
        0.6,
        0.5,
    ]


def test_pit_rows_keep_impression_grouping_and_never_need_wall_clock(monkeypatch):
    ranking = RankingModel(RankingConfig())
    sample = {
        "user_id": "u1",
        "impression_id": "imp-1",
        "as_of_ts": 3_600.0,
        "context": {},
    }
    monkeypatch.setattr(
        ranking_module.time, "time", lambda: (_ for _ in ()).throw(AssertionError)
    )

    assert ranking._training_pairwise_group_key(sample) == "impression:imp-1"
    sample.pop("impression_id")
    assert ranking._training_pairwise_group_key(sample) == "user_time:u1:2"


def test_ranking_brand_feature_uses_stable_hash_bucket():
    ranking = RankingModel(RankingConfig())
    metadata = {
        "price": 25.0,
        "rating": 4.0,
        "num_reviews": 8,
        "in_stock": True,
        "created_at": time.time(),
        "tags": ["a"],
        "brand": "Acme",
    }
    expected_bucket = (
        int.from_bytes(
            hashlib.sha256(b"Acme").digest()[:8], byteorder="big", signed=False
        )
        % 100
    ) / 100

    dynamic_features = ranking.feature_extractor.extract_product_features(metadata)
    static_features, _ = ranking.feature_extractor.extract_static_product_features(
        metadata
    )

    np.testing.assert_allclose(dynamic_features[7], expected_bucket, rtol=1e-6)
    np.testing.assert_allclose(static_features[7], expected_bucket, rtol=1e-6)


def test_candidate_cache_schema_round_trips_merged_sasrec_source():
    candidate = CandidateProduct(
        product_id="seq",
        collaborative_score=0.9,
        combined_score=0.36,
        source="cf+sasrec",
    )

    restored = CandidateProduct(**candidate.dict())

    assert restored.source == "cf+sasrec"
    assert restored.collaborative_score == 0.9


def test_source_count_helpers_track_ranked_sasrec_coverage():
    candidates = [
        CandidateProduct(product_id="seq", source="cf+sasrec", collaborative_score=0.9),
        CandidateProduct(
            product_id="trend", source="trending_pool", popularity_score=0.5
        ),
    ]
    ranked = [
        ProductRecommendation(
            product_id="seq",
            title="Sequential product",
            price=10.0,
            confidence_score=0.8,
            ranking_score=0.7,
        )
    ]

    assert _count_candidate_source_tokens(candidates) == {
        "cf": 1,
        "sasrec": 1,
        "trending_pool": 1,
    }
    assert _count_ranked_source_tokens(
        ranked,
        {candidate.product_id: candidate.source for candidate in candidates},
    ) == {"cf": 1, "sasrec": 1}


def test_rejected_candidate_snapshots_are_capped_and_exclude_returned_top_k():
    candidates = [
        CandidateProduct(product_id="shown", source="two_tower", combined_score=0.9),
        CandidateProduct(product_id="reject-1", source="content", combined_score=0.7),
        CandidateProduct(product_id="reject-2", source="popular", combined_score=0.5),
    ]
    recommendations = [
        ProductRecommendation(
            product_id="shown",
            title="Shown",
            price=10.0,
            confidence_score=0.9,
            ranking_score=0.8,
        )
    ]
    metadata = {
        "reject-1": {"price": 12.0, "category": "Shoes", "brand": "A"},
        "reject-2": {"price": 13.0, "category": "Bags", "brand": "B"},
    }

    snapshots = _build_rejected_candidate_snapshots(
        candidates,
        recommendations,
        product_metadata_map=metadata,
        max_items=1,
    )

    assert len(snapshots) == 1
    assert snapshots[0]["product_id"] == "reject-1"
    assert snapshots[0]["candidate_source"] == "content"
    assert snapshots[0]["position"] == 2
    assert snapshots[0]["scores"]["combined_score"] == 0.7
    assert snapshots[0]["feature_snapshot"]["price"] == 12.0


def test_rejected_candidate_snapshots_reuse_rerank_pool_ranker_scores():
    candidates = [
        CandidateProduct(product_id="shown", source="two_tower", combined_score=0.9),
        CandidateProduct(product_id="pool-miss", source="content", combined_score=0.7),
        CandidateProduct(product_id="unranked", source="popular", combined_score=0.5),
    ]

    def recommendation(product_id, raw_score):
        return ProductRecommendation(
            product_id=product_id,
            title=product_id,
            price=10.0,
            confidence_score=0.5,
            ranking_score=0.5,
            raw_ranking_score=raw_score,
        )

    # The ranker returned an MMR pool of three; MMR kept only "shown".
    rerank_pool = [
        recommendation("shown", 2.5),
        recommendation("pool-miss", -0.75),
        recommendation("no-score", None),
    ]
    pool_scores = _ranker_scores_by_product(rerank_pool)

    snapshots = _build_rejected_candidate_snapshots(
        candidates,
        rerank_pool[:1],
        product_metadata_map={},
        max_items=5,
        ranker_scores_by_product=pool_scores,
    )

    assert pool_scores == {"shown": 2.5, "pool-miss": -0.75}
    by_product = {item["product_id"]: item["scores"] for item in snapshots}
    assert set(by_product) == {"pool-miss", "unranked"}
    assert by_product["pool-miss"]["raw_ranking_score"] == -0.75
    assert by_product["pool-miss"]["ranker_scored"] is True
    assert "raw_ranking_score" not in by_product["unranked"]
    assert by_product["unranked"]["ranker_scored"] is False


@pytest.mark.asyncio
async def test_two_tower_model_update_passes_external_training_negatives():
    class Store:
        async def get_training_interactions(self, limit=50000):
            return [
                {"user_id": "u1", "product_id": "p1", "action": "click"},
                {"user_id": "u1", "product_id": "p2", "action": "click"},
            ]

        async def get_two_tower_training_impression_negatives(self, limit=50000):
            return [
                {
                    "user_id": "u1",
                    "product_id": "p3",
                    "source": "impression_no_click",
                    "weight": 0.25,
                    "exposed": True,
                    "rank_position": 3,
                }
            ]

    class FeatureStore:
        async def get_all_user_features_map(self):
            return {"u1": {"total_interactions": 2}}

    class CFEngine:
        is_trained = False
        model_version = None
        last_training_time = 0

        def __init__(self):
            self.received = None

        async def train_model(
            self,
            interactions,
            *,
            user_features_map=None,
            external_negatives=None,
        ):
            self.received = {
                "interactions": interactions,
                "user_features_map": user_features_map,
                "external_negatives": external_negatives,
            }

    class Trending:
        async def update_trending_scores(self, interactions):
            return None

    engine = object.__new__(RecommendationEngine)
    engine.config = RecommendationConfig(enable_sasrec=False)
    engine.artifact_manager = SimpleNamespace(system_store=Store())
    engine.feature_store = FeatureStore()
    engine.cf_engine = CFEngine()
    engine.trending_engine = Trending()
    engine.last_model_update = 0

    async def noop():
        return None

    engine._update_sasrec_from_sequences = noop
    engine._update_swing_itemcf_from_sequences = noop
    engine._update_content_cluster_artifacts = noop
    engine.refresh_serving_pools = noop

    await engine._update_models_from_interactions()

    assert engine.cf_engine.received["external_negatives"] == [
        {
            "user_id": "u1",
            "product_id": "p3",
            "source": "impression_no_click",
            "weight": 0.25,
            "exposed": True,
            "rank_position": 3,
        }
    ]


def test_prepare_training_data_uses_online_equivalent_feature_extractor(monkeypatch):
    fixed_now = 1_700_000_000.0
    monkeypatch.setattr(ranking_module.time, "time", lambda: fixed_now)
    ranking = RankingModel(RankingConfig())
    user_features = UserFeatures(
        user_id="u1",
        total_interactions=12,
        avg_session_length=180.0,
        preferred_categories=["cat"],
        last_active=fixed_now - 30,
    )
    product_metadata = {
        "price": 42.0,
        "rating": 4.5,
        "num_reviews": 15,
        "in_stock": True,
        "created_at": fixed_now - 86400,
        "tags": ["video"],
        "brand": "brand",
        "category": "cat",
    }
    sample = {
        "user_id": "u1",
        "product_id": "p1",
        "action": "click",
        "event_time": fixed_now,
        "context": {"device": "mobile", "session_position": 2, "time_on_page": 30},
        "collaborative_score": 0.2,
        "content_similarity_score": 0.3,
        "popularity_score": 0.4,
        "combined_score": 0.5,
        "source": "cf",
    }

    features, labels = ranking._prepare_training_data(
        [sample],
        user_features_map={"u1": user_features.dict()},
        product_metadata_map={"p1": product_metadata},
    )
    expected = ranking.feature_extractor.create_ranking_features(
        user_features,
        product_metadata,
        sample["context"],
        CandidateProduct(
            product_id="p1",
            collaborative_score=0.2,
            content_similarity_score=0.3,
            popularity_score=0.4,
            combined_score=0.5,
            source="cf",
        ),
    )

    np.testing.assert_allclose(features.cpu().numpy()[0], expected)
    assert labels["ctr"].item() == 1.0
    assert labels["cvr"].item() == 0.0


def test_prepare_training_data_does_not_use_random_vectors(monkeypatch):
    def fail_random(*args, **kwargs):
        raise AssertionError("random feature generation should not be used")

    monkeypatch.setattr(ranking_module.np.random, "normal", fail_random)
    ranking = RankingModel(RankingConfig())

    features, labels = ranking._prepare_training_data(
        [
            {
                "user_id": "u1",
                "product_id": "p1",
                "action": "view",
                "context": {},
            }
        ],
        user_features_map={},
        product_metadata_map={"p1": {"price": 10.0}},
    )

    assert features.shape == (1, ranking.feature_extractor.total_feature_dim)
    assert labels["ctr"].item() == 0.0


def test_prepare_training_data_labels_funnel_masks_and_business_value_sources():
    ranking = RankingModel(
        RankingConfig(
            value_min_bucket_purchases=1,
            value_clip_quantile=1.0,
            ctcvr_weight=0.0,
        )
    )
    samples = [
        {"user_id": "u1", "product_id": "p1", "action": "view", "context": {}},
        {"user_id": "u1", "product_id": "p2", "action": "click", "context": {}},
        {"user_id": "u1", "product_id": "p3", "action": "add_to_cart", "context": {}},
        {
            "user_id": "u1",
            "product_id": "p4",
            "action": "purchase",
            "context": {"purchase_value": 99.0, "profit": 35.0},
        },
        {"user_id": "u1", "product_id": "p5", "action": "purchase", "context": {}},
    ]

    _, labels = ranking._prepare_training_data(
        samples,
        product_metadata_map={
            "p1": {"price": 25.0, "category": "cat"},
            "p2": {"price": 75.0, "category": "cat"},
            "p3": {"price": 250.0, "category": "cat"},
            "p4": {"price": 99.0, "category": "cat"},
            "p5": {"price": 25.0, "category": "cat"},
        },
    )

    assert labels["ctr"].squeeze(1).tolist() == [0.0, 1.0, 1.0, 1.0, 1.0]
    assert labels["cvr"].squeeze(1).tolist() == [0.0, 0.0, 0.0, 1.0, 1.0]
    assert labels["ctcvr"].squeeze(1).tolist() == [0.0, 0.0, 0.0, 1.0, 1.0]
    assert labels["cvr_mask"].squeeze(1).tolist() == [0.0, 1.0, 1.0, 1.0, 1.0]
    assert labels["value_mask"].squeeze(1).tolist() == [0.0, 0.0, 0.0, 1.0, 1.0]
    assert labels["business_value"].squeeze(1).tolist() == [0.0, 0.0, 0.0, 35.0, 25.0]
    assert set(labels["value_bucket"].detach().cpu().tolist()) == {0, 1, 2}
    assert labels["value"].shape == labels["business_value"].shape


def test_compute_loss_masks_unclicked_cvr_and_non_purchase_value_rows():
    ranking = RankingModel(
        RankingConfig(
            value_min_bucket_purchases=1,
            value_clip_quantile=1.0,
            ctcvr_weight=0.0,
        )
    )
    predictions = {
        "ctr": torch.tensor([[0.5], [0.5]], dtype=torch.float32),
        "cvr": torch.tensor([[0.99], [0.20]], dtype=torch.float32),
        "ctcvr": torch.tensor([[0.495], [0.10]], dtype=torch.float32),
        "gmv": torch.tensor([[999.0], [999.0]], dtype=torch.float32),
        "ranking_score": torch.zeros((2, 1), dtype=torch.float32),
    }
    labels = {
        "ctr": torch.tensor([[0.0], [1.0]], dtype=torch.float32),
        "cvr": torch.tensor([[0.0], [0.0]], dtype=torch.float32),
        "cvr_mask": torch.tensor([[0.0], [1.0]], dtype=torch.float32),
        "ctcvr": torch.tensor([[0.0], [0.0]], dtype=torch.float32),
        "value": torch.tensor([[0.0], [0.0]], dtype=torch.float32),
        "value_mask": torch.tensor([[0.0], [0.0]], dtype=torch.float32),
    }

    masked_loss = ranking._compute_loss(predictions, labels)

    predictions["cvr"][0, 0] = 0.01
    predictions["ctcvr"][0, 0] = 0.005
    predictions["gmv"][0, 0] = -999.0
    predictions["gmv"][1, 0] = -999.0
    changed_masked_out_values_loss = ranking._compute_loss(predictions, labels)

    assert changed_masked_out_values_loss.item() == pytest.approx(masked_loss.item())


@pytest.mark.asyncio
async def test_ranking_checkpoint_persists_business_objective_metadata(tmp_path):
    ranking = RankingModel(
        RankingConfig(
            hidden_dims=[8],
            value_min_bucket_purchases=1,
            value_clip_quantile=1.0,
        )
    )
    await ranking.load_model()
    ranking.is_trained = True
    ranking._fit_value_transform(
        [
            {"business_value": 10.0, "value_bucket": 0},
            {"business_value": 20.0, "value_bucket": 0},
        ]
    )
    checkpoint_path = tmp_path / "ranking.pt"

    await ranking.save_model(str(checkpoint_path))
    checkpoint = torch.load(checkpoint_path, map_location="cpu")

    assert checkpoint["config"]["ranking_objective_version"] == "business_v1"
    assert checkpoint["config"]["feature_definition_version"] == "ranking_ltr_v1"
    assert (
        checkpoint["config"]["label_definition_version"]
        == "ranking_labels_v2_gross_revenue"
    )
    assert (
        checkpoint["config"]["feature_assembler_version"]
        == "ranking_feature_assembler_v1"
    )
    assert checkpoint["config"]["value_transform_stats"]["global"][
        "clip"
    ] == pytest.approx(20.0)


def test_training_history_context_uses_only_prior_user_events():
    ranking = RankingModel(
        RankingConfig(
            history_embeddings_enabled=True,
            history_embedding_dim=2,
            history_click_last_n=10,
            history_cart_last_n=0,
            history_purchase_last_n=0,
        )
    )
    samples = [
        {
            "user_id": "u1",
            "product_id": "p1",
            "action": "click",
            "occurred_at": 1.0,
            "context": {},
        },
        {
            "user_id": "u1",
            "product_id": "p2",
            "action": "click",
            "occurred_at": 2.0,
            "context": {},
        },
    ]

    features, _ = ranking._prepare_training_data(
        samples,
        item_embedding_map={
            "p1": np.array([1.0, 0.0], dtype=np.float32),
            "p2": np.array([0.0, 1.0], dtype=np.float32),
        },
    )
    history_start = (
        ranking.feature_extractor.user_feature_dim
        + ranking.feature_extractor.product_feature_dim
        + ranking.feature_extractor.context_feature_dim
        + ranking.feature_extractor.candidate_feature_dim
    )

    np.testing.assert_allclose(
        features[0, history_start : history_start + 2].numpy(),
        np.zeros(2, dtype=np.float32),
    )
    np.testing.assert_allclose(
        features[1, history_start : history_start + 2].numpy(),
        np.array([1.0, 0.0], dtype=np.float32),
    )


def test_training_history_context_excludes_same_timestamp_events():
    ranking = RankingModel(
        RankingConfig(
            history_embeddings_enabled=True,
            history_embedding_dim=2,
            history_click_last_n=10,
            history_cart_last_n=0,
            history_purchase_last_n=0,
        )
    )
    samples = [
        {
            "user_id": "u1",
            "product_id": "p1",
            "action": "click",
            "occurred_at": 10.0,
            "context": {},
        },
        {
            "user_id": "u1",
            "product_id": "p2",
            "action": "click",
            "occurred_at": 10.0,
            "context": {},
        },
        {
            "user_id": "u1",
            "product_id": "p3",
            "action": "click",
            "occurred_at": 11.0,
            "context": {},
        },
    ]

    features, _ = ranking._prepare_training_data(
        samples,
        item_embedding_map={
            "p1": np.array([1.0, 0.0], dtype=np.float32),
            "p2": np.array([0.0, 1.0], dtype=np.float32),
            "p3": np.array([1.0, 1.0], dtype=np.float32),
        },
    )
    history_start = (
        ranking.feature_extractor.user_feature_dim
        + ranking.feature_extractor.product_feature_dim
        + ranking.feature_extractor.context_feature_dim
        + ranking.feature_extractor.candidate_feature_dim
    )

    np.testing.assert_allclose(
        features[0, history_start : history_start + 2].numpy(),
        np.zeros(2, dtype=np.float32),
    )
    np.testing.assert_allclose(
        features[1, history_start : history_start + 2].numpy(),
        np.zeros(2, dtype=np.float32),
    )
    np.testing.assert_allclose(
        features[2, history_start : history_start + 2].numpy(),
        np.array([0.5, 0.5], dtype=np.float32),
    )


class FakeTrainerFeatureStore:
    async def get_all_user_features_map(self):
        return {"u1": {"user_id": "u1", "total_interactions": 7}}


class FakeTrainerSystemStore:
    def __init__(self, *, impression_samples=None, event_samples=None):
        self.impression_samples = impression_samples
        self.event_samples = event_samples
        self.pit_training_renewals = 0

    async def get_training_interactions(self, limit=50000):
        if self.event_samples is not None:
            return self.event_samples
        return [
            {
                "user_id": "u1",
                "product_id": "p1",
                "action": "click",
                "as_of_ts": 100.0,
                "context": {},
            }
        ]

    async def get_ltr_training_impressions(self, *, limit=50000, lookback_days=30):
        return self.impression_samples or []

    async def claim_pit_training_run(self, **_kwargs):
        return {"claimed": True, "status": "running"}

    async def complete_pit_training_run(self, **result):
        self.completed_pit_training = result

    async def renew_pit_training_lease(self, **_result):
        self.pit_training_renewals += 1

    async def fail_pit_training_run(self, **result):
        self.failed_pit_training = result


class FakeTrainerRankingModel:
    def __init__(self):
        self.is_trained = True
        self.loaded_model_path = "/tmp/ranking.pt"
        self.model_version = "ranking-test"
        self.last_training_time = 123.0
        self.feature_schema_version = RANKING_FEATURE_SCHEMA_VERSION
        self.training_data_source = RANKING_TRAINING_DATA_SOURCE
        self.received = None

    async def train_model(
        self,
        training_data,
        *,
        training_sample_source=None,
        cancellation_event=None,
    ):
        self.received = {
            "training_data": training_data,
            "training_sample_source": training_sample_source,
        }
        return True

    async def save_model(self, model_path):
        self.loaded_model_path = model_path


class FakeTrainerLegacyAdapter:
    async def build(self, rows, *, training_sample_source):
        examples = []
        for index, row in enumerate(rows):
            context = dict(row.get("context") or {})
            impression_id = context.get("impression_id") or f"legacy-{index}"
            examples.append(
                RankingTrainingExample(
                    observation_id=f"legacy:{index}",
                    impression_id=impression_id,
                    bundle=FeatureBundle(
                        as_of_ts=float(row.get("as_of_ts") or 100.0),
                        feature_definition_version="ranking_ltr_v1",
                        user_features=UserFeatures(
                            user_id=row.get("user_id", "u1"), total_interactions=7
                        ),
                        product_metadata={"price": 12.0},
                        context=context,
                        candidate=CandidateProduct(
                            product_id=row["product_id"],
                            combined_score=0.0,
                            source="legacy_test",
                        ),
                    ),
                    attribution=AttributionFacts(
                        "click" if row.get("action") == "click" else "view",
                        row.get("action") == "click",
                        False,
                    ),
                    is_slate_sample=bool(context.get("impression_id")),
                )
            )
        return examples


class FakeTrainerArtifactManager:
    def __init__(self):
        self.payload = None

    async def persist_ranking_checkpoint(
        self,
        *,
        local_path,
        model_version,
        payload=None,
        candidate_sidecar_path=None,
    ):
        self.payload = payload
        return SimpleNamespace(model_version=model_version)

    async def persist_ranking_shadow_checkpoint(
        self,
        *,
        local_path,
        model_version,
        payload=None,
        candidate_sidecar_path=None,
    ):
        self.shadow_payload = payload
        return SimpleNamespace(model_version=model_version)


class FakeTrainerObservability:
    def __init__(self):
        self.runs = []

    def record_training_run(self, trigger, status, duration):
        self.runs.append((trigger, status, duration))


@pytest.mark.asyncio
async def test_model_trainer_passes_real_feature_context_and_checkpoint_metadata():
    service = object.__new__(ModelTrainerService)
    service.config = SimpleNamespace(
        ranking_config=SimpleNamespace(
            enable_periodic_training=True, training_min_samples=1
        ),
        model_config=SimpleNamespace(ranking_model_path="/tmp/ranking.pt"),
    )
    service.feature_store = FakeTrainerFeatureStore()
    service.system_store = FakeTrainerSystemStore()
    service.ranking_model = FakeTrainerRankingModel()
    service.legacy_training_adapter = FakeTrainerLegacyAdapter()
    service.vector_search = SimpleNamespace(product_metadata={"p1": {"price": 12.0}})
    service.recommendation_engine = SimpleNamespace(
        loaded_two_tower_version="two-tower-test",
        cf_engine=SimpleNamespace(
            trained_item_embeddings={"p1": np.array([1.0, 0.0], dtype=np.float32)},
            synthetic_item_embeddings={"p2": np.array([0.0, 1.0], dtype=np.float32)},
        ),
    )
    service.artifact_manager = FakeTrainerArtifactManager()
    service.observability = FakeTrainerObservability()

    await service._train_ranking_model(trigger="test")

    example = service.ranking_model.received["training_data"][0]
    assert isinstance(example, RankingTrainingExample)
    assert example.bundle.user_features.total_interactions == 7
    assert example.bundle.product_metadata["price"] == 12.0
    assert (
        service.artifact_manager.payload["feature_schema_version"]
        == RANKING_FEATURE_SCHEMA_VERSION
    )
    assert (
        service.artifact_manager.payload["training_data_source"]
        == RANKING_TRAINING_DATA_SOURCE
    )
    assert service.observability.runs[-1][1] == "success"


@pytest.mark.asyncio
async def test_model_trainer_prefers_impression_backed_ltr_samples():
    impression_samples = [
        {
            "user_id": "u1",
            "product_id": "p1",
            "action": "click",
            "as_of_ts": 100.0,
            "context": {"impression_id": "imp-1"},
        },
        {
            "user_id": "u1",
            "product_id": "p2",
            "action": "view",
            "as_of_ts": 100.0,
            "context": {"impression_id": "imp-1"},
        },
    ]
    service = object.__new__(ModelTrainerService)
    service.config = SimpleNamespace(
        ranking_config=SimpleNamespace(
            enable_periodic_training=True,
            training_min_samples=2,
            ltr_pairwise_enabled=True,
        ),
        database_config=SimpleNamespace(ltr_impression_lookback_days=7),
        model_config=SimpleNamespace(ranking_model_path="/tmp/ranking.pt"),
    )
    service.feature_store = FakeTrainerFeatureStore()
    service.system_store = FakeTrainerSystemStore(
        impression_samples=impression_samples,
        event_samples=[
            {
                "user_id": "u2",
                "product_id": "p9",
                "action": "purchase",
                "as_of_ts": 100.0,
                "context": {},
            }
        ],
    )
    service.ranking_model = FakeTrainerRankingModel()
    service.legacy_training_adapter = FakeTrainerLegacyAdapter()
    service.vector_search = SimpleNamespace(product_metadata={})
    service.artifact_manager = FakeTrainerArtifactManager()
    service.observability = FakeTrainerObservability()

    await service._train_ranking_model(trigger="test")

    assert all(
        isinstance(example, RankingTrainingExample)
        for example in service.ranking_model.received["training_data"]
    )
    assert len(service.ranking_model.received["training_data"]) == 2
    assert (
        service.ranking_model.received["training_sample_source"]
        == "recommendation_impressions"
    )
    assert (
        service.artifact_manager.payload["training_sample_source"]
        == "recommendation_impressions"
    )


@pytest.mark.asyncio
async def test_model_trainer_uses_pit_dataset_without_current_online_feature_maps():
    class PitReader:
        async def read(self, dataset_uri):
            assert dataset_uri == "s3://feature-lake/ranking-pit.jsonl"
            return SimpleNamespace(
                dataset_version="iceberg-snapshot-42",
                materialization_run_id="run-42",
                feature_definition_version="ranking_ltr_v1",
                label_definition_version="ranking_labels_v1",
                manifest_uri="s3://feature-lake/run-42/manifest.json",
                iceberg_snapshot_id="42",
                schema_hash="a" * 64,
                examples=[
                    RankingTrainingExample(
                        observation_id="imp-1:p1",
                        impression_id="imp-1",
                        bundle=FeatureBundle(
                            as_of_ts=100.0,
                            feature_definition_version="ranking_ltr_v1",
                            user_features=UserFeatures(
                                user_id="u1", total_interactions=3
                            ),
                            product_metadata={"price": 9.0},
                            context={},
                            candidate=CandidateProduct(
                                product_id="p1",
                                combined_score=0.5,
                                source="pit_test",
                            ),
                        ),
                        attribution=AttributionFacts("click", True, False),
                    )
                ],
            )

    service = object.__new__(ModelTrainerService)
    service.config = SimpleNamespace(
        ranking_config=SimpleNamespace(
            enable_periodic_training=True,
            training_min_samples=1,
        ),
        feature_lake_config=SimpleNamespace(
            training_source="pit",
            ranking_pit_dataset_uri="s3://feature-lake/ranking-pit.jsonl",
        ),
        model_config=SimpleNamespace(ranking_model_path="/tmp/ranking.pt"),
    )
    service.feature_store = None
    service.system_store = FakeTrainerSystemStore()
    service.pit_dataset_reader = PitReader()
    service.ranking_model = FakeTrainerRankingModel()
    service.vector_search = None
    service.recommendation_engine = None
    service.artifact_manager = FakeTrainerArtifactManager()
    service.observability = FakeTrainerObservability()

    await service._train_ranking_model(trigger="test")

    assert service.ranking_model.received["training_data"][0].bundle.as_of_ts == 100.0
    assert (
        service.ranking_model.received["training_sample_source"] == "feature_lake_pit"
    )
    assert (
        service.artifact_manager.payload["feature_lake_dataset_version"]
        == "iceberg-snapshot-42"
    )
    assert (
        service.artifact_manager.payload["feature_lake_materialization_run_id"]
        == "run-42"
    )
    assert (
        service.artifact_manager.payload["label_definition_version"]
        == "ranking_labels_v1"
    )
    assert service.artifact_manager.payload["feature_lake_iceberg_snapshot_id"] == "42"


@pytest.mark.asyncio
async def test_model_trainer_waits_when_pit_latest_pointer_is_unavailable():
    class UnavailableReader:
        async def read(self, _dataset_uri):
            raise PitTrainingDatasetUnavailable("PIT latest pointer is unavailable")

    service = object.__new__(ModelTrainerService)
    service.config = SimpleNamespace(
        ranking_config=SimpleNamespace(
            enable_periodic_training=True,
            training_min_samples=1,
        ),
        feature_lake_config=SimpleNamespace(
            training_source="pit",
            ranking_pit_dataset_uri="s3://feature-lake/latest.json",
        ),
    )
    service.feature_store = None
    service.system_store = None
    service.pit_dataset_reader = UnavailableReader()
    service.ranking_model = FakeTrainerRankingModel()
    service.observability = FakeTrainerObservability()

    await service._train_ranking_model(trigger="startup")

    assert service.ranking_model.received is None
    assert service.observability.runs[-1][1] == "waiting_for_pit_manifest"


@pytest.mark.asyncio
async def test_model_trainer_clears_waiting_state_for_corrupt_pit_manifest():
    class CorruptReader:
        async def read(self, _dataset_uri):
            raise PitTrainingDatasetError("PIT dataset manifest is not complete")

    class Observability(FakeTrainerObservability):
        waiting = None

        def set_pit_trainer_waiting_for_manifest(self, waiting):
            self.waiting = waiting

    service = object.__new__(ModelTrainerService)
    service.config = SimpleNamespace(
        ranking_config=SimpleNamespace(
            enable_periodic_training=True,
            training_min_samples=1,
        ),
        feature_lake_config=SimpleNamespace(
            training_source="pit",
            ranking_pit_dataset_uri="s3://feature-lake/latest.json",
        ),
    )
    service.feature_store = None
    service.system_store = None
    service.pit_dataset_reader = CorruptReader()
    service.ranking_model = FakeTrainerRankingModel()
    service.observability = Observability()

    with pytest.raises(PitTrainingDatasetError, match="not complete"):
        await service._train_ranking_model(trigger="scheduled")

    assert service.observability.waiting is False
    assert service.observability.runs[-1][1] == "error"


@pytest.mark.asyncio
async def test_model_trainer_skips_an_already_trained_pit_manifest():
    class DuplicateReader:
        async def read(self, _dataset_uri):
            return SimpleNamespace(
                materialization_run_id="run-42",
                examples=[object()],
            )

    service = object.__new__(ModelTrainerService)
    service.config = SimpleNamespace(
        ranking_config=SimpleNamespace(
            enable_periodic_training=True,
            training_min_samples=1,
        ),
        feature_lake_config=SimpleNamespace(
            training_source="pit",
            ranking_pit_dataset_uri="s3://feature-lake/latest.json",
        ),
    )
    service.feature_store = None
    service.system_store = None
    service.pit_dataset_reader = DuplicateReader()
    service.ranking_model = FakeTrainerRankingModel()
    service.observability = FakeTrainerObservability()
    service.last_trained_pit_run_id = "run-42"

    await service._train_ranking_model(trigger="scheduled")

    assert service.ranking_model.received is None
    assert service.observability.runs[-1][1] == "skipped_duplicate_manifest"


@pytest.mark.asyncio
async def test_model_trainer_respects_durable_pit_training_claim():
    class DatasetReader:
        async def read(self, _dataset_uri):
            return SimpleNamespace(
                materialization_run_id="run-42",
                examples=[object()],
            )

    class ClaimedStore(FakeTrainerSystemStore):
        async def claim_pit_training_run(self, **_kwargs):
            return {"claimed": False, "status": "completed"}

    service = object.__new__(ModelTrainerService)
    service.config = SimpleNamespace(
        ranking_config=SimpleNamespace(
            enable_periodic_training=True,
            training_min_samples=1,
        ),
        feature_lake_config=SimpleNamespace(
            training_source="pit",
            ranking_pit_dataset_uri="s3://feature-lake/latest.json",
            pit_training_lease_seconds=21600,
        ),
    )
    service.feature_store = None
    service.system_store = ClaimedStore()
    service.pit_dataset_reader = DatasetReader()
    service.ranking_model = FakeTrainerRankingModel()
    service.observability = FakeTrainerObservability()
    service.last_trained_pit_run_id = None

    await service._train_ranking_model(trigger="scheduled")

    assert service.ranking_model.received is None
    assert service.observability.runs[-1][1] == "skipped_duplicate_manifest"


@pytest.mark.asyncio
async def test_model_trainer_renews_pit_training_lease_while_training():
    example = RankingTrainingExample(
        observation_id="imp-1:p1",
        impression_id="imp-1",
        bundle=FeatureBundle(
            as_of_ts=100.0,
            feature_definition_version="ranking_ltr_v1",
            user_features=UserFeatures(user_id="u1"),
            product_metadata={"price": 9.0},
            context={},
            candidate=CandidateProduct(
                product_id="p1", combined_score=0.5, source="pit_test"
            ),
        ),
        attribution=AttributionFacts("click", True, False),
    )

    class DatasetReader:
        async def read(self, _dataset_uri):
            return SimpleNamespace(
                dataset_version="snapshot-42",
                materialization_run_id="run-42",
                feature_definition_version="ranking_ltr_v1",
                label_definition_version="ranking_labels_v1",
                manifest_uri="s3://features/run-42/manifest.json",
                iceberg_snapshot_id="42",
                schema_hash="a" * 64,
                quarantine_rows=0,
                examples=[example],
            )

    release_training = asyncio.Event()

    class SlowRankingModel(FakeTrainerRankingModel):
        async def train_model(
            self,
            training_data,
            *,
            training_sample_source=None,
            cancellation_event=None,
        ):
            self.received = {"training_data": training_data}
            await release_training.wait()
            return True

    store = FakeTrainerSystemStore()
    service = object.__new__(ModelTrainerService)
    service.config = SimpleNamespace(
        ranking_config=SimpleNamespace(
            enable_periodic_training=True, training_min_samples=1
        ),
        feature_lake_config=SimpleNamespace(
            training_source="pit",
            ranking_pit_dataset_uri="s3://features/latest.json",
            pit_training_lease_seconds=300,
        ),
        model_config=SimpleNamespace(ranking_model_path="/tmp/ranking.pt"),
    )
    service.feature_store = None
    service.system_store = store
    service.pit_dataset_reader = DatasetReader()
    service.ranking_model = SlowRankingModel()
    service.artifact_manager = FakeTrainerArtifactManager()
    service.observability = FakeTrainerObservability()
    service.instance_id = "trainer-1"
    service.last_trained_pit_run_id = None
    service._pit_training_heartbeat_interval_seconds = 0.001

    task = asyncio.create_task(service._train_ranking_model(trigger="scheduled"))
    for _ in range(100):
        if store.pit_training_renewals:
            break
        await asyncio.sleep(0.001)
    release_training.set()
    await task

    assert store.pit_training_renewals >= 1
    assert store.completed_pit_training["run_id"] == "run-42"
    # Challengers never overwrite the file a champion could be loaded from.
    assert service.ranking_model.loaded_model_path == "/tmp/ranking.challenger.pt"


@pytest.mark.asyncio
async def test_model_trainer_stops_before_artifact_when_training_lease_is_lost():
    example = RankingTrainingExample(
        observation_id="imp-1:p1",
        impression_id="imp-1",
        bundle=FeatureBundle(
            as_of_ts=100.0,
            feature_definition_version="ranking_ltr_v1",
            user_features=UserFeatures(user_id="u1"),
            product_metadata={},
            context={},
            candidate=CandidateProduct(
                product_id="p1", combined_score=0.5, source="pit_test"
            ),
        ),
        attribution=AttributionFacts("click", True, False),
    )

    class DatasetReader:
        async def read(self, _dataset_uri):
            return SimpleNamespace(
                dataset_version="snapshot-42",
                materialization_run_id="run-42",
                feature_definition_version="ranking_ltr_v1",
                label_definition_version="ranking_labels_v1",
                manifest_uri="s3://features/run-42/manifest.json",
                iceberg_snapshot_id="42",
                schema_hash="a" * 64,
                quarantine_rows=0,
                examples=[example],
            )

    class LeaseLostStore(FakeTrainerSystemStore):
        async def renew_pit_training_lease(self, **_result):
            raise RuntimeError("lease expired")

    class NeverFinishesRankingModel(FakeTrainerRankingModel):
        async def train_model(self, *_args, **_kwargs):
            await asyncio.Event().wait()

    store = LeaseLostStore()
    artifacts = FakeTrainerArtifactManager()
    service = object.__new__(ModelTrainerService)
    service.config = SimpleNamespace(
        ranking_config=SimpleNamespace(
            enable_periodic_training=True, training_min_samples=1
        ),
        feature_lake_config=SimpleNamespace(
            training_source="pit",
            ranking_pit_dataset_uri="s3://features/latest.json",
            pit_training_lease_seconds=300,
        ),
        model_config=SimpleNamespace(ranking_model_path="/tmp/ranking.pt"),
    )
    service.feature_store = None
    service.system_store = store
    service.pit_dataset_reader = DatasetReader()
    service.ranking_model = NeverFinishesRankingModel()
    service.artifact_manager = artifacts
    service.observability = FakeTrainerObservability()
    service.instance_id = "trainer-1"
    service.last_trained_pit_run_id = None
    service._pit_training_heartbeat_interval_seconds = 0.001

    with pytest.raises(RuntimeError, match="lost its durable lease"):
        await service._train_ranking_model(trigger="scheduled")

    assert artifacts.payload is None
    assert store.failed_pit_training["run_id"] == "run-42"


@pytest.mark.asyncio
async def test_pit_shadow_training_persists_non_activating_artifact(monkeypatch):
    example = RankingTrainingExample(
        observation_id="imp-1:p1",
        impression_id="imp-1",
        bundle=FeatureBundle(
            as_of_ts=100.0,
            feature_definition_version="ranking_ltr_v1",
            user_features=UserFeatures(user_id="u1"),
            product_metadata={"price": 9.0},
            context={},
            candidate=CandidateProduct(
                product_id="p1", combined_score=0.5, source="pit_test"
            ),
        ),
        attribution=AttributionFacts("click", True, False),
    )
    dataset = SimpleNamespace(
        examples=[example],
        dataset_version="iceberg-snapshot-42",
        materialization_run_id="run-42",
        manifest_uri="s3://features/run-42/manifest.json",
        iceberg_snapshot_id="42",
        schema_hash="a" * 64,
        feature_definition_version="ranking_ltr_v1",
        label_definition_version="ranking_labels_v1",
    )

    class Reader:
        async def read(self, _uri):
            return dataset

    class ShadowModel:
        def __init__(self, _config, *, observability=None):
            assert observability is service.observability
            self.config = _config
            self.loaded_model_path = None
            self.model_version = "shadow-1"
            self.model = None
            self.feature_schema_version = "ranking_v4_01_temporal_trimodal"
            self._candidate_sidecar_path = "/tmp/ranking.candidates.npz"
            self.feature_assembler = SimpleNamespace(
                version="ranking_feature_assembler_v1"
            )

        def _initialize_model(self, *, architecture):
            return None

        async def train_model(self, examples, *, training_sample_source):
            assert examples == [example]
            assert training_sample_source == "feature_lake_pit_shadow"
            return True

    monkeypatch.setattr(model_trainer_module, "RankingModel", ShadowModel)
    service = object.__new__(ModelTrainerService)
    service.config = SimpleNamespace(
        feature_lake_config=SimpleNamespace(ranking_pit_dataset_uri="s3://latest"),
        ranking_config=SimpleNamespace(training_min_samples=1),
        model_config=SimpleNamespace(ranking_model_path="/tmp/ranking.pt"),
    )
    service.pit_dataset_reader = Reader()
    service.artifact_manager = FakeTrainerArtifactManager()
    service.observability = FakeTrainerObservability()
    service.ranking_model = None

    async def attach_candidate_embeddings(_ranking_model, examples):
        return examples

    service._attach_trimodal_candidate_embeddings = attach_candidate_embeddings

    await service._train_pit_shadow_model(trigger="scheduled")

    assert service.artifact_manager.shadow_payload["activation_allowed"] is False
    assert (
        service.artifact_manager.shadow_payload["label_definition_version"]
        == "ranking_labels_v1"
    )
    assert service.observability.runs[-1][1] == "success"


@pytest.mark.asyncio
async def test_pit_training_skip_does_not_republish_loaded_checkpoint():
    example = RankingTrainingExample(
        observation_id="imp-1:p1",
        impression_id="imp-1",
        bundle=FeatureBundle(
            as_of_ts=100.0,
            feature_definition_version="ranking_ltr_v1",
            user_features=UserFeatures(user_id="u1"),
            product_metadata={"price": 9.0},
            context={},
            candidate=CandidateProduct(
                product_id="p1", combined_score=0.5, source="pit_test"
            ),
        ),
        attribution=AttributionFacts("click", True, False),
    )
    dataset = SimpleNamespace(
        examples=[example],
        dataset_version="iceberg-snapshot-42",
        materialization_run_id="run-42",
        manifest_uri="s3://features/run-42/manifest.json",
        iceberg_snapshot_id="42",
        schema_hash="a" * 64,
        quarantine_rows=0,
        feature_definition_version="ranking_ltr_v1",
        label_definition_version="ranking_labels_v1",
    )

    class Reader:
        async def read(self, _uri):
            return dataset

    class SkippedRankingModel(FakeTrainerRankingModel):
        async def train_model(self, training_data, **_kwargs):
            self.received = {"training_data": training_data}
            return False

    store = FakeTrainerSystemStore()
    artifacts = FakeTrainerArtifactManager()
    ranking_model = SkippedRankingModel()
    service = object.__new__(ModelTrainerService)
    service.config = SimpleNamespace(
        ranking_config=SimpleNamespace(
            enable_periodic_training=True,
            training_min_samples=1,
        ),
        feature_lake_config=SimpleNamespace(
            training_source="pit",
            ranking_pit_dataset_uri="s3://features/latest.json",
            pit_training_lease_seconds=300,
        ),
        model_config=SimpleNamespace(ranking_model_path="/tmp/ranking.pt"),
    )
    service.feature_store = None
    service.system_store = store
    service.pit_dataset_reader = Reader()
    service.ranking_model = ranking_model
    service.artifact_manager = artifacts
    service.observability = FakeTrainerObservability()
    service.instance_id = "trainer-1"
    service.last_trained_pit_run_id = None

    await service._train_ranking_model(trigger="scheduled")

    assert artifacts.payload is None
    assert not hasattr(store, "completed_pit_training")
    assert store.failed_pit_training["run_id"] == "run-42"
    assert ranking_model.model_version == "ranking-test"
    assert service.observability.runs[-1][1] == "skipped_insufficient_training_split"


@pytest.mark.asyncio
async def test_pit_shadow_skip_does_not_persist_old_warm_start(monkeypatch):
    example = RankingTrainingExample(
        observation_id="imp-1:p1",
        impression_id="imp-1",
        bundle=FeatureBundle(
            as_of_ts=100.0,
            feature_definition_version="ranking_ltr_v1",
            user_features=UserFeatures(user_id="u1"),
            product_metadata={"price": 9.0},
            context={},
            candidate=CandidateProduct(
                product_id="p1", combined_score=0.5, source="pit_test"
            ),
        ),
        attribution=AttributionFacts("click", True, False),
    )
    dataset = SimpleNamespace(
        examples=[example],
        dataset_version="iceberg-snapshot-42",
        materialization_run_id="run-42",
        manifest_uri="s3://features/run-42/manifest.json",
        iceberg_snapshot_id="42",
        schema_hash="a" * 64,
        feature_definition_version="ranking_ltr_v1",
        label_definition_version="ranking_labels_v1",
    )

    class Reader:
        async def read(self, _uri):
            return dataset

    class SkippedShadowModel:
        def __init__(self, config, *, observability=None):
            self.config = config
            self.loaded_model_path = None
            self.model_version = "old-shadow"
            self.model = None
            self.feature_schema_version = "ranking_v4_01_temporal_trimodal"
            self._candidate_sidecar_path = "/tmp/ranking.candidates.npz"
            self.feature_assembler = SimpleNamespace(version="assembler-v1")

        def _initialize_model(self, *, architecture):
            return None

        async def train_model(self, *_args, **_kwargs):
            return False

    monkeypatch.setattr(model_trainer_module, "RankingModel", SkippedShadowModel)
    service = object.__new__(ModelTrainerService)
    service.config = SimpleNamespace(
        feature_lake_config=SimpleNamespace(ranking_pit_dataset_uri="s3://latest"),
        ranking_config=SimpleNamespace(training_min_samples=1),
        model_config=SimpleNamespace(ranking_model_path="/tmp/ranking.pt"),
    )
    service.pit_dataset_reader = Reader()
    service.artifact_manager = FakeTrainerArtifactManager()
    service.observability = FakeTrainerObservability()
    service.ranking_model = None

    async def attach_candidate_embeddings(_ranking_model, examples):
        return examples

    service._attach_trimodal_candidate_embeddings = attach_candidate_embeddings

    await service._train_pit_shadow_model(trigger="scheduled")

    assert not hasattr(service.artifact_manager, "shadow_payload")
    assert service.observability.runs[-1][1] == "skipped_insufficient_training_split"


@pytest.mark.asyncio
async def test_model_trainer_prefers_impression_samples_for_listwise_ltr():
    impression_samples = [
        {
            "user_id": "u1",
            "product_id": "p1",
            "action": "click",
            "as_of_ts": 100.0,
            "context": {"impression_id": "imp-1"},
        },
        {
            "user_id": "u1",
            "product_id": "p2",
            "action": "view",
            "as_of_ts": 100.0,
            "context": {"impression_id": "imp-1"},
        },
    ]
    service = object.__new__(ModelTrainerService)
    service.config = SimpleNamespace(
        ranking_config=SimpleNamespace(
            enable_periodic_training=True,
            training_min_samples=2,
            ltr_pairwise_enabled=False,
            ltr_listwise_enabled=True,
        ),
        database_config=SimpleNamespace(ltr_impression_lookback_days=7),
        model_config=SimpleNamespace(ranking_model_path="/tmp/ranking.pt"),
    )
    service.feature_store = FakeTrainerFeatureStore()
    service.system_store = FakeTrainerSystemStore(
        impression_samples=impression_samples,
        event_samples=[
            {
                "user_id": "u2",
                "product_id": "p9",
                "action": "purchase",
                "as_of_ts": 100.0,
                "context": {},
            }
        ],
    )
    service.ranking_model = FakeTrainerRankingModel()
    service.legacy_training_adapter = FakeTrainerLegacyAdapter()
    service.vector_search = SimpleNamespace(product_metadata={})
    service.artifact_manager = FakeTrainerArtifactManager()
    service.observability = FakeTrainerObservability()

    await service._train_ranking_model(trigger="test")

    assert all(
        isinstance(example, RankingTrainingExample)
        for example in service.ranking_model.received["training_data"]
    )
    assert len(service.ranking_model.received["training_data"]) == 2
    assert (
        service.ranking_model.received["training_sample_source"]
        == "recommendation_impressions"
    )
    assert (
        service.artifact_manager.payload["training_sample_source"]
        == "recommendation_impressions"
    )


@pytest.mark.asyncio
async def test_model_trainer_falls_back_when_impression_samples_are_insufficient():
    event_samples = [
        {
            "user_id": "u2",
            "product_id": "p9",
            "action": "click",
            "as_of_ts": 100.0,
            "context": {},
        },
        {
            "user_id": "u2",
            "product_id": "p10",
            "action": "view",
            "as_of_ts": 100.0,
            "context": {},
        },
    ]
    service = object.__new__(ModelTrainerService)
    service.config = SimpleNamespace(
        ranking_config=SimpleNamespace(
            enable_periodic_training=True,
            training_min_samples=2,
            ltr_pairwise_enabled=True,
        ),
        database_config=SimpleNamespace(ltr_impression_lookback_days=7),
        model_config=SimpleNamespace(ranking_model_path="/tmp/ranking.pt"),
    )
    service.feature_store = FakeTrainerFeatureStore()
    service.system_store = FakeTrainerSystemStore(
        impression_samples=[
            {
                "user_id": "u1",
                "product_id": "p1",
                "action": "click",
                "context": {"impression_id": "imp-1"},
            }
        ],
        event_samples=event_samples,
    )
    service.ranking_model = FakeTrainerRankingModel()
    service.legacy_training_adapter = FakeTrainerLegacyAdapter()
    service.vector_search = SimpleNamespace(product_metadata={})
    service.artifact_manager = FakeTrainerArtifactManager()
    service.observability = FakeTrainerObservability()

    await service._train_ranking_model(trigger="test")

    assert len(service.ranking_model.received["training_data"]) == 2
    assert all(
        isinstance(row, RankingTrainingExample)
        for row in service.ranking_model.received["training_data"]
    )
    assert (
        service.ranking_model.received["training_sample_source"] == "interaction_events"
    )
    assert (
        service.artifact_manager.payload["training_sample_source"]
        == "interaction_events"
    )


@pytest.mark.asyncio
async def test_model_trainer_listwise_fallback_keeps_event_source():
    event_samples = [
        {
            "user_id": "u2",
            "product_id": "p9",
            "action": "click",
            "as_of_ts": 100.0,
            "context": {"impression_id": "imp-fallback"},
        },
        {
            "user_id": "u2",
            "product_id": "p10",
            "action": "view",
            "as_of_ts": 100.0,
            "context": {"impression_id": "imp-fallback"},
        },
    ]
    service = object.__new__(ModelTrainerService)
    service.config = SimpleNamespace(
        ranking_config=SimpleNamespace(
            enable_periodic_training=True,
            training_min_samples=2,
            ltr_pairwise_enabled=False,
            ltr_listwise_enabled=True,
        ),
        database_config=SimpleNamespace(ltr_impression_lookback_days=7),
        model_config=SimpleNamespace(ranking_model_path="/tmp/ranking.pt"),
    )
    service.feature_store = FakeTrainerFeatureStore()
    service.system_store = FakeTrainerSystemStore(
        impression_samples=[
            {
                "user_id": "u1",
                "product_id": "p1",
                "action": "click",
                "context": {"impression_id": "imp-1"},
            }
        ],
        event_samples=event_samples,
    )
    service.ranking_model = FakeTrainerRankingModel()
    service.legacy_training_adapter = FakeTrainerLegacyAdapter()
    service.vector_search = SimpleNamespace(product_metadata={})
    service.artifact_manager = FakeTrainerArtifactManager()
    service.observability = FakeTrainerObservability()

    await service._train_ranking_model(trigger="test")

    assert len(service.ranking_model.received["training_data"]) == 2
    assert all(
        isinstance(row, RankingTrainingExample)
        for row in service.ranking_model.received["training_data"]
    )
    assert (
        service.ranking_model.received["training_sample_source"] == "interaction_events"
    )
    assert (
        service.artifact_manager.payload["training_sample_source"]
        == "interaction_events"
    )


def test_user_feature_cache_token_changes_when_personalization_changes():
    base = UserFeatures(user_id="u1", total_interactions=1, last_active=100.0)
    updated = base.copy(update={"total_interactions": 2})

    assert _user_feature_cache_token(base) != _user_feature_cache_token(updated)


def test_user_feature_cache_token_is_stable_for_cold_user_defaults():
    first = UserFeatures(user_id="u1", last_active=100.0)
    second = UserFeatures(user_id="u1", last_active=200.0)

    assert _user_feature_cache_token(first) == _user_feature_cache_token(second)


def test_recommendation_cache_context_ignores_tracing_fields_but_keeps_model_inputs():
    base = RecommendationRequest(
        user_id="u1",
        k=10,
        context={
            "source": "loadtest",
            "request_index": 1,
            "device": "mobile",
            "session_position": 2,
            "time_on_page": 3,
        },
    )
    same_model_inputs = base.copy(
        update={"context": {**base.context, "request_index": 2}}
    )
    changed_model_input = base.copy(
        update={"context": {**base.context, "device": "desktop"}}
    )

    assert _build_recommendation_cache_context(base, current_time=3600) == (
        _build_recommendation_cache_context(same_model_inputs, current_time=3600)
    )
    assert _build_recommendation_cache_context(base, current_time=3600) != (
        _build_recommendation_cache_context(changed_model_input, current_time=3600)
    )


def test_cache_keys_change_when_user_sequence_token_changes():
    payload = RecommendationRequest(
        user_id="u1",
        k=10,
        context={"device": "mobile", "page": "home"},
    )
    serving_versions = {"ranking_model": "ranking-1", "catalog": {"catalog_version": 1}}
    user_feature_token = {"total_interactions": 2}
    first_sequence_token = {
        "length": 1,
        "latest_event_id": "e1",
        "latest_occurred_at": 1.0,
        "latest_product_id": "p1",
        "latest_action": "view",
    }
    second_sequence_token = {
        **first_sequence_token,
        "length": 2,
        "latest_event_id": "e2",
        "latest_occurred_at": 2.0,
        "latest_product_id": "p2",
        "latest_action": "click",
    }

    recommendation_context = _build_recommendation_cache_context(
        payload, current_time=3600
    )
    first_recommendation_key = _hash_context(
        {
            **recommendation_context,
            **_build_cache_freshness_context(
                serving_versions,
                user_feature_token,
                first_sequence_token,
            ),
        }
    )
    second_recommendation_key = _hash_context(
        {
            **recommendation_context,
            **_build_cache_freshness_context(
                serving_versions,
                user_feature_token,
                second_sequence_token,
            ),
        }
    )
    assert first_recommendation_key != second_recommendation_key

    candidate_context = _build_candidate_cache_context(payload, k_per_source=100)
    first_candidate_key = _hash_context(
        {
            **candidate_context,
            **_build_cache_freshness_context(
                serving_versions,
                user_feature_token,
                first_sequence_token,
            ),
        }
    )
    second_candidate_key = _hash_context(
        {
            **candidate_context,
            **_build_cache_freshness_context(
                serving_versions,
                user_feature_token,
                second_sequence_token,
            ),
        }
    )
    assert first_candidate_key != second_candidate_key


def test_cache_freshness_context_uses_stable_cold_sequence_token():
    context = _build_cache_freshness_context(
        {"ranking_model": "ranking-1"},
        {"total_interactions": 0},
        None,
    )

    assert context["user_sequence_token"] == _default_user_sequence_token()


def test_cache_freshness_context_changes_when_content_features_become_ready():
    missing = _build_cache_freshness_context(
        {"ranking_model": "ranking-1"},
        {"total_interactions": 0},
        None,
        content_feature_token=_content_feature_cache_token("content-1", None, None),
    )
    ready = _build_cache_freshness_context(
        {"ranking_model": "ranking-1"},
        {"total_interactions": 0},
        None,
        content_feature_token=_content_feature_cache_token(
            "content-1",
            ContentFeatures(
                content_id="content-1",
                visual_embedding=[0.1, 0.2],
                created_at=123.0,
            ),
            456.0,
        ),
    )

    assert missing != ready
    assert missing["content_feature_token"]["content_features_present"] is False
    assert ready["content_feature_token"]["content_features_present"] is True


@pytest.mark.asyncio
async def test_serving_pools_return_candidate_clones():
    store = FeatureStore.__new__(FeatureStore)
    store._trending_pool_memory_cache = {
        "global": [
            CandidateProduct(
                product_id="trend",
                combined_score=0.5,
                source="trending_pool",
            )
        ]
    }
    store._category_pool_memory_cache = {
        "cat": [
            CandidateProduct(
                product_id="cat",
                combined_score=0.4,
                source="category_pool",
            )
        ]
    }

    first_trending = await FeatureStore.get_trending_pool(store, 1)
    first_trending[0].source = "mutated"
    second_trending = await FeatureStore.get_trending_pool(store, 1)

    first_category = await FeatureStore.get_category_pool(store, "cat", 1)
    first_category[0].combined_score = 99.0
    second_category = await FeatureStore.get_category_pool(store, "cat", 1)

    assert second_trending[0].source == "trending_pool"
    assert second_category[0].combined_score == 0.4


def test_recommendation_cache_context_changes_when_slate_diversity_is_enabled():
    payload = RecommendationRequest(user_id="u1", k=10, context={"device": "mobile"})

    disabled = _build_recommendation_cache_context(
        payload,
        current_time=3600,
        recommendation_config=RecommendationConfig(enable_slate_diversity=False),
    )
    enabled = _build_recommendation_cache_context(
        payload,
        current_time=3600,
        recommendation_config=RecommendationConfig(
            enable_slate_diversity=True,
            mmr_lambda=0.7,
        ),
    )

    assert disabled != enabled
    assert enabled["slate_diversity"]["enabled"] is True


@pytest.mark.asyncio
async def test_attach_ranking_history_embeddings_adds_internal_ranker_context(
    monkeypatch,
):
    class FakeFeatureStore:
        def __init__(self):
            self.limit = None

        async def get_user_sequence(self, user_id, limit=200):
            self.limit = limit
            return [
                {
                    "user_id": user_id,
                    "product_id": "hist",
                    "action": "click",
                    "occurred_at": 10.0,
                }
            ]

    fake_store = FakeFeatureStore()
    fake_engine = SimpleNamespace(
        cf_engine=SimpleNamespace(
            trained_item_embeddings={"hist": np.array([1.0, 0.0], dtype=np.float32)},
            synthetic_item_embeddings={
                "candidate": np.array([1.0, 0.0], dtype=np.float32)
            },
        )
    )
    runtime = SimpleNamespace(
        config=SimpleNamespace(
            ranking_config=RankingConfig(
                history_embeddings_enabled=True,
                history_embedding_dim=2,
                history_click_last_n=1,
                history_cart_last_n=1,
                history_purchase_last_n=1,
            ),
            cache_config=SimpleNamespace(hot_path_read_timeout_ms=1000),
        )
    )
    monkeypatch.setattr(recommendation_api_module, "feature_store", fake_store)
    monkeypatch.setattr(recommendation_api_module, "recommendation_engine", fake_engine)

    context, profile = await _attach_ranking_history_embeddings(
        runtime,
        {"surface": "home"},
        "u1",
        [CandidateProduct(product_id="candidate", combined_score=0.1, source="test")],
        {"two_tower_model": "two-tower-test"},
    )

    assert fake_store.limit == 200
    assert context["surface"] == "home"
    history_context = context[RANKING_HISTORY_CONTEXT_KEY]
    assert history_context["two_tower_model_version"] == "two-tower-test"
    assert history_context["actions"]["click"]["count"] == 1
    assert history_context["candidate_similarities"]["candidate"]["click"] == 1.0
    assert profile["history_embeddings_status"] == "attached"
    assert profile["history_embeddings_click_count"] == 1


@pytest.mark.asyncio
async def test_attach_ranking_history_embeddings_uses_lazy_embedding_lookup(
    monkeypatch,
):
    class FakeFeatureStore:
        async def get_user_sequence(self, user_id, limit=200):
            return [
                {
                    "user_id": user_id,
                    "product_id": "hist",
                    "action": "click",
                    "occurred_at": 10.0,
                }
            ]

    class NonIterableEmbeddingMap(Mapping):
        def __init__(self, values):
            self.values = values

        def __getitem__(self, key):
            return self.values[key]

        def __iter__(self):
            raise AssertionError("online history lookup must not scan item embeddings")

        def __len__(self):
            return len(self.values)

        def get(self, key, default=None):
            return self.values.get(key, default)

    fake_engine = SimpleNamespace(
        cf_engine=SimpleNamespace(
            trained_item_embeddings=NonIterableEmbeddingMap(
                {
                    "hist": np.array([1.0, 0.0], dtype=np.float32),
                    "candidate": np.array([1.0, 0.0], dtype=np.float32),
                }
            ),
            synthetic_item_embeddings={},
        )
    )
    runtime = SimpleNamespace(
        config=SimpleNamespace(
            ranking_config=RankingConfig(
                history_embeddings_enabled=True,
                history_embedding_dim=2,
                history_click_last_n=1,
                history_cart_last_n=0,
                history_purchase_last_n=0,
            ),
            cache_config=SimpleNamespace(hot_path_read_timeout_ms=1000),
        )
    )
    monkeypatch.setattr(recommendation_api_module, "feature_store", FakeFeatureStore())
    monkeypatch.setattr(recommendation_api_module, "recommendation_engine", fake_engine)

    context, _ = await _attach_ranking_history_embeddings(
        runtime,
        {},
        "u1",
        [CandidateProduct(product_id="candidate", combined_score=0.1, source="test")],
        {"two_tower_model": "two-tower-test"},
    )

    assert (
        context[RANKING_HISTORY_CONTEXT_KEY]["candidate_similarities"]["candidate"][
            "click"
        ]
        == 1.0
    )


@pytest.mark.asyncio
async def test_recommendation_path_expands_ranker_pool_and_caches_post_mmr(monkeypatch):
    recommendation_api_module._recommendation_singleflight.clear()
    scheduled_tasks = []

    class FakeFeatureStore:
        def __init__(self):
            self.cached_recommendations = None

        async def get_user_features(self, user_id, cache_default=False):
            return UserFeatures(user_id=user_id, total_interactions=3)

        async def get_user_sequence_token(self, user_id):
            return _default_user_sequence_token()

        async def get_user_serving_context(
            self, user_id, sequence_limit=200, cache_default=False
        ):
            return (
                await self.get_user_features(user_id, cache_default=cache_default),
                await self.get_user_sequence_token(user_id),
            )

        async def get_cached_recommendations(self, user_id, cache_key):
            return None

        async def get_cached_candidate_products(self, user_id, cache_key):
            return None

        async def cache_candidate_products(
            self, user_id, cache_key, candidates, user_features=None
        ):
            return None

        def generate_context_hash(self, context):
            return hashlib.md5(json.dumps(context, sort_keys=True).encode()).hexdigest()

        async def cache_candidate_products(
            self, user_id, cache_key, candidates, user_features=None
        ):
            return None

        async def get_product_metadata_batch(self, product_ids):
            return {
                product_id: {
                    "title": f"Product {product_id}",
                    "price": 10.0,
                    "active": True,
                    "in_stock": True,
                }
                for product_id in product_ids
            }

        def prime_product_metadata_memory_cache(self, metadata):
            return None

        async def store_product_metadata_batch(self, metadata):
            return None

        async def cache_recommendations(
            self, user_id, cache_key, recommendations, user_features=None
        ):
            self.cached_recommendations = recommendations

        async def log_recommendation_request(self, user_id, count, response_time):
            return None

    class FakeRecommendationEngine:
        loaded_two_tower_version = "two-tower-test"
        loaded_sasrec_version = None
        cf_engine = SimpleNamespace(model_version="two-tower-test")

        async def generate_candidates(
            self,
            user_id,
            content_features=None,
            context=None,
            k_per_source=100,
            include_profile=False,
            user_features=None,
            user_interactions=None,
        ):
            candidates = [
                CandidateProduct(
                    product_id=f"p{i}", combined_score=1.0 - i * 0.1, source="test"
                )
                for i in range(1, 6)
            ]
            return candidates, {"path": "fake", "candidate_count": len(candidates)}

        async def get_trending_recommendations(self, k):
            return []

    class FakeVectorSearch:
        def __init__(self):
            self.embeddings = {
                "p1": np.array([1.0, 0.0], dtype=np.float32),
                "p2": np.array([1.0, 0.0], dtype=np.float32),
                "p3": np.array([0.0, 1.0], dtype=np.float32),
                "p4": np.array([0.0, 1.0], dtype=np.float32),
            }

        def get_catalog_version_context(self):
            return {"catalog_version": 1, "last_updated": 1, "product_count": 5}

        async def get_product_metadata_batch(self, product_ids):
            return {}

        def get_product_embedding(self, product_id):
            return self.embeddings.get(product_id)

    class FakeRankingBatcher:
        def __init__(self):
            self.received_k = None

        async def rank_candidates(
            self,
            candidates,
            user_features,
            context,
            k,
            product_metadata_map=None,
            include_profile=False,
            deadline_unix_seconds=None,
        ):
            self.received_k = k
            recommendations = [
                _recommendation(candidate.product_id, 1.0 - index * 0.05)
                for index, candidate in enumerate(candidates[:k])
            ]
            return recommendations, {
                "path": "fake",
                "ranked_count": len(recommendations),
            }

    class FakeObservability:
        def record_recommendation(self, **kwargs):
            return None

    def schedule_task(task_name, awaitable, timeout_seconds=0.25):
        scheduled_tasks.append(asyncio.create_task(awaitable))

    feature_store = FakeFeatureStore()
    ranking_batcher = FakeRankingBatcher()
    runtime = SimpleNamespace(
        service_name="recommendation-service",
        active_requests=0,
        handled_requests=0,
        max_active_requests=0,
        observability=FakeObservability(),
        config=SimpleNamespace(
            recommendation_config=RecommendationConfig(
                enable_slate_diversity=True,
                mmr_lambda=0.5,
                mmr_rerank_pool_multiplier=2,
                mmr_min_rerank_pool_size=1,
                mmr_max_rerank_pool_size=10,
            ),
            cache_config=SimpleNamespace(
                hot_path_read_timeout_ms=1000,
                background_write_timeout_ms=1000,
            ),
            monitoring_config=SimpleNamespace(
                enable_profiling_logs=True,
                profiling_log_min_duration_ms=999999,
            ),
            model_config=SimpleNamespace(ranking_model_path=None),
            vector_config=SimpleNamespace(index_path=None),
        ),
    )
    request = SimpleNamespace(
        state=SimpleNamespace(
            worker_process_id=123,
            worker_active_requests_at_entry=1,
            worker_handled_requests=7,
            request_started_at=time.perf_counter(),
        )
    )

    monkeypatch.setattr(
        recommendation_api_module.app.state, "runtime", runtime, raising=False
    )
    monkeypatch.setattr(recommendation_api_module, "feature_store", feature_store)
    monkeypatch.setattr(
        recommendation_api_module, "recommendation_engine", FakeRecommendationEngine()
    )
    monkeypatch.setattr(recommendation_api_module, "vector_search", FakeVectorSearch())
    monkeypatch.setattr(recommendation_api_module, "ranking_batcher", ranking_batcher)
    monkeypatch.setattr(
        recommendation_api_module,
        "ranking_model",
        SimpleNamespace(model_version="ranking-test"),
    )
    monkeypatch.setattr(recommendation_api_module, "kafka_manager", None)
    monkeypatch.setattr(
        recommendation_api_module, "_schedule_best_effort_task", schedule_task
    )

    result = await recommendation_api_module.get_recommendations(
        request,
        Response(),
        RecommendationRequest(user_id="u1", k=2, context={"device": "mobile"}),
    )
    if scheduled_tasks:
        await asyncio.gather(*scheduled_tasks)
    payload = json.loads(result.body)

    assert (
        recommendation_api_module._calculate_mmr_rerank_pool_size(
            requested_k=2,
            candidate_count=5,
            recommendation_config=runtime.config.recommendation_config,
        )
        == 4
    )
    assert [item["product_id"] for item in payload["recommendations"]] == ["p1", "p3"]
    assert len(payload["recommendations"]) == 2
    assert [item["product_id"] for item in feature_store.cached_recommendations] == [
        "p1",
        "p3",
    ]
    profile = payload["metadata"]["profile"]
    assert profile["slate_diversity_enabled"] is True
    assert profile["slate_diversity_method"] == "mmr"
    assert profile["slate_diversity_pool_size"] == 4
    assert profile["slate_diversity_selected_count"] == 2
    assert profile["slate_diversity_ms"] >= 0.0


@pytest.mark.asyncio
async def test_din_history_failure_routes_to_combined_score_fallback(monkeypatch):
    class PopulatedCache:
        def __init__(self):
            self.calls = 0

        async def get_cached_recommendations(self, _user_id, _cache_key):
            self.calls += 1
            return [_recommendation("cached-din-result", 1.0)]

    populated_cache = PopulatedCache()
    monkeypatch.setattr(recommendation_api_module, "feature_store", populated_cache)
    cached, _ = await recommendation_api_module._read_recommendation_cache(
        SimpleNamespace(
            config=SimpleNamespace(
                cache_config=SimpleNamespace(
                    hot_path_read_timeout_ms=1000,
                    recommendation_cache_race_timeout_ms=5,
                )
            )
        ),
        "u1",
        "cache-key",
        skip=True,
    )
    assert cached is None
    assert populated_cache.calls == 0

    async def must_not_rank(**_kwargs):
        raise AssertionError(
            "trained DIN ranker must not run after history read failure"
        )

    monkeypatch.setattr(
        recommendation_api_module, "_rank_candidates_for_request", must_not_rank
    )
    (
        recommendations,
        profile,
    ) = await recommendation_api_module._rank_candidates_with_din_guard(
        din_history_failed=True,
        candidates=[
            CandidateProduct(product_id="low", combined_score=0.1, source="test"),
            CandidateProduct(product_id="high", combined_score=0.9, source="test"),
        ],
        user_features=UserFeatures(user_id="u1"),
        context={},
        product_metadata_map={
            "high": {"title": "High", "price": 1.0},
            "low": {"title": "Low", "price": 1.0},
        },
        k=2,
        http_request=None,
    )

    assert [item.product_id for item in recommendations] == ["high", "low"]
    assert profile["path"] == "fallback_din_history_unavailable"


@pytest.mark.asyncio
async def test_recommendation_path_does_not_force_empty_interactions_when_swing_needs_them(
    monkeypatch,
):
    recommendation_api_module._recommendation_singleflight.clear()
    scheduled_tasks = []

    class FakeFeatureStore:
        async def get_user_serving_context(
            self, user_id, sequence_limit=200, cache_default=False
        ):
            return UserFeatures(user_id=user_id), _default_user_sequence_token()

        async def get_cached_recommendations(self, user_id, cache_key):
            return None

        async def get_cached_candidate_products(self, user_id, cache_key):
            return None

        async def cache_candidate_products(
            self, user_id, cache_key, candidates, user_features=None
        ):
            return None

        def generate_context_hash(self, context):
            return hashlib.md5(json.dumps(context, sort_keys=True).encode()).hexdigest()

        async def get_product_metadata_batch(self, product_ids):
            return {
                product_id: {
                    "title": f"Product {product_id}",
                    "price": 10.0,
                    "active": True,
                    "in_stock": True,
                }
                for product_id in product_ids
            }

        def prime_product_metadata_memory_cache(self, metadata):
            return None

        async def store_product_metadata_batch(self, metadata):
            return None

        async def cache_recommendations(
            self, user_id, cache_key, recommendations, user_features=None
        ):
            return None

        async def log_recommendation_request(self, user_id, count, response_time):
            return None

    class CapturingRecommendationEngine:
        loaded_two_tower_version = "two-tower-test"
        loaded_sasrec_version = None
        cf_engine = SimpleNamespace(model_version="two-tower-test")
        config = RecommendationConfig(enable_swing_itemcf=True)
        swing_itemcf_engine = SimpleNamespace(is_trained=True)
        sasrec_engine = SimpleNamespace(is_trained=False)

        def __init__(self):
            self.seen_user_interactions = "unset"

        async def generate_candidates(
            self,
            user_id,
            content_features=None,
            context=None,
            k_per_source=100,
            include_profile=False,
            user_features=None,
            user_interactions=None,
        ):
            self.seen_user_interactions = user_interactions
            return [
                CandidateProduct(
                    product_id="p1",
                    combined_score=1.0,
                    source="swing_itemcf",
                )
            ], {"path": "fake", "candidate_count": 1}

        async def get_trending_recommendations(self, k):
            return []

    class FakeVectorSearch:
        def get_catalog_version_context(self):
            return {"catalog_version": 1, "last_updated": 1, "product_count": 1}

        async def get_product_metadata_batch(self, product_ids):
            return {}

    class FakeRankingBatcher:
        async def rank_candidates(
            self,
            candidates,
            user_features,
            context,
            k,
            product_metadata_map=None,
            include_profile=False,
            deadline_unix_seconds=None,
        ):
            return [_recommendation(candidates[0].product_id, 1.0)], {"path": "fake"}

    class FakeObservability:
        def record_recommendation(self, **kwargs):
            return None

    def schedule_task(task_name, awaitable, timeout_seconds=0.25):
        scheduled_tasks.append(asyncio.create_task(awaitable))

    engine = CapturingRecommendationEngine()
    runtime = SimpleNamespace(
        service_name="recommendation-service",
        active_requests=0,
        handled_requests=0,
        max_active_requests=0,
        observability=FakeObservability(),
        config=SimpleNamespace(
            recommendation_config=RecommendationConfig(),
            cache_config=SimpleNamespace(
                hot_path_read_timeout_ms=1000,
                background_write_timeout_ms=1000,
            ),
            monitoring_config=SimpleNamespace(
                enable_profiling_logs=True,
                profiling_log_min_duration_ms=999999,
            ),
            model_config=SimpleNamespace(ranking_model_path=None),
            vector_config=SimpleNamespace(index_path=None),
        ),
    )
    request = SimpleNamespace(
        state=SimpleNamespace(
            worker_process_id=123,
            worker_active_requests_at_entry=1,
            worker_handled_requests=7,
            request_started_at=time.perf_counter(),
        )
    )

    monkeypatch.setattr(
        recommendation_api_module.app.state, "runtime", runtime, raising=False
    )
    monkeypatch.setattr(recommendation_api_module, "feature_store", FakeFeatureStore())
    monkeypatch.setattr(recommendation_api_module, "recommendation_engine", engine)
    monkeypatch.setattr(recommendation_api_module, "vector_search", FakeVectorSearch())
    monkeypatch.setattr(
        recommendation_api_module, "ranking_batcher", FakeRankingBatcher()
    )
    monkeypatch.setattr(
        recommendation_api_module,
        "ranking_model",
        SimpleNamespace(model_version="ranking-test"),
    )
    monkeypatch.setattr(recommendation_api_module, "kafka_manager", None)
    monkeypatch.setattr(
        recommendation_api_module, "_schedule_best_effort_task", schedule_task
    )

    result = await recommendation_api_module.get_recommendations(
        request,
        Response(),
        RecommendationRequest(user_id="u1", k=1),
    )
    if scheduled_tasks:
        await asyncio.gather(*scheduled_tasks)
    payload = json.loads(result.body)

    assert engine.seen_user_interactions is None
    assert payload["recommendations"][0]["product_id"] == "p1"


@pytest.mark.asyncio
async def test_recommendation_admission_rejects_at_inflight_limit(monkeypatch):
    runtime = SimpleNamespace(
        service_name="recommendation-service",
        active_requests=1,
        handled_requests=0,
        max_active_requests=1,
        config=SimpleNamespace(
            service_topology_config=SimpleNamespace(max_inflight_recommendations=1),
        ),
    )
    request = SimpleNamespace(
        state=SimpleNamespace(request_started_at=time.perf_counter())
    )
    monkeypatch.setattr(
        recommendation_api_module.app.state,
        "runtime",
        runtime,
        raising=False,
    )

    with pytest.raises(HTTPException) as exc:
        await recommendation_api_module.get_recommendations(
            request,
            Response(),
            RecommendationRequest(user_id="u1", k=1),
        )

    assert exc.value.status_code == 503
    assert exc.value.detail == "Recommendation service overloaded"


@pytest.mark.asyncio
async def test_recommendation_local_ranking_path_passes_deadline(monkeypatch):
    class CapturingRankingBatcher:
        def __init__(self):
            self.deadline_unix_seconds = None

        async def rank_candidates(
            self,
            candidates,
            user_features,
            context,
            k,
            product_metadata_map=None,
            include_profile=False,
            deadline_unix_seconds=None,
        ):
            self.deadline_unix_seconds = deadline_unix_seconds
            return [_recommendation(candidates[0].product_id, 1.0)], {"path": "fake"}

    ranking_batcher = CapturingRankingBatcher()
    runtime = SimpleNamespace(
        config=SimpleNamespace(
            service_topology_config=SimpleNamespace(
                ranking_coordinator_request_timeout_seconds=1.0
            )
        )
    )
    monkeypatch.setattr(
        recommendation_api_module.app.state,
        "runtime",
        runtime,
        raising=False,
    )
    monkeypatch.setattr(recommendation_api_module, "ranking_batcher", ranking_batcher)
    monkeypatch.setattr(
        recommendation_api_module,
        "ranking_coordinator_client_pool",
        None,
    )
    monkeypatch.setattr(recommendation_api_module, "ranking_client_pool", None)
    monkeypatch.setattr(recommendation_api_module.time, "time", lambda: 100.0)

    await recommendation_api_module._rank_candidates_for_request(
        candidates=[
            CandidateProduct(product_id="p1", combined_score=1.0, source="test")
        ],
        user_features=UserFeatures(user_id="u1"),
        context={},
        product_metadata_map={},
        k=1,
        http_request=SimpleNamespace(state=SimpleNamespace(request_id="req-1")),
    )

    assert ranking_batcher.deadline_unix_seconds == pytest.approx(100.9)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case",
    [
        "full",
        "view_cached",
        "view_rebuilt",
        "view_stale",
        "view_unavailable",
        "view_read_failed",
    ],
)
async def test_trimodal_ranking_reads_a_serving_views_context_from_its_cache(
    monkeypatch, case
):
    # A serving view keeps its frame and text embeddings in the artifact:
    # ranking reads the packed context from cfmm, has the rehydrator rebuild
    # a missing one, and otherwise ranks without it instead of failing.
    class CapturingRankingBatcher:
        context = None

        async def rank_candidates(
            self,
            candidates,
            user_features,
            context,
            k,
            product_metadata_map=None,
            include_profile=False,
            deadline_unix_seconds=None,
        ):
            self.context = context
            return [_recommendation(candidates[0].product_id, 1.0)], {"path": "fake"}

    class Observability:
        def __init__(self):
            self.skipped = []
            self.payload_bytes = []

        def record_trimodal_context_skipped(self, reason):
            self.skipped.append(reason)

        def record_trimodal_payload_bytes(self, byte_count):
            self.payload_bytes.append(byte_count)

    cached_context = {"schema_version": "temporal_multimodal_v2", "cached": True}
    rebuilt_context = {"schema_version": "temporal_multimodal_v2", "rebuilt": True}

    class FeatureStore:
        reads = []

        async def get_content_multimodal_context(self, content_id, artifact_sha256):
            self.reads.append((content_id, artifact_sha256))
            if case == "view_read_failed":
                raise ConnectionError("cache redis unavailable")
            if case == "view_stale":
                # Written by a version with another wire format.
                return {"schema_version": "temporal_multimodal_v1"}
            return cached_context if case == "view_cached" else None

    class Rehydrator:
        rebuilds = []

        async def load_multimodal_context(self, features):
            self.rebuilds.append(features.content_id)
            return rebuilt_context if case in {"view_rebuilt", "view_stale"} else None

    ranking_batcher = CapturingRankingBatcher()
    observability = Observability()
    feature_store = FeatureStore()
    rehydrator = Rehydrator()
    runtime = SimpleNamespace(
        config=SimpleNamespace(
            ranking_config=SimpleNamespace(trimodal_enabled=True),
            cache_config=SimpleNamespace(hot_path_read_timeout_ms=1000),
            service_topology_config=SimpleNamespace(
                ranking_coordinator_request_timeout_seconds=1.0
            ),
        ),
        observability=observability,
    )
    monkeypatch.setattr(recommendation_api_module, "feature_store", feature_store)
    monkeypatch.setattr(
        recommendation_api_module, "content_feature_rehydrator", rehydrator
    )
    monkeypatch.setattr(
        recommendation_api_module.app.state, "runtime", runtime, raising=False
    )
    monkeypatch.setattr(recommendation_api_module, "ranking_batcher", ranking_batcher)
    monkeypatch.setattr(
        recommendation_api_module, "ranking_coordinator_client_pool", None
    )
    monkeypatch.setattr(recommendation_api_module, "ranking_client_pool", None)
    serving_view = case != "full"
    content = ContentFeatures(
        content_id="video-1",
        visual_embedding=[0.0] * 512,
        frame_embeddings=[] if serving_view else [[0.5] * 512],
        frame_timestamps_seconds=[] if serving_view else [1.0],
        heavy_fields_externalized=serving_view,
        artifact_sha256="a" * 64,
    )

    (
        recommendations,
        ranking_profile,
    ) = await recommendation_api_module._rank_candidates_for_request(
        candidates=[
            CandidateProduct(product_id="p1", combined_score=1.0, source="test")
        ],
        user_features=UserFeatures(user_id="u1"),
        context={"surface": "feed"},
        product_metadata_map={},
        k=1,
        http_request=SimpleNamespace(state=SimpleNamespace(request_id="req-1")),
        content_features=content,
    )

    assert [item.product_id for item in recommendations] == ["p1"]
    assert ranking_batcher.context["surface"] == "feed"
    sent = ranking_batcher.context.get("temporal_multimodal")
    if case == "full":
        # Packed from the features; Redis is not read.
        assert sent["visual"]["rows"] == 1
        assert feature_store.reads == []
    else:
        assert feature_store.reads == [("video-1", "a" * 64)]
    # Only a real miss is rebuilt: a failed or slow read is not one.
    assert rehydrator.rebuilds == (
        ["video-1"]
        if case in {"view_rebuilt", "view_stale", "view_unavailable"}
        else []
    )
    if case == "view_cached":
        assert sent == cached_context
    if case in {"view_rebuilt", "view_stale"}:
        assert sent == rebuilt_context
    skipped = {
        "view_unavailable": "multimodal_context_missing",
        "view_read_failed": "multimodal_context_read_failed",
    }.get(case)
    if skipped is not None:
        assert sent is None
        assert observability.skipped == [skipped]
        assert observability.payload_bytes == []
        # The handler does not cache a ranking that lacks its context.
        assert ranking_profile["temporal_multimodal_skipped"] == skipped
    else:
        assert observability.skipped == []
        assert len(observability.payload_bytes) == 1
        assert "temporal_multimodal_skipped" not in ranking_profile


@pytest.mark.asyncio
async def test_missing_content_features_skips_candidate_and_recommendation_cache_writes(
    monkeypatch,
):
    recommendation_api_module._recommendation_singleflight.clear()
    scheduled_tasks = []
    scheduled_names = []

    class FakeFeatureStore:
        def __init__(self):
            self.candidate_cache_writes = 0
            self.recommendation_cache_writes = 0

        async def get_user_serving_context(
            self, user_id, sequence_limit=200, cache_default=False
        ):
            return UserFeatures(user_id=user_id, total_interactions=1), {
                **_default_user_sequence_token(),
                "length": 1,
            }

        async def get_content_features(self, content_id):
            return None

        async def get_content_processed_time(self, content_id):
            return 123.0

        async def get_cached_recommendations(self, user_id, cache_key):
            return None

        async def get_cached_candidate_products(self, user_id, cache_key):
            return None

        def generate_context_hash(self, context):
            return hashlib.md5(json.dumps(context, sort_keys=True).encode()).hexdigest()

        async def cache_candidate_products(
            self, user_id, cache_key, candidates, user_features=None
        ):
            self.candidate_cache_writes += 1

        async def get_product_metadata_batch(self, product_ids):
            return {
                product_id: {
                    "title": f"Product {product_id}",
                    "price": 10.0,
                    "category": "cat",
                    "brand": "brand",
                    "active": True,
                    "in_stock": True,
                }
                for product_id in product_ids
            }

        def prime_product_metadata_memory_cache(self, metadata):
            return None

        async def store_product_metadata_batch(self, metadata):
            return None

        async def cache_recommendations(
            self, user_id, cache_key, recommendations, user_features=None
        ):
            self.recommendation_cache_writes += 1

        async def log_recommendation_request(self, user_id, count, response_time):
            return None

    class FakeRecommendationEngine:
        loaded_two_tower_version = "two-tower-test"
        loaded_sasrec_version = None
        cf_engine = SimpleNamespace(model_version="two-tower-test")

        async def generate_candidates(
            self,
            user_id,
            content_features=None,
            context=None,
            k_per_source=100,
            include_profile=False,
            user_features=None,
            user_interactions=None,
        ):
            return [
                CandidateProduct(
                    product_id="p1",
                    combined_score=1.0,
                    source="test",
                )
            ], {"path": "fake", "candidate_count": 1}

        async def get_trending_recommendations(self, k):
            return []

    class FakeVectorSearch:
        def get_catalog_version_context(self):
            return {"catalog_version": 1, "last_updated": 1, "product_count": 1}

        async def get_product_metadata_batch(self, product_ids):
            return {}

    class FakeRankingBatcher:
        async def rank_candidates(
            self,
            candidates,
            user_features,
            context,
            k,
            product_metadata_map=None,
            include_profile=False,
            deadline_unix_seconds=None,
        ):
            return [_recommendation("p1", 1.0)], {"path": "fake", "ranked_count": 1}

    class FakeObservability:
        def record_recommendation(self, **kwargs):
            return None

    def schedule_task(task_name, awaitable, timeout_seconds=0.25):
        scheduled_names.append(task_name)
        task = asyncio.create_task(awaitable)
        scheduled_tasks.append(task)
        return task

    feature_store = FakeFeatureStore()
    runtime = SimpleNamespace(
        service_name="recommendation-service",
        active_requests=0,
        handled_requests=0,
        max_active_requests=0,
        observability=FakeObservability(),
        config=SimpleNamespace(
            service_topology_config=SimpleNamespace(max_inflight_recommendations=0),
            recommendation_config=RecommendationConfig(),
            cache_config=SimpleNamespace(
                hot_path_read_timeout_ms=1000,
                candidate_cache_race_timeout_ms=5,
                recommendation_cache_race_timeout_ms=5,
                background_write_timeout_ms=1000,
            ),
            monitoring_config=SimpleNamespace(
                enable_profiling_logs=True,
                profiling_log_min_duration_ms=999999,
            ),
            model_config=SimpleNamespace(ranking_model_path=None),
            vector_config=SimpleNamespace(index_path=None),
        ),
    )
    request = SimpleNamespace(
        state=SimpleNamespace(
            worker_process_id=123,
            worker_active_requests_at_entry=1,
            worker_handled_requests=7,
            request_started_at=time.perf_counter(),
        )
    )

    monkeypatch.setattr(
        recommendation_api_module.app.state, "runtime", runtime, raising=False
    )
    monkeypatch.setattr(recommendation_api_module, "feature_store", feature_store)
    monkeypatch.setattr(
        recommendation_api_module, "recommendation_engine", FakeRecommendationEngine()
    )
    monkeypatch.setattr(recommendation_api_module, "vector_search", FakeVectorSearch())
    monkeypatch.setattr(
        recommendation_api_module, "ranking_batcher", FakeRankingBatcher()
    )
    monkeypatch.setattr(
        recommendation_api_module, "ranking_coordinator_client_pool", None
    )
    monkeypatch.setattr(recommendation_api_module, "ranking_client_pool", None)
    monkeypatch.setattr(
        recommendation_api_module,
        "ranking_model",
        SimpleNamespace(model_version="ranking-test"),
    )
    monkeypatch.setattr(recommendation_api_module, "kafka_manager", None)
    monkeypatch.setattr(
        recommendation_api_module, "_schedule_best_effort_task", schedule_task
    )

    result = await recommendation_api_module.get_recommendations(
        request,
        Response(),
        RecommendationRequest(user_id="u1", content_id="content-1", k=1),
    )
    if scheduled_tasks:
        await asyncio.gather(*scheduled_tasks)
    payload = json.loads(result.body)

    assert payload["recommendations"][0]["product_id"] == "p1"
    assert feature_store.candidate_cache_writes == 0
    assert feature_store.recommendation_cache_writes == 0
    assert "cache_candidate_products" not in scheduled_names
    assert "cache_recommendations" not in scheduled_names


@pytest.mark.asyncio
@pytest.mark.parametrize("context_available", [True, False])
async def test_a_ranking_without_its_multimodal_context_is_not_cached(
    monkeypatch, context_available
):
    # A serving view whose cfmm context is missing is ranked without it; that
    # result must not be served from the recommendation cache afterwards.
    recommendation_api_module._recommendation_singleflight.clear()
    scheduled_tasks = []
    scheduled_names = []
    view = ContentFeatures(
        content_id="content-1",
        visual_embedding=[0.0] * 512,
        heavy_fields_externalized=True,
        artifact_sha256="a" * 64,
    )
    context = {"schema_version": "temporal_multimodal_v2"}

    class FakeFeatureStore:
        def __init__(self):
            self.recommendation_cache_writes = 0

        async def get_user_serving_context(
            self, user_id, sequence_limit=200, cache_default=False
        ):
            return UserFeatures(user_id=user_id, total_interactions=1), {
                **_default_user_sequence_token(),
                "length": 1,
            }

        async def get_content_features(self, content_id):
            return view

        async def get_content_multimodal_context(self, content_id, artifact_sha256):
            return context if context_available else None

        async def get_content_processed_time(self, content_id):
            return 123.0

        async def get_cached_recommendations(self, user_id, cache_key):
            return None

        async def get_cached_candidate_products(self, user_id, cache_key):
            return None

        def generate_context_hash(self, context):
            return hashlib.md5(json.dumps(context, sort_keys=True).encode()).hexdigest()

        async def cache_candidate_products(
            self, user_id, cache_key, candidates, user_features=None
        ):
            return None

        async def get_product_metadata_batch(self, product_ids):
            return {
                product_id: {
                    "title": f"Product {product_id}",
                    "price": 10.0,
                    "category": "cat",
                    "brand": "brand",
                    "active": True,
                    "in_stock": True,
                }
                for product_id in product_ids
            }

        def prime_product_metadata_memory_cache(self, metadata):
            return None

        async def store_product_metadata_batch(self, metadata):
            return None

        async def cache_recommendations(
            self, user_id, cache_key, recommendations, user_features=None
        ):
            self.recommendation_cache_writes += 1

        async def log_recommendation_request(self, user_id, count, response_time):
            return None

    class FakeRecommendationEngine:
        loaded_two_tower_version = "two-tower-test"
        loaded_sasrec_version = None
        cf_engine = SimpleNamespace(model_version="two-tower-test")

        async def generate_candidates(
            self,
            user_id,
            content_features=None,
            context=None,
            k_per_source=100,
            include_profile=False,
            user_features=None,
            user_interactions=None,
        ):
            return [
                CandidateProduct(product_id="p1", combined_score=1.0, source="test")
            ], {"path": "fake", "candidate_count": 1}

        async def get_trending_recommendations(self, k):
            return []

    class FakeVectorSearch:
        def get_catalog_version_context(self):
            return {"catalog_version": 1, "last_updated": 1, "product_count": 1}

        async def get_product_metadata_batch(self, product_ids):
            return {}

    class FakeRankingBatcher:
        context = None

        async def rank_candidates(
            self,
            candidates,
            user_features,
            context,
            k,
            product_metadata_map=None,
            include_profile=False,
            deadline_unix_seconds=None,
        ):
            self.context = context
            return [_recommendation("p1", 1.0)], {"path": "fake", "ranked_count": 1}

    class FakeObservability:
        def __init__(self):
            self.skipped = []

        def record_recommendation(self, **kwargs):
            return None

        def record_trimodal_context_skipped(self, reason):
            self.skipped.append(reason)

        def record_trimodal_payload_bytes(self, byte_count):
            return None

    def schedule_task(task_name, awaitable, timeout_seconds=0.25):
        scheduled_names.append(task_name)
        task = asyncio.create_task(awaitable)
        scheduled_tasks.append(task)
        return task

    feature_store = FakeFeatureStore()
    ranking_batcher = FakeRankingBatcher()
    observability = FakeObservability()
    runtime = SimpleNamespace(
        service_name="recommendation-service",
        active_requests=0,
        handled_requests=0,
        max_active_requests=0,
        observability=observability,
        config=SimpleNamespace(
            service_topology_config=SimpleNamespace(max_inflight_recommendations=0),
            recommendation_config=RecommendationConfig(),
            ranking_config=SimpleNamespace(trimodal_enabled=True),
            cache_config=SimpleNamespace(
                hot_path_read_timeout_ms=1000,
                candidate_cache_race_timeout_ms=5,
                recommendation_cache_race_timeout_ms=5,
                background_write_timeout_ms=1000,
            ),
            monitoring_config=SimpleNamespace(
                enable_profiling_logs=True,
                profiling_log_min_duration_ms=999999,
            ),
            model_config=SimpleNamespace(ranking_model_path=None),
            vector_config=SimpleNamespace(index_path=None),
        ),
    )
    request = SimpleNamespace(
        state=SimpleNamespace(
            worker_process_id=123,
            worker_active_requests_at_entry=1,
            worker_handled_requests=7,
            request_started_at=time.perf_counter(),
        )
    )

    monkeypatch.setattr(
        recommendation_api_module.app.state, "runtime", runtime, raising=False
    )
    monkeypatch.setattr(recommendation_api_module, "feature_store", feature_store)
    monkeypatch.setattr(recommendation_api_module, "content_feature_rehydrator", None)
    monkeypatch.setattr(
        recommendation_api_module, "recommendation_engine", FakeRecommendationEngine()
    )
    monkeypatch.setattr(recommendation_api_module, "vector_search", FakeVectorSearch())
    monkeypatch.setattr(recommendation_api_module, "ranking_batcher", ranking_batcher)
    monkeypatch.setattr(
        recommendation_api_module, "ranking_coordinator_client_pool", None
    )
    monkeypatch.setattr(recommendation_api_module, "ranking_client_pool", None)
    monkeypatch.setattr(
        recommendation_api_module,
        "ranking_model",
        SimpleNamespace(model_version="ranking-test"),
    )
    monkeypatch.setattr(recommendation_api_module, "kafka_manager", None)
    monkeypatch.setattr(
        recommendation_api_module, "_schedule_best_effort_task", schedule_task
    )

    result = await recommendation_api_module.get_recommendations(
        request,
        Response(),
        RecommendationRequest(user_id="u1", content_id="content-1", k=1),
    )
    if scheduled_tasks:
        await asyncio.gather(*scheduled_tasks)
    payload = json.loads(result.body)

    assert payload["recommendations"][0]["product_id"] == "p1"
    if context_available:
        assert ranking_batcher.context["temporal_multimodal"] == context
        assert feature_store.recommendation_cache_writes == 1
    else:
        assert "temporal_multimodal" not in ranking_batcher.context
        assert observability.skipped == ["multimodal_context_missing"]
        assert feature_store.recommendation_cache_writes == 0
        assert "cache_recommendations" not in scheduled_names


@pytest.mark.asyncio
async def test_user_sequence_token_timeout_falls_back_without_failing_request():
    async def slow_read():
        await asyncio.sleep(0.05)
        return {"length": 1}

    runtime = SimpleNamespace(
        config=SimpleNamespace(cache_config=SimpleNamespace(hot_path_read_timeout_ms=1))
    )

    result = await _bounded_hot_path_read(
        runtime,
        "user_sequence_token",
        slow_read(),
        _default_user_sequence_token(),
    )

    assert result == _default_user_sequence_token()


@pytest.mark.asyncio
async def test_candidate_cache_race_timeout_does_not_block_live_generation():
    async def slow_candidate_cache():
        await asyncio.sleep(0.05)
        return [CandidateProduct(product_id="cached", source="cache")]

    runtime = SimpleNamespace(
        config=SimpleNamespace(
            cache_config=SimpleNamespace(candidate_cache_race_timeout_ms=1)
        )
    )
    task = asyncio.create_task(slow_candidate_cache())

    candidates, elapsed_ms = await _await_candidate_cache_race(runtime, task)

    assert candidates is None
    assert elapsed_ms < 25
    assert task.cancelled()


@pytest.mark.asyncio
async def test_recommendation_cache_race_timeout_does_not_block_live_generation():
    async def slow_recommendation_cache():
        await asyncio.sleep(0.05)
        return [{"product_id": "cached"}]

    runtime = SimpleNamespace(
        config=SimpleNamespace(
            cache_config=SimpleNamespace(recommendation_cache_race_timeout_ms=1)
        )
    )
    task = asyncio.create_task(slow_recommendation_cache())

    cached, elapsed_ms = await _await_recommendation_cache_race(runtime, task)

    assert cached is None
    assert elapsed_ms < 25
    assert task.cancelled()


@pytest.mark.asyncio
async def test_best_effort_queue_full_drops_without_blocking_response_path():
    async def noop():
        return None

    class FakeObservability:
        def __init__(self):
            self.records = []
            self.depths = []

        def record_best_effort_task(self, task, status):
            self.records.append((task, status))

        def set_best_effort_queue_depth(self, depth):
            self.depths.append(depth)

    observability = FakeObservability()
    runtime = SimpleNamespace(
        observability=observability,
        config=SimpleNamespace(
            cache_config=SimpleNamespace(
                background_task_queue_size=1,
                background_task_worker_count=1,
            )
        ),
    )
    queue = _BestEffortTaskQueue(runtime)

    assert queue.enqueue("cache_recommendations", noop(), 0.1) is True
    assert queue.enqueue("cache_recommendations", noop(), 0.1) is False
    await queue.close()

    assert ("cache_recommendations", "enqueued") in observability.records
    assert ("cache_recommendations", "dropped_queue_full") in observability.records


def test_filter_recommendable_candidates_drops_unavailable_inventory():
    candidates = [
        CandidateProduct(product_id="active", source="test"),
        CandidateProduct(product_id="oos", source="test"),
        CandidateProduct(product_id="inactive", source="test"),
        CandidateProduct(product_id="deleted", source="test"),
        CandidateProduct(product_id="unknown", source="test"),
    ]
    metadata = {
        "active": {"in_stock": True, "active": True},
        "oos": {"in_stock": False, "active": True},
        "inactive": {"in_stock": True, "active": False},
        "deleted": {"deleted": True},
    }

    filtered = _filter_recommendable_candidates(candidates, metadata)

    assert [candidate.product_id for candidate in filtered] == ["active", "unknown"]


def test_catalog_version_context_uses_vector_search_catalog_token(monkeypatch):
    class FakeVectorSearch:
        def get_catalog_version_context(self):
            return {
                "catalog_version": 123,
                "last_updated": 100,
                "product_count": 2,
            }

    monkeypatch.setattr(recommendation_api_module, "vector_search", FakeVectorSearch())

    assert _catalog_serving_version_context() == {
        "catalog_version": 123,
        "last_updated": 100,
        "product_count": 2,
    }


def test_serving_version_context_includes_sasrec_versions(monkeypatch, tmp_path):
    checkpoint = tmp_path / "sasrec.pt"
    vocab = tmp_path / "sasrec_vocab.json"
    swing_index = tmp_path / "swing_itemcf.json.gz"
    checkpoint.write_bytes(b"checkpoint")
    vocab.write_text("{}", encoding="utf-8")
    swing_index.write_bytes(b"swing")

    runtime = SimpleNamespace(
        config=SimpleNamespace(
            model_config=SimpleNamespace(
                ranking_model_path=str(tmp_path / "ranking.pt")
            ),
            vector_config=SimpleNamespace(index_path=str(tmp_path / "vector.faiss")),
            recommendation_config=SimpleNamespace(
                sasrec_checkpoint_path=str(checkpoint),
                sasrec_vocab_path=str(vocab),
                swing_itemcf_index_path=str(swing_index),
            ),
        )
    )

    monkeypatch.setattr(
        recommendation_api_module,
        "recommendation_engine",
        SimpleNamespace(
            loaded_two_tower_version="two-tower-1",
            loaded_sasrec_version="sasrec-1",
            loaded_swing_itemcf_version="swing-1",
            cf_engine=SimpleNamespace(model_version="two-tower-1"),
            swing_itemcf_engine=SimpleNamespace(model_version="swing-1"),
        ),
    )
    monkeypatch.setattr(
        recommendation_api_module,
        "ranking_model",
        SimpleNamespace(model_version="ranking-1"),
    )
    monkeypatch.setattr(
        recommendation_api_module,
        "vector_search",
        SimpleNamespace(
            get_catalog_version_context=lambda: {
                "catalog_version": 1,
                "last_updated": 1,
                "product_count": 1,
            }
        ),
    )

    context = _serving_version_context(runtime)

    assert context["sasrec_model"] == "sasrec-1"
    assert context["sasrec_checkpoint_mtime"] is not None
    assert context["sasrec_vocab_mtime"] is not None
    assert context["swing_itemcf_model"] == "swing-1"
    assert context["swing_itemcf_index_mtime"] is not None


def test_serving_version_context_reuses_cached_file_mtimes(monkeypatch, tmp_path):
    ranking_path = tmp_path / "ranking.pt"
    vector_path = tmp_path / "vector.faiss"
    sasrec_path = tmp_path / "sasrec.pt"
    vocab_path = tmp_path / "sasrec_vocab.json"
    swing_index_path = tmp_path / "swing_itemcf.json.gz"
    runtime = SimpleNamespace(
        config=SimpleNamespace(
            model_config=SimpleNamespace(ranking_model_path=str(ranking_path)),
            vector_config=SimpleNamespace(index_path=str(vector_path)),
            recommendation_config=SimpleNamespace(
                sasrec_checkpoint_path=str(sasrec_path),
                sasrec_vocab_path=str(vocab_path),
                swing_itemcf_index_path=str(swing_index_path),
            ),
        )
    )
    calls = {"count": 0}

    def fake_mtime(path):
        calls["count"] += 1
        return calls["count"]

    monkeypatch.setattr(recommendation_api_module, "_safe_file_mtime", fake_mtime)
    monkeypatch.setattr(recommendation_api_module, "recommendation_engine", None)
    monkeypatch.setattr(recommendation_api_module, "ranking_model", None)
    monkeypatch.setattr(recommendation_api_module, "vector_search", None)

    _refresh_serving_version_context(runtime)
    first = _serving_version_context(runtime)
    second = _serving_version_context(runtime)

    assert first == second
    assert calls["count"] == 5


@pytest.mark.asyncio
async def test_recommendation_singleflight_joiner_receives_owner_result():
    key = "test-singleflight-key"
    owner_future, owns = await _join_or_create_recommendation_singleflight(key)
    joined_future, joined_owns = await _join_or_create_recommendation_singleflight(key)

    assert owns is True
    assert joined_owns is False
    assert joined_future is owner_future

    await _resolve_recommendation_singleflight(
        key,
        owner_future,
        result={"recommendations": ["p1"], "total_candidates": 1},
    )

    assert await joined_future == {"recommendations": ["p1"], "total_candidates": 1}


def test_two_tower_user_embedding_cache_key_keeps_time_and_feature_freshness():
    class FakeVectorSearch:
        embedding_dim = 128

    engine = TwoTowerRetrievalEngine(
        RecommendationConfig(user_embedding_cache_time_bucket_seconds=1.0),
        FakeVectorSearch(),
    )
    engine.model_version = "two-tower-1"
    features = {
        "total_interactions": 1,
        "last_active": 100.0,
        "preferred_categories": ["cat"],
    }

    same_bucket = engine._user_embedding_cache_key("u1", features, current_time=1000.4)
    same_bucket_again = engine._user_embedding_cache_key(
        "u1", features, current_time=1000.8
    )
    next_bucket = engine._user_embedding_cache_key("u1", features, current_time=1001.1)
    changed_features = engine._user_embedding_cache_key(
        "u1",
        {**features, "total_interactions": 2},
        current_time=1000.4,
    )

    assert same_bucket == same_bucket_again
    assert same_bucket != next_bucket
    assert same_bucket != changed_features


def test_two_tower_user_embedding_cache_reuses_same_fresh_key():
    class FakeVectorSearch:
        embedding_dim = 128

    class FakeTrainer:
        def __init__(self):
            self.calls = 0

        def encode_user(self, user_id, user_features, current_time=None):
            self.calls += 1
            return np.array([self.calls, current_time], dtype=np.float32)

    engine = TwoTowerRetrievalEngine(
        RecommendationConfig(user_embedding_cache_size=10),
        FakeVectorSearch(),
    )
    trainer = FakeTrainer()
    engine.trainer = trainer
    engine.model_version = "two-tower-1"

    first = engine._get_user_embedding("u1", {"last_active": 100.0}, 1000.0)
    second = engine._get_user_embedding("u1", {"last_active": 100.0}, 1000.0)

    np.testing.assert_allclose(first, second)
    assert trainer.calls == 1


@pytest.mark.asyncio
async def test_ranking_history_embeddings_reject_old_checkpoint_schema(tmp_path):
    old_ranking = RankingModel(RankingConfig(hidden_dims=[8]))
    await old_ranking.load_model()
    checkpoint_path = tmp_path / "ranking-old.pt"
    torch.save(
        {
            "model_state_dict": old_ranking.model.state_dict(),
            "config": {
                "architecture": "dcn",
                "hidden_dims": [8],
                "input_dim": 28,
                "feature_schema_version": "ranking_v1_30",
            },
        },
        checkpoint_path,
    )

    history_ranking = RankingModel(
        RankingConfig(
            hidden_dims=[8],
            history_embeddings_enabled=True,
            history_embedding_dim=2,
        )
    )
    with pytest.raises(RuntimeError, match="freshly trained v2 checkpoint"):
        await history_ranking.load_model(str(checkpoint_path))


@pytest.mark.asyncio
async def test_ranking_load_model_keeps_existing_model_when_checkpoint_load_fails(
    tmp_path,
    monkeypatch,
):
    ranking = RankingModel(RankingConfig(hidden_dims=[8]))
    await ranking.load_model()
    existing_model = ranking.model
    existing_optimizer = ranking.optimizer
    checkpoint_path = tmp_path / "ranking.pt"
    torch.save(
        {
            "model_state_dict": {},
            "config": {"architecture": "mlp", "hidden_dims": [8]},
        },
        checkpoint_path,
    )

    def fail_load(model, state_dict):
        raise RuntimeError("partial load")

    monkeypatch.setattr(
        ranking,
        "_load_shape_compatible_state_dict_into_model",
        fail_load,
    )

    with pytest.raises(RuntimeError, match="partial load"):
        await ranking.load_model(str(checkpoint_path))

    assert ranking.model is existing_model
    assert ranking.optimizer is existing_optimizer


@pytest.mark.asyncio
async def test_pit_shadow_training_skips_without_dataset_uri():
    class Reader:
        async def read(self, _uri):
            raise AssertionError("reader must not be called without a dataset URI")

    service = object.__new__(ModelTrainerService)
    service.config = SimpleNamespace(
        feature_lake_config=SimpleNamespace(ranking_pit_dataset_uri=None),
        ranking_config=SimpleNamespace(training_min_samples=1),
    )
    service.pit_dataset_reader = Reader()
    service.artifact_manager = FakeTrainerArtifactManager()
    service.observability = FakeTrainerObservability()

    await service._train_pit_shadow_model(trigger="scheduled")

    assert service.observability.runs == [
        ("scheduled_pit_shadow", "skipped_no_dataset_uri", 0.0)
    ]
