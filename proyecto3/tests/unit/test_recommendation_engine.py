from backend.infrastructure.profile_repository import LocalProfileRepository
from backend.recommendation.engine import RecommendationEngine, select_top_bottom
from pipeline.indexing.schema import DestinationProfile, ProfileEvidence, ProfileFeature


def _destination(destination_id: str, town: str) -> DestinationProfile:
    return DestinationProfile(
        destination_id=destination_id, town_id=town, town_name=town, region="Jalisco",
        region_name="Jalisco", n_reviews=10, polarity_mean=4, polarity_std=1,
        pol_1_pct=0, pol_2_pct=0, pol_3_pct=0, pol_4_pct=0, pol_5_pct=100,
        hotel_count=1, hotel_pct=10, restaurant_count=1, restaurant_pct=10,
        attractive_count=1, attractive_pct=10,
    )


def _beach(destination_id: str, town: str, assertion: str) -> tuple[ProfileFeature, ProfileEvidence]:
    affirmed = int(assertion == "affirmed")
    negated = int(assertion == "negated")
    ambiguous = int(assertion == "ambiguous")
    feature = ProfileFeature(
        destination_id=destination_id, town_id=town, feature_id="paisaje:playa",
        feature_category="paisaje", feature_value="playa", extraction_method="test",
        affirmative_review_count=affirmed, negated_review_count=negated,
        ambiguous_review_count=ambiguous, selected_evidence_count=1,
        affirmative_prevalence=0.1 if affirmed else 0, negated_prevalence=0.1 if negated else 0,
        bayesian_prior=0.1, adjusted_score=0.5 if affirmed else None,
        support_status="supported" if affirmed else "unknown",
    )
    evidence = ProfileEvidence(
        destination_id=destination_id, feature_id="paisaje:playa", doc_id=f"{town}-doc",
        town_id=town, polarity=5, assertion=assertion, matched_terms="playa",
        text_snippet=f"Evidencia {assertion} de playa en {town}.",
    )
    return feature, evidence


def _query(polarity="positive"):
    return {
        "schema_version": "1.0", "original_query": "Quiero playas.",
        "preferences": [{"id": "p1", "category": "paisaje", "attribute": "playa",
                         "polarity": polarity, "requirement": "flexible", "weight": 1.0,
                         "original_text": "playas"}],
        "locations": [], "excluded_destinations": [], "unresolved": [],
    }


def test_positive_evidence_is_explained_and_unknown_is_not_zero():
    repo = LocalProfileRepository()
    destinations = [_destination("dest_001", "A"), _destination("dest_002", "B")]
    repo.upsert_destinations(destinations)
    feature, evidence = _beach("dest_001", "A", "affirmed")
    repo.upsert_features([feature])
    repo.upsert_evidences([evidence])

    result = RecommendationEngine(repo).recommend(_query())
    assert [x["destination_id"] for x in result["top"]] == ["dest_001"]
    assert result["top"][0]["evidence"][0]["text"] == evidence.text_snippet
    assert result["top"][0]["compatibility"] == 0.5
    assert "No hay evidencia suficiente" in result["warnings"][0]


def test_bottom_uses_demonstrated_conflict_and_not_missing_evidence():
    repo = LocalProfileRepository()
    repo.upsert_destinations([_destination("dest_001", "A"), _destination("dest_002", "B")])
    feature, evidence = _beach("dest_001", "A", "affirmed")
    repo.upsert_features([feature])
    repo.upsert_evidences([evidence])

    result = RecommendationEngine(repo).recommend(_query("negative"))
    assert result["top"] == []
    assert [x["destination_id"] for x in result["bottom"]] == ["dest_001"]
    assert result["bottom"][0]["evidence"][0]["assertion"] == "affirmed"
    assert "No hay evidencia suficiente" in result["warnings"][0]


def test_selector_limits_lists_and_keeps_top_bottom_disjoint():
    scored = [
        {"destination_id": f"dest_{i:03d}", "eligibility": "eligible",
         "compatibility": 0.9 - i / 100, "incompatibility": 0.8 - i / 100,
         "coverage": 1.0, "evidence": []}
        for i in range(1, 9)
    ]
    result = select_top_bottom(scored)
    assert len(result["top"]) == len(result["bottom"]) == 5
    assert {x["destination_id"] for x in result["top"]}.isdisjoint(
        x["destination_id"] for x in result["bottom"]
    )
