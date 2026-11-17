import json
from pathlib import Path

import pytest

from backend.interpretation.normalizer import PreferenceNormalizer
from backend.recommendation.preferences import validate_preferences
from experiments.llm02_graph_evaluation import materialize_clause_graph, materialize_graph, materialize_scoped_graph, compare_contract

CASES = json.loads((Path(__file__).parents[1] / "fixtures/llm02_graph_cases.json").read_text())["cases"]


@pytest.fixture(scope="module")
def normalizer():
    return PreferenceNormalizer()


@pytest.mark.parametrize("case", CASES, ids=lambda c: c["id"])
def test_controlled_graph_converts_to_real_rec_contract(case, normalizer):
    result = normalizer.normalize(case["query"], materialize_graph(case))
    assert compare_contract(case, result) == []
    assert validate_preferences(result["contract"])["status"] != "invalid"
    assert set(result["contract"]) == {"schema_version", "original_query", "preferences", "locations", "excluded_destinations", "unresolved"}


def test_invalid_graph_does_not_produce_scoring_preferences(normalizer):
    result = normalizer.normalize("bosque", {"nodes": [], "edges": [{"source": "x"}]})
    assert result["status"] == "invalid"
    assert result["contract"] is None


@pytest.mark.parametrize("case", CASES, ids=lambda c: c["id"])
def test_controlled_v2_clause_graph_converts_to_the_same_rec_contract(case, normalizer):
    result = normalizer.normalize_clause_graph(case["query"], materialize_clause_graph(case))
    assert compare_contract(case, result) == []
    assert result["clause_graph"] is not None


@pytest.mark.parametrize("case", CASES, ids=lambda c: c["id"])
def test_controlled_v11_scoped_graph_converts_to_the_same_rec_contract(case, normalizer):
    result = normalizer.normalize_scoped_graph(case["query"], materialize_scoped_graph(case))
    assert compare_contract(case, result) == []
    assert result["scoped_graph"] is not None


def test_tulum_id_uses_rec_catalog_and_original_spelling(normalizer):
    case = next(c for c in CASES if c["id"] == "g09")
    result = normalizer.normalize(case["query"], materialize_graph(case))
    assert result["contract"]["excluded_destinations"] == [{"destination_id": "dest_036", "original_text": "tulum"}]


def test_compound_condition_is_not_simplified_to_bag_of_features(normalizer):
    case = next(c for c in CASES if c["id"] == "g16")
    result = normalizer.normalize(case["query"], materialize_graph(case))
    assert result["contract"]["preferences"] == []
    assert "hotel cerca de la playa" in result["contract"]["unresolved"][0]["original_text"]


@pytest.mark.parametrize("query,kind,text", [
    ("Necesito teletransportación y quiero bosque", "want", "teletransportación"),
    ("Necesito Marte y quiero bosque", "location", "Marte"),
])
def test_unrepresentable_mandatory_constraint_requires_clarification_even_with_other_signals(normalizer, query, kind, text):
    case = {"nodes": [[kind, text], ["mandatory", "Necesito"], ["want", "bosque"]],
            "edges": [["modifies", 1, 0, "Necesito " + text]]}
    result = normalizer.normalize(query, materialize_graph(case))
    assert result["status"] == "needs_clarification"
    assert any(x["original_text"] == "Necesito " + text for x in result["contract"]["unresolved"])
    assert result["contract"]["preferences"][0]["attribute"] == "bosque"


def test_unrepresentable_mandatory_proximity_is_not_silently_optional(normalizer):
    query = "Necesito hotel cerca de la playa y quiero bosque"
    case = {"nodes": [["want", "hotel", "hotel cerca de la playa"], ["entity", "playa"],
                      ["mandatory", "Necesito"], ["want", "bosque"]],
            "edges": [["near", 0, 1, "hotel cerca de la playa"], ["modifies", 2, 0, "Necesito hotel cerca de la playa"]]}
    result = normalizer.normalize(query, materialize_graph(case))
    assert result["status"] == "needs_clarification"
    assert result["validation"]["status"] == "ready"
    # Consumidores deben respetar el status de interpretación, no solo REC.
    assert result["contract"]["preferences"][0]["attribute"] == "bosque"
