import json
from pathlib import Path

import pytest

from backend.interpretation.normalizer import PreferenceNormalizer
from backend.recommendation.preferences import validate_preferences
from experiments.llm02_graph_evaluation import materialize_graph, compare_contract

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


def test_tulum_id_uses_rec_catalog_and_original_spelling(normalizer):
    case = next(c for c in CASES if c["id"] == "g09")
    result = normalizer.normalize(case["query"], materialize_graph(case))
    assert result["contract"]["excluded_destinations"] == [{"destination_id": "dest_036", "original_text": "tulum"}]


def test_compound_condition_is_not_simplified_to_bag_of_features(normalizer):
    case = next(c for c in CASES if c["id"] == "g16")
    result = normalizer.normalize(case["query"], materialize_graph(case))
    assert result["contract"]["preferences"] == []
    assert "hotel cerca de la playa" in result["contract"]["unresolved"][0]["original_text"]
