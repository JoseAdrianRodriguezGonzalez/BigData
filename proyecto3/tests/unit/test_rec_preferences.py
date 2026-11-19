import json
from copy import deepcopy
from pathlib import Path

from backend.recommendation.preferences import validate_preferences


ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = ROOT / "backend/recommendation/preferences.example.json"
FACTS = ROOT / "backend/recommendation/destination_facts.template.json"


def example():
    return json.loads(EXAMPLE.read_text(encoding="utf-8"))


def test_known_features_and_unresolved_expression_can_proceed():
    result = validate_preferences(EXAMPLE.read_text(encoding="utf-8"))
    assert result["status"] == "ready"
    assert {f"{p['category']}:{p['attribute']}" for p in result["preferences"]} == {
        "paisaje:playa", "clima:calido"
    }
    assert result["unresolved"][0]["original_text"] == "chidas"


def test_unknown_feature_stays_unresolved_without_guessing():
    payload = example()
    payload["preferences"][0]["attribute"] = "inventada"
    result = validate_preferences(payload)
    assert result["status"] == "ready"
    assert len(result["preferences"]) == 1
    assert result["unresolved"][-1]["original_text"] == "playas"


def test_only_unknown_expression_needs_clarification():
    payload = example()
    payload["preferences"] = []
    assert validate_preferences(payload)["status"] == "needs_clarification"


def test_invalid_json_and_fabricated_original_text_fail_closed():
    assert validate_preferences("{")["status"] == "invalid"
    payload = example()
    payload["preferences"][0]["original_text"] = "bosques"
    result = validate_preferences(payload)
    assert result["status"] == "invalid"
    assert result["preferences"] == []


def test_conflicting_polarity_requires_clarification():
    payload = example()
    other = deepcopy(payload["preferences"][0])
    other.update(id="p3", polarity="negative")
    payload["preferences"].append(other)
    assert validate_preferences(payload)["status"] == "needs_clarification"


def test_repeated_preference_with_different_obligation_needs_clarification():
    payload = example()
    other = deepcopy(payload["preferences"][0])
    other.update(id="p3", requirement="mandatory")
    payload["preferences"].append(other)
    assert validate_preferences(payload)["status"] == "needs_clarification"


def test_invalid_weight_does_not_become_scoring_signal():
    payload = example()
    payload["preferences"][0]["weight"] = True
    result = validate_preferences(payload)
    assert result["status"] == "invalid"
    assert result["preferences"] == []


def test_location_and_exclusion_are_not_feature_preferences():
    payload = example()
    payload["original_query"] += " en Jalisco, sin Tulum"
    payload["locations"] = [{"region": "Jalisco", "requirement": "mandatory", "original_text": "Jalisco"}]
    payload["excluded_destinations"] = [{"destination_id": "dest_036", "original_text": "Tulum"}]
    result = validate_preferences(payload)
    assert result["status"] == "ready"
    assert result["excluded_destinations"][0]["destination_id"] == "dest_036"


def test_initial_fact_template_has_no_unverified_tourist_claims():
    data = json.loads(FACTS.read_text(encoding="utf-8"))
    assert len(data["destinations"]) == 10
    assert len({d["destination_id"] for d in data["destinations"]}) == 10
    assert all(not d["facts"] for d in data["destinations"])
