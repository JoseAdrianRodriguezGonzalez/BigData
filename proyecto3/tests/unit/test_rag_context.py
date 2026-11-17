import copy

import pytest

from backend.rag.context import ContextContractError, EvidenceContextBuilder
from backend.rag.evidence import EvidenceCatalog


def _catalog():
    return EvidenceCatalog([
        {
            "id": "ev-playa",
            "entity_type": "evidence",
            "score": 0.91,
            "content": "La reseña menciona una playa limpia.",
            "metadata": {"destination_id": "dest_001", "feature_id": "paisaje:playa"},
        },
        {
            "id": "ev-ruido",
            "entity_type": "evidence",
            "score": 0.73,
            "content": "La reseña reporta ruido nocturno.",
            "metadata": {"destination_id": "dest_002", "feature_id": "ambiente:ruido"},
        },
    ])


def _preference(preference_id, feature_id, evidence):
    return {
        "preference_id": preference_id,
        "feature_id": feature_id,
        "original_text": feature_id.split(":", 1)[1],
        "polarity": "positive",
        "requirement": "flexible",
        "status": "compatible_evidence",
        "evidence": evidence,
    }


def _recommendation():
    return {
        "status": "ready",
        "original_query": "Quiero una playa limpia.",
        "warnings": ["Top parcial"],
        "top": [{
            "destination_id": "dest_001",
            "town_id": "town_001",
            "town_name": "Ejemplo",
            "region": "Yucatán",
            "eligibility": "eligible",
            "compatibility": 0.9,
            "incompatibility": None,
            "coverage": 1.0,
            "constraint_results": [],
            "preference_results": [_preference(
                "p1", "paisaje:playa", [{"doc_id": "ev-playa", "assertion": "affirmed"}]
            )],
        }],
        "bottom": [{
            "destination_id": "dest_002",
            "town_name": "Otro",
            "eligibility": "eligible",
            "compatibility": None,
            "incompatibility": 0.8,
            "coverage": 1.0,
            "constraint_results": [],
            "preference_results": [_preference(
                "p2", "ambiente:ruido", [{"doc_id": "ev-ruido", "assertion": "affirmed"}]
            )],
        }],
    }


def test_context_keeps_rec_order_scores_and_source_relationships_without_mutating_input():
    recommendation = _recommendation()
    original = copy.deepcopy(recommendation)

    result = EvidenceContextBuilder().build(recommendation, _catalog())

    assert [(item["ranking"], item["destination_id"]) for item in result["destinations"]] == [
        ("top", "dest_001"), ("bottom", "dest_002")
    ]
    top = result["destinations"][0]
    assert top["rec_scores"]["compatibility"] == 0.9
    assert top["preferences"][0]["evidence_ids"] == ["ev-playa"]
    assert top["evidences"][0]["preference_ids"] == ["p1"]
    assert top["evidences"][0]["text"] == "La reseña menciona una playa limpia."
    assert recommendation == original


def test_context_keeps_missing_reference_visible_without_using_rec_snippet_as_source_text():
    recommendation = _recommendation()
    recommendation["top"][0]["preference_results"][0]["evidence"].append({
        "doc_id": "ev-not-returned", "assertion": "affirmed", "text": "No usar como fuente",
    })

    result = EvidenceContextBuilder().build(recommendation, _catalog())

    assert result["destinations"][0]["missing_evidence"] == [{
        "source_id": "ev-not-returned", "preference_id": "p1", "reason": "not_returned_by_ml",
    }]
    assert "No usar como fuente" not in str(result)


def test_context_rejects_evidence_from_another_destination():
    recommendation = _recommendation()
    recommendation["top"][0]["preference_results"][0]["evidence"] = [
        {"doc_id": "ev-ruido", "assertion": "affirmed"}
    ]

    with pytest.raises(ContextContractError, match="no pertenece"):
        EvidenceContextBuilder().build(recommendation, _catalog())


def test_context_resolves_rec_doc_id_to_ml_compound_source_id():
    recommendation = _recommendation()
    recommendation["top"][0]["preference_results"][0]["evidence"] = [
        {"doc_id": "review_42", "assertion": "affirmed"}
    ]
    catalog = EvidenceCatalog([{
        "id": "dest_001::paisaje:playa::review_42",
        "entity_type": "evidence",
        "score": 0.9,
        "content": "Texto de la reseña.",
        "metadata": {
            "destination_id": "dest_001",
            "feature_id": "paisaje:playa",
            "doc_id": "review_42",
        },
    }])

    result = EvidenceContextBuilder().build(recommendation, catalog)

    assert result["destinations"][0]["preferences"][0]["evidence_ids"] == [
        "dest_001::paisaje:playa::review_42"
    ]


def test_context_stops_when_rec_is_not_ready():
    result = EvidenceContextBuilder().build({
        "status": "needs_clarification", "original_query": "No sé", "warnings": ["Aclarar"],
    }, _catalog())

    assert result["destinations"] == []
    assert result["status"] == "needs_clarification"
