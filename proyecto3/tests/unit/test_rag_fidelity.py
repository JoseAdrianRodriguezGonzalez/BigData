import json
from pathlib import Path

import pytest

from backend.rag.fidelity import (
    FidelityAuditor,
    FidelityContractError,
    evaluate_cases,
    summarize_audits,
)


def _destination(ranking="top"):
    return {
        "destination_id": "dest_001", "ranking": ranking,
        "preferences": [
            {"preference_id": "p_beach", "evidence_ids": ["ev_beach"]},
            {"preference_id": "p_quiet", "evidence_ids": ["ev_noise"]},
        ],
        "evidences": [
            {"source_id": "ev_beach", "preference_ids": ["p_beach"], "assertions": ["affirmed"]},
            {"source_id": "ev_noise", "preference_ids": ["p_quiet"], "assertions": ["negated"]},
        ],
    }


def _explanation(claims, ranking="top", text="La playa es tranquila."):
    return {"destination_id": "dest_001", "ranking": ranking, "explanation": text, "claims": claims}


def test_auditor_accepts_annotated_supported_claim():
    result = FidelityAuditor().audit(_destination(), _explanation([{
        "text": "La playa es tranquila.", "preference_id": "p_beach",
        "evidence_ids": ["ev_beach"], "status": "supported",
    }]), {"claims": [{"verdict": "supported"}]})
    assert result["claim_findings"][0]["automatic_verdict"] == "supported"
    assert result["untraced_explanation_sentences"] == []


def test_auditor_detects_evidence_assigned_to_another_preference():
    result = FidelityAuditor().audit(_destination(), _explanation([{
        "text": "Hay playa tranquila.", "preference_id": "p_quiet",
        "evidence_ids": ["ev_beach"], "status": "supported",
    }]), {"claims": [{"verdict": "unsupported"}]})
    assert result["claim_findings"][0]["automatic_verdict"] == "unsupported"
    assert "evidence_for_other_preference" in result["claim_findings"][0]["reasons"]


def test_auditor_marks_negated_evidence_for_semantic_review():
    result = FidelityAuditor().audit(_destination(), _explanation([{
        "text": "El destino es silencioso.", "preference_id": "p_quiet",
        "evidence_ids": ["ev_noise"], "status": "supported",
    }]), {"claims": [{"verdict": "contradicted"}]})
    assert result["claim_findings"][0]["automatic_verdict"] == "supported"
    assert "negated_evidence_requires_semantic_review" in result["claim_findings"][0]["reasons"]


def test_annotation_records_invented_attribute_not_detectable_by_ids():
    result = FidelityAuditor().audit(_destination(), _explanation([{
        "text": "La playa tiene club privado.", "preference_id": "p_beach",
        "evidence_ids": ["ev_beach"], "status": "supported",
    }]), {"claims": [{"verdict": "unsupported"}]})
    finding = result["claim_findings"][0]
    assert finding["automatic_verdict"] == "supported"
    assert finding["verdict"] == "unsupported"
    assert "semantic_annotation_differs" in finding["reasons"]


def test_summary_separates_top_and_bottom_metrics():
    auditor = FidelityAuditor()
    top = auditor.audit(_destination(), _explanation([{
        "text": "La playa es tranquila.", "preference_id": "p_beach",
        "evidence_ids": ["ev_beach"], "status": "supported",
    }]), {"claims": [{"verdict": "supported"}]})
    bottom_destination = _destination("bottom")
    bottom = auditor.audit(bottom_destination, _explanation([{
        "text": "El destino es silencioso.", "preference_id": "p_quiet",
        "evidence_ids": ["ev_noise"], "status": "supported",
    }], ranking="bottom", text="El destino es silencioso."), {"claims": [{"verdict": "contradicted"}]})
    summary = summarize_audits([top, bottom])
    assert summary["top"]["grounded_ratio"] == 1.0
    assert summary["bottom"]["contradicted_claims"] == 1


def test_auditor_requires_an_annotation_for_each_claim():
    with pytest.raises(FidelityContractError, match="anotación"):
        FidelityAuditor().audit(_destination(), _explanation([{
            "text": "La playa es tranquila.", "preference_id": "p_beach",
            "evidence_ids": ["ev_beach"], "status": "supported",
        }]))


def test_annotated_fixture_reports_top_and_bottom_fidelity_metrics():
    fixture_path = Path(__file__).parents[1] / "fixtures" / "rag04_fidelity_cases.json"
    report = evaluate_cases(json.loads(fixture_path.read_text(encoding="utf-8"))["cases"])
    assert report["metrics"]["top"] == {
        "destinations": 2, "total_claims": 2, "supported_claims": 1,
        "unsupported_claims": 1, "contradicted_claims": 0,
        "unverifiable_claims": 0, "grounded_ratio": 0.5,
        "untraced_explanation_sentences": 0,
        "error_categories": {"invented_attribute": 1},
    }
    assert report["metrics"]["bottom"]["contradicted_claims"] == 1
    assert report["metrics"]["bottom"]["error_categories"] == {"polarity_error": 1}
