from copy import deepcopy

from backend.rag.budget import ContextBudget
from backend.rag.pipeline import RagPipeline


def _rec(status="ready"):
    return {
        "status": status, "original_query": "Quiero playa", "warnings": [],
        "top": [{"destination_id": "dest_001", "town_name": "Ejemplo", "compatibility": 1.0,
                 "incompatibility": 0.0, "coverage": 1.0, "eligibility": "eligible",
                 "preference_results": [{"preference_id": "p1", "feature_id": "paisaje:playa",
                     "original_text": "playa", "polarity": "positive", "requirement": "flexible",
                     "status": "compatible_evidence", "evidence": [{"doc_id": "ev1", "assertion": "affirmed"}]}]}],
        "bottom": [],
    }


def _ml():
    return {"results": {"destinations": [{"features": [{"evidence": [{
        "id": "dest_001::paisaje:playa::ev1", "entity_type": "evidence", "score": 0.9,
        "content": "Hay playa tranquila.", "metadata": {"doc_id": "ev1", "destination_id": "dest_001", "feature_id": "paisaje:playa"},
    }]}]}]}}


class _Generator:
    def __init__(self, fail=False):
        self.fail = fail

    def generate(self, destination, _query):
        if self.fail:
            raise ValueError("fallo controlado")
        if not destination["preferences"][0]["evidence_ids"]:
            return {"destination_id": destination["destination_id"], "ranking": destination["ranking"],
                    "status": "insufficient_evidence", "explanation": "Sin evidencia.", "claims": []}
        return {"destination_id": destination["destination_id"], "ranking": destination["ranking"],
                "status": "grounded", "explanation": "Fundamentada.", "claims": []}


def _pipeline(fail=False):
    return RagPipeline(_Generator(fail), ContextBudget(8192, 1000, 512))


def test_pipeline_preserves_rec_order_and_generates_traceable_destination():
    result = _pipeline().run(_rec(), _ml())
    assert result["status"] == "ready"
    assert result["destinations"] == [{"destination_id": "dest_001", "ranking": "top", "rank": 1,
                                       "context_status": "ready", "explanation": {"destination_id": "dest_001", "ranking": "top", "status": "grounded", "explanation": "Fundamentada.", "claims": []}}]


def test_pipeline_isolates_generation_failure():
    result = _pipeline(fail=True).run(_rec(), _ml())
    assert result["status"] == "partial"
    assert result["destinations"][0]["context_status"] == "generation_failed"
    assert result["destinations"][0]["explanation"] is None


def test_pipeline_processes_top_and_bottom_in_rec_order():
    recommendation, ml_response = _rec(), _ml()
    bottom = deepcopy(recommendation["top"][0])
    bottom["destination_id"] = "dest_002"
    bottom["preference_results"][0]["evidence"][0]["doc_id"] = "ev2"
    recommendation["bottom"] = [bottom]
    evidence = deepcopy(ml_response["results"]["destinations"][0]["features"][0]["evidence"][0])
    evidence.update(id="dest_002::paisaje:playa::ev2")
    evidence["metadata"].update(doc_id="ev2", destination_id="dest_002")
    ml_response["results"]["destinations"].append({"features": [{"evidence": [evidence]}]})
    result = _pipeline().run(recommendation, ml_response)
    assert [(item["destination_id"], item["ranking"], item["rank"]) for item in result["destinations"]] == [
        ("dest_001", "top", 1), ("dest_002", "bottom", 1)
    ]


def test_pipeline_returns_no_destinations_when_rec_is_not_ready():
    result = _pipeline().run(_rec("needs_clarification"), _ml())
    assert result["status"] == "needs_clarification"
    assert result["destinations"] == []


def test_pipeline_preserves_missing_ml_evidence_as_controlled_explanation():
    result = _pipeline().run(_rec(), {"results": {"destinations": []}})
    assert result["status"] == "ready"
    assert result["destinations"][0]["explanation"]["status"] == "insufficient_evidence"
