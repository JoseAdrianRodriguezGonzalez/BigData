from copy import deepcopy
import json
from pathlib import Path

import pytest

from backend.interpretation.query_graph import validate_graph
from backend.interpretation.clause_graph import validate_clause_graph
from backend.interpretation.scoped_graph import validate_scoped_graph
from backend.interpretation.text import comparison_key, locate_span
from experiments.llm02_graph_evaluation import materialize_clause_graph, materialize_graph, compare_graph

FIXTURES = Path(__file__).parents[1] / "fixtures"
CASES = json.loads((FIXTURES / "llm02_graph_cases.json").read_text())["cases"]
INVALID = json.loads((FIXTURES / "llm02_invalid_outputs.json").read_text())["cases"]


@pytest.mark.parametrize("case", CASES, ids=lambda c: c["id"])
def test_controlled_graphs_have_literal_evidence_and_valid_references(case):
    assert validate_graph(materialize_graph(case), case["query"])["errors"] == []


def test_normalization_preserves_accents_and_offsets_in_original():
    original = "  TULUM y clima fri\u0301o  "
    assert comparison_key("TULUM") == "tulum"
    assert comparison_key("Pátzcuaro", accent_insensitive=True) == "patzcuaro"
    assert comparison_key("sí") != comparison_key("si")
    span = locate_span(original, "fri\u0301o")
    assert original[span["start"]:span["end"]] == "fri\u0301o"
    assert original == "  TULUM y clima fri\u0301o  "


def test_repeated_mentions_require_explicit_occurrence_and_stay_distinct():
    with pytest.raises(ValueError):
        locate_span("bosque y bosque", "bosque")
    assert locate_span("bosque y bosque", "bosque", 1)["start"] == 9
    with pytest.raises(ValueError):
        locate_span("PLAYA", "playa", 0)


@pytest.mark.parametrize("case", [c for c in INVALID if "graph" in c or "mutation" in c], ids=lambda c: c["id"])
def test_invalid_graph_fixture_is_rejected(case):
    query = "Necesito bosque y playas"
    graph = materialize_graph(next(c for c in CASES if c["id"] == "g38"))
    mutation = case.get("mutation")
    if "graph" in case:
        graph = case["graph"]
    elif mutation == "unknown_relation":
        graph["edges"][0]["relation"] = "inventa"
    elif mutation == "missing_reference":
        graph["edges"][0]["target"] = "missing"
    elif mutation == "duplicate_id":
        graph["nodes"].append(deepcopy(graph["nodes"][0]))
    elif mutation == "fabricated_text":
        graph["nodes"][0]["text"] = "desierto"
    elif mutation == "wrong_occurrence":
        graph["nodes"][0]["occurrence"] = 10
    elif mutation == "orphan_modifier":
        graph["edges"] = []
    elif mutation == "invented_signal":
        graph["nodes"][2].update(text="bosque", evidence="bosque")
    elif mutation == "wrong_scope_evidence":
        graph["edges"][1]["evidence"] = "Necesito bosque"
    result = validate_graph(graph, query)
    assert not result["valid"]
    # Unknown relations are schema violations, not accepted as arbitrary edges.
    dimension = "structure" if mutation == "unknown_relation" else case["kind"]
    assert dimension in {e["dimension"] for e in result["errors"]}


def test_graph_validation_does_not_claim_to_solve_semantic_scope():
    case = next(c for c in CASES if c["id"] == "g11")
    graph = materialize_graph(case)
    graph["edges"][0].update(target="n1", evidence=case["query"])
    assert validate_graph(graph, case["query"])["valid"]
    assert any(e["dimension"] == "scope" for e in compare_graph(case, graph))


def test_malformed_id_never_crashes_validator():
    assert not validate_graph({"nodes": [{"id": []}], "edges": []}, "bosque")["valid"]


@pytest.mark.parametrize("case", CASES, ids=lambda c: c["id"])
def test_controlled_v2_clause_graphs_preserve_the_v1_queries(case):
    assert validate_clause_graph(materialize_clause_graph(case), case["query"])["errors"] == []


def test_v2_rejects_relation_from_another_clause():
    case = next(c for c in CASES if c["id"] == "g16")
    graph = materialize_clause_graph(case)
    relation = graph["relations"][0]
    graph["clauses"].append({"id": "other", "root": "root_want", "target": relation["object"], "evidence": "playa"})
    relation["clause"] = "other"
    assert "scope" in {error["dimension"] for error in validate_clause_graph(graph, case["query"])["errors"]}


def test_v11_rejects_relation_that_crosses_clauses():
    graph = {"nodes": [
        {"id": "a", "kind": "want", "text": "hotel", "occurrence": 0, "evidence": "hotel cerca de playa", "clause_id": "c1"},
        {"id": "b", "kind": "entity", "text": "playa", "occurrence": 0, "evidence": "playa", "clause_id": "c2"},
    ], "edges": [{"id": "r1", "source": "a", "target": "b", "relation": "near", "evidence": "hotel cerca de playa", "clause_id": "c1"}]}
    errors = validate_scoped_graph(graph, "Quiero hotel cerca de playa")["errors"]
    assert "scope" in {error["dimension"] for error in errors}
