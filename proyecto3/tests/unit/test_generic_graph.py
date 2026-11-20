import json

from backend.interpretation.generic_graph import validate_generic_graph
from backend.interpretation.normalizer import PreferenceNormalizer
from backend.interpretation.prompts import generic_graph_examples
from backend.interpretation.service import InterpretationService
from backend.interpretation.text import locate_span
from experiments.llm02_generic_graph_evaluation import compare_generic_graph


def _pyramid_graph():
    return {
        "clauses": [{"id": "c1", "intent": "want", "target": "n1", "evidence": "Quiero piramide arriba del cerro"}],
        "nodes": [
            {"id": "n1", "kind": "concept", "text": "piramide", "occurrence": 0, "evidence": "piramide"},
            {"id": "n2", "kind": "entity", "text": "cerro", "occurrence": 0, "evidence": "cerro"},
        ],
        "relations": [{"id": "r1", "clause": "c1", "predicate": "arriba del", "predicate_occurrence": 0,
                       "arguments": ["n1", "n2"], "evidence": "piramide arriba del cerro"}],
        "modifiers": [], "qualifies": [],
    }


def test_generic_relation_preserves_pyramid_above_hill_without_ontology_mapping():
    result = validate_generic_graph(_pyramid_graph(), "Quiero piramide arriba del cerro")
    assert result["valid"]
    assert result["graph"]["relations"][0]["predicate"] == "arriba del"


def test_generic_relation_accepts_more_than_two_arguments():
    graph = _pyramid_graph()
    query = "Quiero hostal entre bosque y rio"
    graph["clauses"][0].update(target="n1", evidence=query)
    graph["nodes"] = [
        {"id": "n1", "kind": "concept", "text": "hostal", "occurrence": 0, "evidence": "hostal"},
        {"id": "n2", "kind": "entity", "text": "bosque", "occurrence": 0, "evidence": "bosque"},
        {"id": "n3", "kind": "entity", "text": "rio", "occurrence": 0, "evidence": "rio"},
    ]
    graph["relations"][0].update(predicate="entre", arguments=["n1", "n2", "n3"], evidence="hostal entre bosque y rio")
    assert validate_generic_graph(graph, query)["valid"]


def test_empty_v3_graph_is_not_a_successful_extraction():
    graph = {"clauses": [], "nodes": [], "relations": [], "modifiers": [], "qualifies": []}
    result = validate_generic_graph(graph, "Quiero playa")
    assert result["errors"][0]["dimension"] == "empty_extraction"


def test_literal_spans_allow_whitespace_and_unicode_canonical_equivalence():
    query = "Quiero playas calidas  chidas y clima fri\u0301o"
    span = locate_span(query, "playas calidas chidas")
    cold = locate_span(query, "clima frío")
    assert query[span["start"]:span["end"]] == "playas calidas  chidas"
    assert query[cold["start"]:cold["end"]] == "clima fri\u0301o"


def test_generic_prompt_examples_are_valid_without_using_ontology_terms():
    for query, graph in generic_graph_examples():
        assert validate_generic_graph(graph, query)["valid"]


def test_generic_relation_is_preserved_as_unresolved_for_rec():
    result = PreferenceNormalizer().normalize_generic_graph(
        "Quiero piramide arriba del cerro", _pyramid_graph()
    )
    assert result["contract"]["preferences"] == []
    assert result["contract"]["unresolved"] == [{
        "original_text": "Quiero piramide arriba del cerro",
        "reason": "Relación preposicional conservada; REC-01 no la puede puntuar",
    }]
    assert result["generic_graph"]["relations"][0]["predicate"] == "arriba del"


def test_generic_graph_maps_independent_concepts_without_changing_v1():
    graph = {
        "clauses": [{"id": "c1", "intent": "want", "target": "n1", "evidence": "Quiero playa"}],
        "nodes": [{"id": "n1", "kind": "concept", "text": "playa", "occurrence": 0, "evidence": "playa"}],
        "relations": [], "modifiers": [], "qualifies": [],
    }
    result = PreferenceNormalizer().normalize_generic_graph("Quiero playa", graph)
    assert result["status"] == "ready"
    assert result["contract"]["preferences"][0]["attribute"] == "playa"


class _Client:
    def __init__(self, graph):
        self.graph = graph

    def generate(self, *_):
        return {"raw_body": json.dumps({"message": {"content": json.dumps(self.graph)}})}


class _SequenceClient:
    def __init__(self, graphs):
        self.graphs = iter(graphs)

    def generate(self, *_):
        return {"raw_body": json.dumps({"message": {"content": json.dumps(next(self.graphs))}})}


def test_service_accepts_v3_and_returns_the_generic_graph():
    result = InterpretationService(client=_Client(_pyramid_graph()), max_attempts=1, graph_version="v3").interpret(
        "Quiero piramide arriba del cerro"
    )
    assert result["status"] == "needs_clarification"
    assert result["generic_graph"]["relations"][0]["arguments"] == ["n1", "n2"]


def test_service_rejects_empty_v3_repair_before_accepting_a_graph():
    empty = {"clauses": [], "nodes": [], "relations": [], "modifiers": [], "qualifies": []}
    result = InterpretationService(client=_SequenceClient([empty, _pyramid_graph()]), graph_version="v3").interpret(
        "Quiero piramide arriba del cerro"
    )
    assert [attempt["attempt_type"] for attempt in result["attempts"]] == ["initial", "repair"]
    assert result["status"] == "needs_clarification"


def test_v3_fixture_oracle_preserves_predicates_and_arguments():
    from pathlib import Path

    fixture = json.loads((Path(__file__).parents[1] / "fixtures" / "llm02_generic_relation_cases.json").read_text())
    for case in fixture["cases"]:
        assert compare_generic_graph(case, case["graph"]) == []
