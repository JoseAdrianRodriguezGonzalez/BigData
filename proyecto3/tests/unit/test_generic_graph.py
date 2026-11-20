import json

from backend.interpretation.generic_graph import canonicalize_generic_graph_literals, validate_generic_graph
from backend.interpretation.generic_intent import materialize_generic_intent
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


def test_v3_rejects_a_conjunction_as_a_relation_predicate():
    graph = _pyramid_graph()
    graph["relations"][0].update(predicate="y", predicate_occurrence=0,
                                  evidence="piramide arriba del cerro")
    result = validate_generic_graph(graph, "Quiero piramide arriba del cerro")
    assert any(error["dimension"] == "predicate" for error in result["errors"])


def test_v3_requires_exclusions_to_target_locations():
    graph = {
        "clauses": [{"id": "c1", "intent": "exclude", "target": "n1", "evidence": "Excluye Tulum"}],
        "nodes": [{"id": "n1", "kind": "concept", "text": "Tulum", "occurrence": 0, "evidence": "Tulum"}],
        "relations": [], "modifiers": [], "qualifies": [],
    }
    result = validate_generic_graph(graph, "Excluye Tulum")
    assert any(error["dimension"] == "scope" for error in result["errors"])


def test_literal_spans_allow_whitespace_and_unicode_canonical_equivalence():
    query = "Quiero playas calidas  chidas y clima fri\u0301o"
    span = locate_span(query, "playas calidas chidas")
    cold = locate_span(query, "clima frío")
    assert query[span["start"]:span["end"]] == "playas calidas  chidas"
    assert query[cold["start"]:cold["end"]] == "clima fri\u0301o"


def test_v3_restores_original_case_before_literal_validation():
    graph = {
        "clauses": [{"id": "c1", "intent": "exclude", "target": "n1", "evidence": "Excluye Tulum"}],
        "nodes": [{"id": "n1", "kind": "location", "text": "Tulum", "occurrence": 0, "evidence": "Tulum"}],
        "relations": [], "modifiers": [], "qualifies": [],
    }
    repaired = canonicalize_generic_graph_literals(graph, "excluye tulum")
    assert repaired["nodes"][0]["text"] == "tulum"
    assert validate_generic_graph(repaired, "excluye tulum")["valid"]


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


def test_generic_graph_projects_a_location_relation_as_a_rec_filter():
    query = "Busco galerías de arte en Oaxaca"
    graph = next(graph for text, graph in generic_graph_examples() if text == query)
    result = PreferenceNormalizer().normalize_generic_graph(query, graph)
    assert result["contract"]["locations"]
    assert result["contract"]["locations"][0]["original_text"] == "Oaxaca"


def test_minimal_intent_materializes_independent_claims_without_relations():
    query = "Quiero playa con clima calido"
    intent = {"claims": [{"intent": "want", "quote": "playa"},
                         {"intent": "want", "quote": "clima calido"}],
              "relations": [], "signals": []}
    graph, errors = materialize_generic_intent(intent, query)
    assert errors == []
    assert validate_generic_graph(graph, query)["valid"]
    assert graph["relations"] == []
    assert [item["text"] for item in graph["nodes"]] == ["playa", "clima calido"]


def test_minimal_intent_requires_a_claim_for_relation_subject():
    intent = {"claims": [], "relations": [{"subject": "hotel", "predicate": "cerca de",
             "references": ["playa"], "evidence": "hotel cerca de playa"}], "signals": []}
    graph, errors = materialize_generic_intent(intent, "Quiero hotel cerca de playa")
    assert graph is None
    assert errors[0]["dimension"] == "references"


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


class _RawSequenceClient:
    def __init__(self, contents):
        self.contents = iter(contents)

    def generate(self, *_):
        return {"raw_body": json.dumps({"message": {"content": next(self.contents)}})}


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


def test_service_repairs_non_parseable_v3_output():
    broken = '{"clauses": [], "nodes": []'
    result = InterpretationService(
        client=_RawSequenceClient([broken, json.dumps(_pyramid_graph())]), graph_version="v3"
    ).interpret("Quiero piramide arriba del cerro")
    assert [attempt["attempt_type"] for attempt in result["attempts"]] == ["initial", "repair"]
    assert result["attempts"][0]["errors"][0]["dimension"] == "parse"
    assert result["status"] == "needs_clarification"


def test_service_materializes_minimal_v3_intent():
    intent = {"claims": [{"intent": "want", "quote": "playa"}], "relations": [], "signals": []}
    result = InterpretationService(client=_RawSequenceClient([json.dumps(intent)]), max_attempts=1,
                                   graph_version="v3-minimal").interpret("Quiero playa")
    assert result["status"] == "ready"
    assert result["attempts"][0]["intent"] == intent
    assert result["graph"]["clauses"][0]["intent"] == "want"


def test_service_repairs_a_minimal_intent_with_an_unknown_relation_subject():
    invalid = {"claims": [], "relations": [{"subject": "hotel", "predicate": "cerca de",
               "references": ["playa"], "evidence": "hotel cerca de playa"}], "signals": []}
    valid = {"claims": [{"intent": "want", "quote": "hotel"}], "relations": [], "signals": []}
    result = InterpretationService(client=_RawSequenceClient([json.dumps(invalid), json.dumps(valid)]),
                                   graph_version="v3-minimal").interpret("Quiero hotel cerca de playa")
    assert [item["attempt_type"] for item in result["attempts"]] == ["initial", "repair"]
    assert result["status"] == "needs_clarification"


def test_v3_fixture_oracle_preserves_predicates_and_arguments():
    from pathlib import Path

    fixture = json.loads((Path(__file__).parents[1] / "fixtures" / "llm02_generic_relation_cases.json").read_text())
    for case in fixture["cases"]:
        assert compare_generic_graph(case, case["graph"]) == []
