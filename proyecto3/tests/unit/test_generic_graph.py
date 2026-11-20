from backend.interpretation.generic_graph import validate_generic_graph
from backend.interpretation.text import locate_span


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
