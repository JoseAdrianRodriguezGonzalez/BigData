from pathlib import Path

from experiments.llm02_v3_intent_cases import (
    compare_case_fields,
    compare_intent_case,
    load_intent_cases,
)


ROOT = Path(__file__).parents[2]


def test_human_v3_suites_have_complete_and_separate_coverage():
    help_cases = load_intent_cases(ROOT / "temporal" / "ejemplos_ayuda.md")
    reserved_cases = load_intent_cases(ROOT / "temporal" / "pruebas_reservadas.md")
    assert len(help_cases) == len(reserved_cases) == 18
    assert {item["query"] for item in help_cases}.isdisjoint(item["query"] for item in reserved_cases)


def test_human_v3_suites_cover_binary_and_ternary_relations():
    cases = load_intent_cases(ROOT / "temporal" / "pruebas_reservadas.md")
    arities = {len(relation["references"]) for case in cases for relation in case["relations"]}
    assert arities >= {1, 2}


def test_relation_subject_not_counted_as_independent_want():
    case = {"query": "Quiero hotel cerca de playa", "want": [], "avoid": [], "exclude": [],
            "location": [], "unresolved": [], "relations": [{"subject": "hotel",
            "predicate": "cerca de", "references": ["playa"], "intent": "want",
            "evidence": "hotel cerca de playa"}], "signals": []}
    graph = {"clauses": [{"id": "c1", "intent": "want", "target": "n1", "evidence": "hotel"}],
             "nodes": [{"id": "n1", "kind": "concept", "text": "hotel", "occurrence": 0,
                        "evidence": "hotel"},
                       {"id": "n2", "kind": "entity", "text": "playa", "occurrence": 0,
                        "evidence": "playa"}],
             "relations": [{"id": "r1", "clause": "c1", "predicate": "cerca de",
                            "predicate_occurrence": 0, "arguments": ["n1", "n2"],
                            "evidence": "hotel cerca de playa"}],
             "modifiers": [], "qualifies": []}
    fields = compare_case_fields(case, graph)
    assert fields["claims"]["passed"] is True
    assert fields["relations"]["passed"] is True
    assert fields["graph_valid"] is True


def test_independent_want_still_counted_when_not_relation_subject():
    case = {"query": "Quiero playa y hotel", "want": ["playa", "hotel"], "avoid": [], "exclude": [],
            "location": [], "unresolved": [], "relations": [], "signals": []}
    graph = {"clauses": [{"id": "c1", "intent": "want", "target": "n1", "evidence": "playa"},
                         {"id": "c2", "intent": "want", "target": "n2", "evidence": "hotel"}],
             "nodes": [{"id": "n1", "kind": "concept", "text": "playa", "occurrence": 0,
                        "evidence": "playa"},
                       {"id": "n2", "kind": "concept", "text": "hotel", "occurrence": 0,
                        "evidence": "hotel"}],
             "relations": [], "modifiers": [], "qualifies": []}
    fields = compare_case_fields(case, graph)
    assert fields["claims"]["passed"] is True
    assert fields["graph_valid"] is True


def test_determiners_not_penalized_in_evaluation():
    case = {"query": "Quiero la playa", "want": ["playa"], "avoid": [], "exclude": [],
            "location": [], "unresolved": [], "relations": [], "signals": []}
    graph = {"clauses": [{"id": "c1", "intent": "want", "target": "n1", "evidence": "playa"}],
             "nodes": [{"id": "n1", "kind": "concept", "text": "playa", "occurrence": 0,
                        "evidence": "playa"}],
             "relations": [], "modifiers": [], "qualifies": []}
    fields = compare_case_fields(case, graph)
    assert fields["claims"]["passed"] is True
    assert fields["graph_valid"] is True


def test_wrong_predicate_fails_relations_only():
    case = {"query": "Quiero hotel cerca de playa", "want": [], "avoid": [], "exclude": [],
            "location": [], "unresolved": [], "relations": [{"subject": "hotel",
            "predicate": "entre", "references": ["playa"], "intent": "want",
            "evidence": "hotel cerca de playa"}], "signals": []}
    graph = {"clauses": [{"id": "c1", "intent": "want", "target": "n1", "evidence": "hotel"}],
             "nodes": [{"id": "n1", "kind": "concept", "text": "hotel", "occurrence": 0,
                        "evidence": "hotel"},
                       {"id": "n2", "kind": "entity", "text": "playa", "occurrence": 0,
                        "evidence": "playa"}],
             "relations": [{"id": "r1", "clause": "c1", "predicate": "cerca de",
                            "predicate_occurrence": 0, "arguments": ["n1", "n2"],
                            "evidence": "hotel cerca de playa"}],
             "modifiers": [], "qualifies": []}
    fields = compare_case_fields(case, graph)
    assert fields["claims"]["passed"] is True
    assert fields["relations"]["passed"] is False
    assert fields["graph_valid"] is False


def test_none_graph_does_not_raise_keyerror():
    case = {"query": "Quiero playa", "want": [], "avoid": [], "exclude": [],
            "location": [], "unresolved": [], "relations": [], "signals": []}
    fields = compare_case_fields(case, None)
    assert fields["claims"]["passed"] is False
    assert fields["signals"]["passed"] is False
    assert fields["relations"]["passed"] is False
    assert fields["graph_valid"] is False
    assert any(e["dimension"] == "graph" for e in fields["claims"]["errors"])


def test_wrong_signal_fails_signals_only():
    case = {"query": "Quiero playa obligatoriamente", "want": ["playa"], "avoid": [], "exclude": [],
            "location": [], "unresolved": [], "relations": [],
            "signals": [{"kind": "mandatory", "text": "obligatoriamente", "target": "playa"}]}
    graph = {"clauses": [{"id": "c1", "intent": "want", "target": "n1", "evidence": "playa"}],
             "nodes": [{"id": "n1", "kind": "concept", "text": "playa", "occurrence": 0,
                        "evidence": "playa"}],
             "relations": [],
             "modifiers": [{"id": "m1", "kind": "flexible", "text": "flexible", "occurrence": 0,
                            "evidence": "flexible"}],
             "qualifies": [{"modifier": "m1", "clause": "c1",
                            "evidence": "Quiero playa obligatoriamente"}]}
    fields = compare_case_fields(case, graph)
    assert fields["claims"]["passed"] is True
    assert fields["signals"]["passed"] is False
    assert fields["graph_valid"] is False


def test_compare_intent_case_returns_list_and_none_safe():
    case = {"query": "Quiero playa", "want": [], "avoid": [], "exclude": [],
            "location": [], "unresolved": [], "relations": [], "signals": []}
    assert compare_intent_case(case, None) == [{"dimension": "graph", "message": "No se obtuvo un grafo V3"}]
