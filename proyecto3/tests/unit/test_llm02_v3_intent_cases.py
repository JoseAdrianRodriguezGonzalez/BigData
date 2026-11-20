from pathlib import Path

from experiments.llm02_v3_intent_cases import load_intent_cases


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
