import json
from pathlib import Path

import pytest

from experiments.llm02_graph_evaluation import (
    materialize_graph, expected_lists, graph_as_lists, lists_as_graph, compare_relations,
)
from experiments.llm02_prompt_check import evaluar

CASES = json.loads((Path(__file__).parents[1] / "fixtures/llm02_graph_cases.json").read_text())["cases"]


@pytest.mark.parametrize("case", CASES, ids=lambda c: c["id"])
def test_common_projection_covers_controlled_graph_without_erasing_raw_graph(case):
    graph = materialize_graph(case)
    before = json.dumps(graph)
    assert evaluar(graph_as_lists(graph), case["query"], expected_lists(case)) == []
    assert json.dumps(graph) == before


def test_lists_adapter_does_not_invent_proximity_even_if_phrase_mentions_it():
    case = next(c for c in CASES if c["id"] == "g16")
    data = {k: [] for k in ("busca", "evita", "excluye_destinos", "ubicaciones", "no_resueltas", "senales")}
    data["busca"] = ["hotel cerca de la playa"]
    graph = lists_as_graph(case["query"], data)
    assert graph["edges"] == []
    assert compare_relations(case, graph)


def test_lists_adapter_rejects_ambiguous_occurrence_instead_of_choosing_first():
    case = next(c for c in CASES if c["id"] == "g24")
    data = graph_as_lists(materialize_graph(case))
    with pytest.raises(ValueError, match="ambiguo"):
        lists_as_graph(case["query"], data)
