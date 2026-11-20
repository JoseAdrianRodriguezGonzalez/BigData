"""Oráculos fijos para el contrato V3 de relaciones preposicionales."""
from collections import Counter

from backend.interpretation.generic_graph import validate_generic_graph


def compare_generic_graph(case, graph):
    checked = validate_generic_graph(graph, case["query"])
    if not checked["valid"]:
        return checked["errors"]
    expected = case["graph"]
    identity = lambda node: (node["kind"], node["text"], node["occurrence"])
    actual_nodes = {node["id"]: identity(node) for node in graph["nodes"]}
    expected_nodes = {node["id"]: identity(node) for node in expected["nodes"]}
    errors = []
    if Counter(actual_nodes.values()) != Counter(expected_nodes.values()):
        errors.append({"dimension": "extraction", "message": "Nodos V3 distintos del grafo esperado"})
    def relations(value, nodes):
        return Counter((item["predicate"], tuple(nodes[arg] for arg in item["arguments"])) for item in value["relations"])
    if relations(graph, actual_nodes) != relations(expected, expected_nodes):
        errors.append({"dimension": "relations", "message": "Predicados o argumentos V3 distintos"})
    def clauses(value, nodes):
        return Counter((item["intent"], nodes[item["target"]]) for item in value["clauses"])
    if clauses(graph, actual_nodes) != clauses(expected, expected_nodes):
        errors.append({"dimension": "scope", "message": "Cláusulas V3 distintas"})
    return errors
