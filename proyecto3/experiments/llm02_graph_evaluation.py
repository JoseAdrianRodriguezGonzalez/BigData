"""Oráculos de casos fijos, separados de la validación de producción."""
from collections import Counter

from backend.interpretation.query_graph import validate_graph
from pipeline.preprocessing.documents.town_map import OFFICIAL_TOWN_NAMES


def materialize_graph(case):
    nodes = [{"id": f"n{i}", "kind": n[0], "text": n[1],
              "evidence": n[2] if len(n) > 2 else n[1],
              "occurrence": n[3] if len(n) > 3 else 0}
             for i, n in enumerate(case["nodes"])]
    return {"nodes": nodes, "edges": [
        {"relation": e[0], "source": f"n{e[1]}", "target": f"n{e[2]}", "evidence": e[3]}
        for e in case["edges"]]}


def compare_graph(case, graph):
    checked = validate_graph(graph, case["query"])
    if not checked["valid"]:
        return checked["errors"]
    expected = materialize_graph(case)
    identity = lambda n: (n["kind"], n["text"], n["occurrence"])
    nodes = {n["id"]: identity(n) for n in graph["nodes"]}
    gold_nodes = {n["id"]: identity(n) for n in expected["nodes"]}
    errors = []
    if Counter(nodes.values()) != Counter(gold_nodes.values()):
        errors.append({"dimension": "extraction", "message": "Nodos/funciones/apariciones distintos del grafo esperado"})
    actual_edges = Counter((e["relation"], nodes[e["source"]], nodes[e["target"]]) for e in graph["edges"])
    expected_edges = Counter((e["relation"], gold_nodes[e["source"]], gold_nodes[e["target"]]) for e in expected["edges"])
    if actual_edges != expected_edges:
        errors.append({"dimension": "scope", "message": "Relaciones o alcance distintos del grafo esperado"})
    return errors


def compare_contract(case, result):
    errors = []
    expected = case["expected"]
    if result["status"] != expected["status"]:
        errors.append({"dimension": "status", "message": f"Esperado {expected['status']}, recibido {result['status']}"})
    contract = result.get("contract")
    if contract is None:
        return errors + [{"dimension": "contract", "message": "No se produjo contrato"}]
    actual = Counter((f"{p['category']}:{p['attribute']}", p["polarity"], p["requirement"], p["original_text"])
                     for p in contract["preferences"])
    if actual != Counter(tuple(p) for p in expected.get("preferences", [])):
        errors.append({"dimension": "normalization", "message": f"Preferencias distintas: {list(actual.elements())}"})
    if any(p["weight"] != 1.0 for p in contract["preferences"]):
        errors.append({"dimension": "normalization", "message": "Peso distinto del valor por defecto especificado"})
    regions = Counter((x["region"], x["requirement"]) for x in contract["locations"])
    if regions != Counter(tuple(x) for x in expected.get("regions", [])):
        errors.append({"dimension": "normalization", "message": "Ubicaciones diferentes"})
    ids = {town: f"dest_{i:03d}" for i, town in enumerate(sorted(OFFICIAL_TOWN_NAMES), 1)}
    if Counter(x["destination_id"] for x in contract["excluded_destinations"]) != Counter(ids[x] for x in expected.get("excluded", [])):
        errors.append({"dimension": "normalization", "message": "Exclusiones diferentes"})
    actual_unresolved = [x["original_text"] for x in contract["unresolved"]]
    anchors = expected.get("unresolved", [])
    if (any(not any(anchor in x for x in actual_unresolved) for anchor in anchors)
            or any(not any(anchor in x for anchor in anchors) for x in actual_unresolved)):
        errors.append({"dimension": "unresolved", "message": f"No resueltos diferentes: {actual_unresolved}"})
    if contract["original_query"] != case["query"]:
        errors.append({"dimension": "literalness", "message": "Consulta original alterada"})
    return errors
