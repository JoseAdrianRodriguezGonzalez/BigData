"""Oráculos de casos fijos, separados de la validación de producción."""
from collections import Counter
import re

from backend.interpretation.query_graph import validate_graph
from backend.interpretation.clause_graph import clause_graph_to_v1, validate_clause_graph
from backend.interpretation.scoped_graph import scoped_graph_to_v1, validate_scoped_graph
from pipeline.preprocessing.documents.town_map import OFFICIAL_TOWN_NAMES
from backend.interpretation.text import locate_span
from backend.interpretation.segmentation import validate_segmentation


def materialize_graph(case):
    nodes = [{"id": f"n{i}", "kind": n[0], "text": n[1],
              "evidence": n[2] if len(n) > 2 else n[1],
              "occurrence": n[3] if len(n) > 3 else 0}
             for i, n in enumerate(case["nodes"])]
    return {"nodes": nodes, "edges": [
        {"relation": e[0], "source": f"n{e[1]}", "target": f"n{e[2]}", "evidence": e[3]}
        for e in case["edges"]]}


def materialize_clause_graph(case):
    """Proyección controlada V1 -> V2 para evaluar las mismas consultas sin cambiar su oráculo."""
    graph = materialize_graph(case)
    roots, modifiers, clauses, nodes, relations, qualifies = [], [], [], [], [], []
    root_ids, target_clause, target_ids = {}, {}, {}
    for node in graph["nodes"]:
        if node["kind"] in {"want", "avoid", "exclude", "location", "unresolved"}:
            root_kind = "want" if node["kind"] == "location" else node["kind"]
            if root_kind != "unresolved" and root_kind not in root_ids:
                root_ids[root_kind] = f"root_{root_kind}"
                roots.append({"id": root_ids[root_kind], "kind": root_kind})
            target_ids[node["id"]] = f"target_{node['id']}"
            nodes.append({"id": target_ids[node["id"]],
                          "kind": "location" if node["kind"] in {"location", "exclude"} else ("unresolved" if node["kind"] == "unresolved" else "feature"),
                          "text": node["text"], "occurrence": node["occurrence"], "evidence": node["evidence"]})
            if root_kind != "unresolved":
                clause_id = f"clause_{node['id']}"
                target_clause[node["id"]] = clause_id
                clauses.append({"id": clause_id, "root": root_ids[root_kind], "target": target_ids[node["id"]], "evidence": node["evidence"]})
        elif node["kind"] in {"mandatory", "flexible", "priority"}:
            modifiers.append({"id": f"modifier_{node['id']}", "kind": node["kind"], "text": node["text"], "occurrence": node["occurrence"], "evidence": node["evidence"]})
        elif node["kind"] == "entity":
            target_ids[node["id"]] = f"target_{node['id']}"
            nodes.append({"id": target_ids[node["id"]], "kind": "entity", "text": node["text"], "occurrence": node["occurrence"], "evidence": node["evidence"]})
    for edge in graph["edges"]:
        if edge["relation"] == "modifies":
            qualifies.append({"modifier": f"modifier_{edge['source']}", "clause": target_clause[edge["target"]], "evidence": edge["evidence"]})
        else:
            relations.append({"id": f"relation_{len(relations) + 1}", "kind": edge["relation"],
                              "clause": target_clause[edge["source"]], "subject": target_ids[edge["source"]],
                              "object": target_ids[edge["target"]], "evidence": edge["evidence"]})
    result = {"roots": roots, "modifiers": modifiers, "clauses": clauses, "nodes": nodes,
              "relations": relations, "qualifies": qualifies}
    assert validate_clause_graph(result, case["query"])["valid"]
    return result


def materialize_scoped_graph(case):
    """Añade alcance V1.1 determinista al mismo oráculo de V1."""
    graph = materialize_graph(case)
    nodes = [dict(node, clause_id="shared" if node["kind"] in {"mandatory", "flexible", "priority"} else f"c{index + 1}")
             for index, node in enumerate(graph["nodes"])]
    by_id = {node["id"]: node for node in nodes}
    edges = []
    for index, edge in enumerate(graph["edges"], 1):
        source, target = by_id[edge["source"]], by_id[edge["target"]]
        clause_id = target["clause_id"] if edge["relation"] == "modifies" else source["clause_id"]
        if edge["relation"] in {"near", "in"}:
            target["clause_id"] = clause_id
        edges.append(dict(edge, id=f"r{index}", clause_id=clause_id))
    result = {"nodes": nodes, "edges": edges}
    assert validate_scoped_graph(result, case["query"])["valid"]
    return result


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


def compare_clause_graph(case, graph):
    """Evalúa V2 contra el mismo oráculo V1 mediante su proyección segura."""
    checked = validate_clause_graph(graph, case["query"])
    if not checked["valid"]:
        return checked["errors"]
    return compare_graph(case, clause_graph_to_v1(checked["graph"]))


def compare_scoped_graph(case, graph):
    checked = validate_scoped_graph(graph, case["query"])
    if not checked["valid"]:
        return checked["errors"]
    return compare_graph(case, scoped_graph_to_v1(checked["graph"]))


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


def graph_as_lists(graph):
    """Proyección diagnóstica común; el grafo original nunca se modifica.

    La métrica común no cuenta apariciones repetidas. El oráculo de grafo sí.
    Las relaciones near/in se evalúan separadamente, no se descartan del registro.
    """
    data = {k: [] for k in ("busca", "evita", "excluye_destinos", "ubicaciones", "no_resueltas", "senales")}
    nodes = {n["id"]: n for n in graph["nodes"]}
    keys = {"want": "busca", "avoid": "evita", "exclude": "excluye_destinos", "location": "ubicaciones"}
    for n in graph["nodes"]:
        if n["kind"] in keys:
            text = n["evidence"] if n["kind"] == "avoid" else n["text"]
            if text not in data[keys[n["kind"]]]:
                data[keys[n["kind"]]].append(text)
        elif n["kind"] == "unresolved":
            data["no_resueltas"].append({"texto": n["text"], "razon": "No resuelto"})
    for edge in graph["edges"]:
        if edge["relation"] == "modifies":
            source, target = nodes[edge["source"]], nodes[edge["target"]]
            data["senales"].append({"texto": source["text"],
                "preferencia": target["evidence"] if target["kind"] == "avoid" else target["text"],
                "tipo": {"mandatory": "obligatoriedad", "flexible": "flexibilidad", "priority": "importancia"}[source["kind"]]})
    return data


def expected_lists(case):
    data = graph_as_lists(materialize_graph(case))
    return {**data, "no_resueltas": [x["texto"] for x in data["no_resueltas"]]}


def lists_as_graph(query, data):
    """Adaptador experimental conservador para comparar con el normalizador.

    No inventa near/in. Solo retira prefijos explícitos de rechazo para resolver
    el término, conservando la frase completa como evidencia. Una aparición
    ambigua no se resuelve arbitrariamente.
    """
    errors = validate_segmentation(data, query)
    if errors:
        raise ValueError(str(errors))
    graph = {"nodes": [], "edges": []}
    original_targets = {}
    def add(kind, text, evidence):
        span = locate_span(query, text)
        node = {"id": f"n{len(graph['nodes'])}", "kind": kind, "text": text,
                "evidence": evidence, "occurrence": 0}
        graph["nodes"].append(node)
        return node, span
    for key, kind in (("busca", "want"), ("evita", "avoid"), ("excluye_destinos", "exclude"), ("ubicaciones", "location")):
        for text in data[key]:
            term = re.sub(r"^(?:no quiero(?: ir a)?|sin|nada de|evitar|evito|no tener|no hubiera)\s+", "", text, flags=re.IGNORECASE) if kind == "avoid" else text
            original_targets[text] = add(kind, term, text)
    for item in data["no_resueltas"]:
        add("unresolved", item["texto"], item["texto"])
    signals = {}
    for item in data["senales"]:
        kind = {"obligatoriedad": "mandatory", "flexibilidad": "flexible", "importancia": "priority"}[item["tipo"]]
        identity = (kind, item["texto"])
        if identity not in signals:
            signals[identity] = add(kind, item["texto"], item["texto"])
        source, a = signals[identity]
        target, b = original_targets[item["preferencia"]]
        graph["edges"].append({"source": source["id"], "target": target["id"], "relation": "modifies",
                               "evidence": query[min(a["start"], b["start"]):max(a["end"], b["end"])]})
    return graph


def compare_relations(case, graph):
    gold = materialize_graph(case)
    def relations(g):
        nodes = {n["id"]: n for n in g["nodes"]}
        return Counter((e["relation"], nodes[e["source"]]["text"], nodes[e["target"]]["text"])
                       for e in g["edges"] if e["relation"] in ("near", "in"))
    return [] if relations(gold) == relations(graph) else [{"dimension": "relations", "message": "Relaciones near/in ausentes o diferentes"}]
