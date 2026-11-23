"""Contrato experimental V1.1: V1 con alcance explícito por cláusula."""
from copy import deepcopy

from backend.interpretation.query_graph import KINDS, MODIFIERS, validate_graph


def _object(properties):
    return {"type": "object", "properties": properties,
            "required": list(properties), "additionalProperties": False}


SCOPED_GRAPH_SCHEMA = _object({
    "nodes": {"type": "array", "items": _object({
        "id": {"type": "string"}, "kind": {"type": "string", "enum": list(KINDS)},
        "text": {"type": "string"}, "occurrence": {"type": "integer", "minimum": 0},
        "evidence": {"type": "string"}, "clause_id": {"type": "string"},
    })},
    "edges": {"type": "array", "items": _object({
        "id": {"type": "string"}, "source": {"type": "string"}, "target": {"type": "string"},
        "relation": {"type": "string", "enum": ["modifies", "near", "in"]},
        "evidence": {"type": "string"}, "clause_id": {"type": "string"},
    })},
})


def scoped_graph_to_v1(graph):
    """Elimina metadatos V1.1 después de validar su alcance."""
    return {"nodes": [{key: node[key] for key in ("id", "kind", "text", "occurrence", "evidence")}
                      for node in graph["nodes"]],
            "edges": [{key: edge[key] for key in ("source", "target", "relation", "evidence")}
                      for edge in graph["edges"]]}


def validate_scoped_graph(graph, query):
    """Valida V1.1 y evita que una arista mezcle cláusulas distintas."""
    if not isinstance(graph, dict) or set(graph) != {"nodes", "edges"}:
        return {"valid": False, "errors": [{"dimension": "structure", "message": "Se requieren nodes y edges"}], "graph": None}
    errors = []
    def error(dimension, message):
        errors.append({"dimension": dimension, "message": message})
    if not isinstance(graph["nodes"], list) or not isinstance(graph["edges"], list):
        return {"valid": False, "errors": [{"dimension": "structure", "message": "nodes y edges deben ser listas"}], "graph": None}
    node_keys = {"id", "kind", "text", "occurrence", "evidence", "clause_id"}
    edge_keys = {"id", "source", "target", "relation", "evidence", "clause_id"}
    nodes = {}
    for node in graph["nodes"]:
        if not isinstance(node, dict) or set(node) != node_keys or not isinstance(node.get("clause_id"), str) or not node["clause_id"]:
            error("structure", "Nodo V1.1 inválido")
            continue
        if node["kind"] in MODIFIERS:
            if node["clause_id"] != "shared":
                error("scope", "Los modificadores V1.1 deben usar clause_id shared")
        elif node["clause_id"] == "shared":
            error("scope", "Solo un modificador puede usar clause_id shared")
        nodes[node.get("id")] = node
    edge_ids = set()
    for edge in graph["edges"]:
        if not isinstance(edge, dict) or set(edge) != edge_keys or not isinstance(edge.get("id"), str) or not edge["id"] or not isinstance(edge.get("clause_id"), str) or not edge["clause_id"]:
            error("structure", "Arista V1.1 inválida")
            continue
        if edge["id"] in edge_ids:
            error("duplicates", f"ID de arista repetido: {edge['id']}")
        edge_ids.add(edge["id"])
        source, target = nodes.get(edge.get("source")), nodes.get(edge.get("target"))
        if source is None or target is None:
            continue
        if edge["relation"] in {"near", "in"}:
            if {source["clause_id"], target["clause_id"], edge["clause_id"]} != {edge["clause_id"]}:
                error("scope", "Una relación V1.1 no puede cruzar cláusulas")
        elif edge["relation"] == "modifies":
            if source["kind"] in MODIFIERS and source["clause_id"] == "shared" and target["clause_id"] == edge["clause_id"]:
                pass
            else:
                error("scope", "modifies debe partir de shared y apuntar a su misma cláusula")
    base = validate_graph(scoped_graph_to_v1(graph), query)
    errors.extend(base["errors"])
    enriched = deepcopy(graph)
    if base["graph"] is not None:
        spans = {node["id"]: node["span"] for node in base["graph"]["nodes"]}
        for node in enriched["nodes"]:
            if node.get("id") in spans:
                node["span"] = spans[node["id"]]
    return {"valid": not errors, "errors": errors, "graph": enriched if not errors else None}
