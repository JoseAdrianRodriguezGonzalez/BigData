"""Grafo de la consulta (no de destinos). Validación estructural y de procedencia.

No demuestra corrección semántica ni detecta todas las omisiones del extractor.
"""
from copy import deepcopy

from backend.interpretation.text import comparison_key, locate_span

KINDS = ("want", "avoid", "exclude", "location", "entity", "mandatory", "flexible", "priority", "unresolved")
MODIFIERS = {"mandatory", "flexible", "priority"}
REQUESTS = {"want", "avoid", "location"}
SIGNALS = {
    "mandatory": {"necesito", "es obligatorio", "es indispensable", "es imprescindible", "obligatoriamente"},
    "flexible": {"preferiria", "me gustaria", "si se puede", "si es posible", "no es obligatorio"},
    "priority": {"lo mas importante", "mi prioridad"},
}


def _object(properties):
    return {"type": "object", "properties": properties,
            "required": list(properties), "additionalProperties": False}


GRAPH_SCHEMA = _object({
    "nodes": {"type": "array", "items": _object({
        "id": {"type": "string"}, "kind": {"type": "string", "enum": list(KINDS)},
        "text": {"type": "string"}, "occurrence": {"type": "integer", "minimum": 0},
        "evidence": {"type": "string"}})},
    "edges": {"type": "array", "items": _object({
        "source": {"type": "string"}, "target": {"type": "string"},
        "relation": {"type": "string", "enum": ["modifies", "near", "in"]},
        "evidence": {"type": "string"}})},
})


def validate_graph(graph, query: str) -> dict:
    errors = []
    def error(dimension, message):
        errors.append({"dimension": dimension, "message": message})

    if not isinstance(query, str) or not query.strip():
        return {"valid": False, "errors": [{"dimension": "input", "message": "Consulta vacía"}], "graph": None}
    if (not isinstance(graph, dict) or set(graph) != {"nodes", "edges"}
            or not isinstance(graph["nodes"], list) or not isinstance(graph["edges"], list)):
        return {"valid": False, "errors": [{"dimension": "structure", "message": "Se requieren nodes y edges"}], "graph": None}
    nodes, spans, mentions = {}, {}, set()
    for node in graph["nodes"]:
        if (not isinstance(node, dict) or set(node) != {"id", "kind", "text", "occurrence", "evidence"}
                or any(not isinstance(node[k], str) or not node[k].strip() for k in ("id", "kind", "text", "evidence"))
                or type(node["occurrence"]) is not int or node["occurrence"] < 0
                or node["kind"] not in KINDS):
            error("structure", "Nodo inválido")
            continue
        if node["id"] in nodes:
            error("references", f"ID repetido: {node['id']}")
            continue
        nodes[node["id"]] = node
        try:
            span = locate_span(query, node["text"], node["occurrence"])
            # La evidencia debe cubrir la aparición seleccionada, no otra repetición.
            covered = any(query[start:start + len(node["evidence"])] == node["evidence"]
                          and start <= span["start"] and span["end"] <= start + len(node["evidence"])
                          for start in range(len(query)))
            if not covered:
                raise ValueError("Evidencia no literal o no cubre la aparición seleccionada")
            spans[node["id"]] = span
            identity = (span["start"], span["end"], node["kind"])
            if identity in mentions:
                error("duplicates", "Misma aparición y función repetidas")
            mentions.add(identity)
        except ValueError as exc:
            error("literalness", f"{node['id']}: {exc}")
        if node["kind"] in MODIFIERS:
            if comparison_key(node["text"], accent_insensitive=True) not in SIGNALS[node["kind"]]:
                error("signal", f"Señal no cubierta por las reglas explícitas: {node['text']}")
    seen_edges, connected = set(), set()
    for edge in graph["edges"]:
        if (not isinstance(edge, dict) or set(edge) != {"source", "target", "relation", "evidence"}
                or any(not isinstance(edge[k], str) or not edge[k].strip() for k in edge)
                or edge["relation"] not in ("modifies", "near", "in")):
            error("structure", "Arista inválida")
            continue
        source, target = nodes.get(edge["source"]), nodes.get(edge["target"])
        if source is None or target is None or source is target:
            error("references", "Arista con nodo inexistente o autorreferencia")
            continue
        if edge["relation"] == "modifies":
            typed = source["kind"] in MODIFIERS and target["kind"] in REQUESTS
        else:
            typed = source["kind"] in {"want", "avoid"} and target["kind"] == "entity"
        if not typed:
            error("relations", "Tipos incompatibles para la arista")
        identity = (edge["source"], edge["target"], edge["relation"])
        if identity in seen_edges:
            error("duplicates", "Arista repetida")
        seen_edges.add(identity)
        connected.update((edge["source"], edge["target"]))
        a, b = spans.get(edge["source"]), spans.get(edge["target"])
        covered = a is not None and b is not None and any(
            query[start:start + len(edge["evidence"])] == edge["evidence"]
            and start <= min(a["start"], b["start"])
            and max(a["end"], b["end"]) <= start + len(edge["evidence"])
            for start in range(len(query)))
        if not covered:
            error("literalness", "Evidencia de arista no cubre ambas apariciones")
    for node in nodes.values():
        if node["kind"] in MODIFIERS | {"entity"} and node["id"] not in connected:
            error("references", f"Nodo dependiente sin enlace: {node['id']}")
    enriched = deepcopy(graph)
    for node in enriched["nodes"]:
        if isinstance(node, dict) and isinstance(node.get("id"), str) and node["id"] in spans:
            node["span"] = spans[node["id"]]
    return {"valid": not errors, "errors": errors, "graph": enriched if not errors else None}
