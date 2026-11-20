"""Contrato V3 para relaciones preposicionales independientes de la ontología."""
from __future__ import annotations

from copy import deepcopy
from typing import Any

from backend.interpretation.query_graph import SIGNALS
from backend.interpretation.text import comparison_key, locate_span, recover_case_literal


INTENTS = {"want", "avoid", "exclude"}
NODE_KINDS = {"concept", "entity", "location", "unresolved"}
MODIFIER_KINDS = {"mandatory", "flexible", "priority"}
# V3 es independiente de la ontología, pero no acepta verbos o conectores como
# relaciones. Las locuciones se mantienen literalmente para futuros consumidores.
RELATION_PREDICATES = {
    "en", "cerca de", "cerca del", "cerca de la", "arriba de", "arriba del",
    "debajo de", "debajo del", "entre", "frente a", "frente al", "al lado de",
    "al lado del", "junto a", "a orillas de", "a orillas del", "detras de",
    "detras del", "desde", "hasta", "sobre", "bajo","con","al"
}


def _object(properties: dict[str, Any]) -> dict[str, Any]:
    return {"type": "object", "properties": properties,
            "required": list(properties), "additionalProperties": False}


GENERIC_GRAPH_SCHEMA = _object({
    "clauses": {"type": "array", "items": _object({
        "id": {"type": "string"}, "intent": {"type": "string", "enum": sorted(INTENTS)},
        "target": {"type": "string"}, "evidence": {"type": "string"},
    })},
    "nodes": {"type": "array", "items": _object({
        "id": {"type": "string"}, "kind": {"type": "string", "enum": sorted(NODE_KINDS)},
        "text": {"type": "string"}, "occurrence": {"type": "integer", "minimum": 0},
        "evidence": {"type": "string"},
    })},
    "relations": {"type": "array", "items": _object({
        "id": {"type": "string"}, "clause": {"type": "string"},
        "predicate": {"type": "string"}, "predicate_occurrence": {"type": "integer", "minimum": 0},
        "arguments": {"type": "array", "items": {"type": "string"}, "minItems": 2},
        "evidence": {"type": "string"},
    })},
    "modifiers": {"type": "array", "items": _object({
        "id": {"type": "string"}, "kind": {"type": "string", "enum": sorted(MODIFIER_KINDS)},
        "text": {"type": "string"}, "occurrence": {"type": "integer", "minimum": 0},
        "evidence": {"type": "string"},
    })},
    "qualifies": {"type": "array", "items": _object({
        "modifier": {"type": "string"}, "clause": {"type": "string"},
        "evidence": {"type": "string"},
    })},
})


def validate_generic_graph(graph: Any, query: str) -> dict[str, Any]:
    """Valida procedencia, alcance y argumentos sin interpretar preposiciones."""
    errors: list[dict[str, str]] = []

    def error(dimension: str, message: str) -> None:
        errors.append({"dimension": dimension, "message": message})

    required = {"clauses", "nodes", "relations", "modifiers", "qualifies"}
    if not isinstance(query, str) or not query.strip():
        return {"valid": False, "errors": [{"dimension": "input", "message": "Consulta vacía"}], "graph": None}
    if not isinstance(graph, dict) or set(graph) != required or any(not isinstance(graph[key], list) for key in required):
        return {"valid": False, "errors": [{"dimension": "structure", "message": "Estructura V3 inválida"}], "graph": None}
    if not graph["nodes"]:
        return {"valid": False, "errors": [{"dimension": "empty_extraction", "message": "Una consulta no vacía requiere al menos un nodo"}], "graph": None}

    ids: set[str] = set()
    nodes, modifiers, clauses, spans = {}, {}, {}, {}

    def add_mention(item: Any, target: dict[str, Any], allowed: set[str], label: str) -> None:
        if (not isinstance(item, dict) or set(item) != {"id", "kind", "text", "occurrence", "evidence"}
                or not isinstance(item.get("id"), str) or not item["id"] or item["id"] in ids
                or item.get("kind") not in allowed or not isinstance(item.get("text"), str)
                or not isinstance(item.get("evidence"), str) or type(item.get("occurrence")) is not int):
            error("structure", f"{label} V3 inválido")
            return
        ids.add(item["id"])
        target[item["id"]] = item
        try:
            span = locate_span(query, item["text"], item["occurrence"])
            evidence_span = locate_span(query, item["evidence"])
            if not _covers(evidence_span, span):
                raise ValueError("Evidencia no cubre la mención")
            spans[item["id"]] = span
        except ValueError as exc:
            error("literalness", f"{item['id']}: {exc}")

    for node in graph["nodes"]:
        add_mention(node, nodes, NODE_KINDS, "Nodo")
    for modifier in graph["modifiers"]:
        add_mention(modifier, modifiers, MODIFIER_KINDS, "Modificador")
        if modifier.get("kind") in MODIFIER_KINDS and comparison_key(modifier.get("text", ""), accent_insensitive=True) not in SIGNALS[modifier["kind"]]:
            error("signal", f"Señal no cubierta por reglas explícitas: {modifier.get('text')}")
    for clause in graph["clauses"]:
        if (not isinstance(clause, dict) or set(clause) != {"id", "intent", "target", "evidence"}
                or any(not isinstance(clause.get(key), str) or not clause[key] for key in clause)
                or clause.get("id") in ids or clause.get("intent") not in INTENTS):
            error("structure", "Cláusula V3 inválida")
            continue
        ids.add(clause["id"])
        clauses[clause["id"]] = clause
        target = nodes.get(clause["target"])
        try:
            evidence_span = locate_span(query, clause["evidence"])
            if target is None or target.get("kind") == "unresolved" or not _covers(evidence_span, spans.get(target["id"])):
                raise ValueError("Cláusula sin objetivo literal válido")
        except ValueError as exc:
            error("literalness", str(exc))

    referenced_entities: set[str] = set()
    relation_ids: set[str] = set()
    for relation in graph["relations"]:
        keys = {"id", "clause", "predicate", "predicate_occurrence", "arguments", "evidence"}
        if (not isinstance(relation, dict) or set(relation) != keys or not isinstance(relation.get("id"), str)
                or not relation["id"] or relation["id"] in ids or relation["id"] in relation_ids
                or not isinstance(relation.get("predicate"), str) or not relation["predicate"].strip()
                or type(relation.get("predicate_occurrence")) is not int or relation["predicate_occurrence"] < 0
                or not isinstance(relation.get("arguments"), list) or len(relation["arguments"]) < 2
                or len(set(relation["arguments"])) != len(relation["arguments"])
                or not isinstance(relation.get("evidence"), str) or not relation["evidence"].strip()):
            error("structure", "Relación V3 inválida")
            continue
        relation_ids.add(relation["id"])
        clause = clauses.get(relation["clause"])
        arguments = [nodes.get(node_id) for node_id in relation["arguments"]]
        if comparison_key(relation["predicate"], accent_insensitive=True) not in RELATION_PREDICATES:
            error("predicate", f"Predicado V3 no es una preposición o locución admitida: {relation['predicate']}")
        if clause is None or any(node is None for node in arguments) or relation["arguments"][0] != clause["target"]:
            error("references", "Relación sin cláusula, argumentos o sujeto válido")
            continue
        try:
            predicate_span = locate_span(query, relation["predicate"], relation["predicate_occurrence"])
            evidence_span = locate_span(query, relation["evidence"])
            if not _covers(evidence_span, predicate_span) or any(not _covers(evidence_span, spans.get(node["id"])) for node in arguments):
                raise ValueError("Evidencia de relación no cubre predicado y argumentos")
        except ValueError as exc:
            error("literalness", str(exc))
        referenced_entities.update(relation["arguments"])
    for node_id, node in nodes.items():
        if node["kind"] == "entity" and node_id not in referenced_entities:
            error("references", f"Entidad dependiente sin relación: {node_id}")

    for clause in clauses.values():
        target = nodes.get(clause["target"])
        if clause["intent"] == "exclude" and target is not None and target["kind"] != "location":
            error("scope", "Una exclusión V3 debe apuntar a una ubicación o destino")

    for link in graph["qualifies"]:
        if (not isinstance(link, dict) or set(link) != {"modifier", "clause", "evidence"}
                or any(not isinstance(link.get(key), str) or not link[key] for key in link)):
            error("structure", "Calificador V3 inválido")
            continue
        modifier, clause = modifiers.get(link["modifier"]), clauses.get(link["clause"])
        try:
            evidence_span = locate_span(query, link["evidence"])
            target = nodes.get(clause["target"]) if clause else None
            if modifier is None or target is None or not _covers(evidence_span, spans.get(modifier["id"])) or not _covers(evidence_span, spans.get(target["id"])):
                raise ValueError("Calificador sin procedencia válida")
        except ValueError as exc:
            error("literalness", str(exc))

    enriched = deepcopy(graph)
    for node in enriched["nodes"]:
        if node.get("id") in spans:
            node["span"] = spans[node["id"]]
    return {"valid": not errors, "errors": errors, "graph": enriched if not errors else None}


def canonicalize_generic_graph_literals(graph: Any, query: str) -> Any:
    """Restaura grafía del usuario tras cambios de caso inocuos del modelo.

    No acepta paráfrasis: solo sustituye una coincidencia única, ignorando mayúsculas.
    """
    if not isinstance(graph, dict):
        return graph
    result = deepcopy(graph)

    def restore(item, field, occurrence=None):
        if not isinstance(item, dict) or not isinstance(item.get(field), str):
            return
        try:
            item[field] = recover_case_literal(query, item[field], occurrence)["text"]
        except ValueError:
            pass

    for item in result.get("nodes", []):
        restore(item, "text", item.get("occurrence"))
        restore(item, "evidence")
    for item in result.get("modifiers", []):
        restore(item, "text", item.get("occurrence"))
        restore(item, "evidence")
    for item in result.get("clauses", []):
        restore(item, "evidence")
    for item in result.get("relations", []):
        restore(item, "predicate", item.get("predicate_occurrence"))
        restore(item, "evidence")
    for item in result.get("qualifies", []):
        restore(item, "evidence")
    return result


def _covers(container: dict[str, int] | None, item: dict[str, int] | None) -> bool:
    return container is not None and item is not None and container["start"] <= item["start"] and item["end"] <= container["end"]
