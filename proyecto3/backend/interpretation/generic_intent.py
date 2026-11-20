"""Contrato mínimo generado por el modelo y materialización determinista de V3."""
from __future__ import annotations

from copy import deepcopy
from typing import Any

from backend.interpretation.generic_graph import INTENTS, MODIFIER_KINDS, RELATION_PREDICATES
from backend.interpretation.text import comparison_key, locate_span, recover_case_literal


CLAIM_INTENTS = INTENTS | {"location", "unresolved"}


def _object(properties: dict[str, Any]) -> dict[str, Any]:
    return {"type": "object", "properties": properties,
            "required": list(properties), "additionalProperties": False}


CLAIMS_SCHEMA = _object({
    "claims": {"type": "array", "items": _object({
        "intent": {"type": "string", "enum": sorted(CLAIM_INTENTS)},
        "quote": {"type": "string"},
    })},
    "signals": {"type": "array", "items": _object({
        "kind": {"type": "string", "enum": sorted(MODIFIER_KINDS)},
        "quote": {"type": "string"}, "target": {"type": "string"},
    })},
})


RELATIONS_SCHEMA = _object({
    "relations": {"type": "array", "items": _object({
        "subject": {"type": "string"}, "predicate": {"type": "string"},
        "references": {"type": "array", "items": {"type": "string"}, "minItems": 1},
        "evidence": {"type": "string"},
    })},
})


def _new_graph() -> dict[str, Any]:
    return {"clauses": [], "nodes": [], "relations": [], "modifiers": [], "qualifies": []}


def _literal(value: Any, label: str, query: str,
             occurrences: dict[str, int]) -> tuple[str | None, dict[str, int] | None]:
    """Recupera texto original y span sin aceptar paráfrasis."""
    if not isinstance(value, str) or not value.strip():
        return None, None
    key = comparison_key(value, accent_insensitive=False)
    occurrence = occurrences.get(key, 0)
    try:
        span = locate_span(query, value, occurrence)
    except ValueError:
        try:
            recovered = recover_case_literal(query, value, occurrence)
            value, span = recovered["text"], recovered
        except ValueError:
            return None, None
    occurrences[key] = occurrence + 1
    return span["text"], span


def materialize_v3_claims(claims: Any, signals: Any, query: str) -> tuple[dict | None, list[dict[str, str]]]:
    """Convierte claims y señales planas al grafo V3 parcial sin relaciones."""
    errors: list[dict[str, str]] = []

    def error(dimension: str, message: str) -> None:
        errors.append({"dimension": dimension, "message": message})

    if not isinstance(claims, list) or not isinstance(signals, list):
        return None, [{"dimension": "structure", "message": "Claims y signals deben ser listas"}]

    graph = _new_graph()
    occurrences: dict[str, int] = {}
    node_occurrences: dict[str, int] = {}
    claim_nodes: dict[str, list[tuple[str, str | None, dict[str, int]]]] = {}

    def add_node(kind: str, text: str, span: dict, evidence: str | None = None) -> str:
        identifier = f"n{len(graph['nodes']) + 1}"
        key = comparison_key(text, accent_insensitive=False)
        occurrence = node_occurrences.get(key, 0)
        node_occurrences[key] = occurrence + 1
        graph["nodes"].append({"id": identifier, "kind": kind, "text": text,
                               "occurrence": occurrence, "evidence": evidence or text})
        return identifier

    def add_clause(intent: str, target: str, evidence: str) -> str:
        identifier = f"c{len(graph['clauses']) + 1}"
        graph["clauses"].append({"id": identifier, "intent": intent, "target": target,
                                 "evidence": evidence})
        return identifier

    for item in claims:
        if not isinstance(item, dict) or set(item) != {"intent", "quote"}:
            error("structure", "Claim mínimo inválido")
            continue
        intent, text = item.get("intent"), item.get("quote")
        if intent not in CLAIM_INTENTS:
            error("intent", "Intent de claim inválido")
            continue
        text, span = _literal(text, "claim.quote", query, occurrences)
        if text is None or span is None:
            continue
        kind = ("location" if intent in {"exclude", "location"}
                else "unresolved" if intent == "unresolved" else "concept")
        node_id = add_node(kind, text, span)
        clause_id = None if intent == "unresolved" else (
            add_clause("want" if intent == "location" else intent, node_id, text))
        claim_nodes.setdefault(text, []).append((node_id, clause_id, span))

    for item in signals:
        if not isinstance(item, dict) or set(item) != {"kind", "quote", "target"}:
            error("structure", "Señal mínima inválida")
            continue
        if item.get("kind") not in MODIFIER_KINDS:
            error("signal", "Tipo de señal inválido")
            continue
        target_text = item.get("target")
        if not isinstance(target_text, str) or not target_text.strip():
            error("structure", "signal.target debe ser texto no vacío")
            continue
        matches = claim_nodes.get(target_text)
        if not matches:
            error("references", f"Señal sin claim objetivo: {target_text}")
            continue
        _node_id, clause_id, target_span = matches[0]
        text, signal_span = _literal(item.get("quote"), "signal.quote", query, occurrences)
        if text is None or signal_span is None or clause_id is None:
            continue
        modifier_id = f"m{len(graph['modifiers']) + 1}"
        graph["modifiers"].append({"id": modifier_id, "kind": item["kind"], "text": text,
                                   "occurrence": 0, "evidence": text})
        start = min(signal_span["start"], target_span["start"])
        end = max(signal_span["end"], target_span["end"])
        graph["qualifies"].append({"modifier": modifier_id, "clause": clause_id,
                                   "evidence": query[start:end]})

    if not graph["nodes"]:
        error("empty_extraction", "La consulta no produjo claims")
    return (None, errors) if errors else (deepcopy(graph), claim_nodes)


def materialize_v3_relations(graph: dict, relations: Any, query: str,
                             claim_nodes: dict[str, list[tuple[str, str | None, dict[str, int]]]]) -> tuple[dict | None, list[dict[str, str]]]:
    """Añade relaciones al grafo parcial de claims sin inventar nodos de preferencia."""
    errors: list[dict[str, str]] = []

    def error(dimension: str, message: str) -> None:
        errors.append({"dimension": dimension, "message": message})

    if not isinstance(graph, dict) or set(graph) != {"clauses", "nodes", "relations", "modifiers", "qualifies"}:
        return None, [{"dimension": "structure", "message": "Grafo parcial inválido"}]
    if not isinstance(relations, list):
        return None, [{"dimension": "structure", "message": "Relations debe ser una lista"}]

    nodes = {item["id"]: item for item in graph["nodes"]}
    clauses = {item["id"]: item for item in graph["clauses"]}
    occurrences: dict[str, int] = {}

    def claim_node(text: Any, role: str) -> tuple[str | None, str | None]:
        if not isinstance(text, str) or not text.strip():
            error("structure", f"{role} debe ser texto no vacío")
            return None, None
        matches = claim_nodes.get(text)
        if not matches:
            error("references", f"{role} no corresponde a un claim: {text}")
            return None, None
        return matches[0][0], matches[0][1]

    for item in relations:
        required = {"subject", "predicate", "references", "evidence"}
        if not isinstance(item, dict) or set(item) != required or not isinstance(item.get("references"), list):
            error("structure", "Relación mínima inválida")
            continue
        subject_id, clause_id = claim_node(item["subject"], "subject")
        if subject_id is None or clause_id is None:
            continue
        predicate, predicate_span = _literal(item.get("predicate"), "relation.predicate", query, occurrences)
        evidence, evidence_span = _literal(item.get("evidence"), "relation.evidence", query, occurrences)
        if predicate is None or evidence is None:
            continue
        if comparison_key(predicate, accent_insensitive=True) not in RELATION_PREDICATES:
            error("predicate", f"Predicado no admitido: {predicate}")
            continue
        references: list[str] = []
        for reference in item["references"]:
            text, span = _literal(reference, "relation.references", query, occurrences)
            if text is None or span is None:
                continue
            existing = claim_nodes.get(text)
            references.append(existing[0][0] if existing else
                              _add_entity(graph, text, span, occurrences))
        if not references:
            error("references", "Relación sin referentes literales distintos del sujeto")
            continue
        if evidence_span["start"] > predicate_span["start"] or evidence_span["end"] < predicate_span["end"]:
            error("literalness", "La evidencia no cubre el predicado")
            continue
        graph["relations"].append({"id": f"r{len(graph['relations']) + 1}", "clause": clause_id,
                                   "predicate": predicate, "predicate_occurrence": 0,
                                   "arguments": [subject_id, *references], "evidence": evidence})

    if errors:
        return None, errors
    return graph, []


def _add_entity(graph: dict, text: str, span: dict, occurrences: dict[str, int]) -> str:
    key = comparison_key(text, accent_insensitive=False)
    occurrence = occurrences.get(key, 0)
    occurrences[key] = occurrence + 1
    identifier = f"n{len(graph['nodes']) + 1}"
    graph["nodes"].append({"id": identifier, "kind": "entity", "text": text,
                           "occurrence": occurrence, "evidence": text})
    return identifier


def materialize_v3_graph(data_a: dict, data_b: dict, query: str) -> tuple[dict | None, list[dict[str, str]]]:
    """Une claims, señales y relaciones en un grafo V3 válido."""
    claims = data_a.get("claims") if isinstance(data_a, dict) else None
    signals = data_a.get("signals") if isinstance(data_a, dict) else None
    graph, claim_nodes_or_errors = materialize_v3_claims(claims, signals, query)
    if graph is None:
        return None, claim_nodes_or_errors  # type: ignore[return-value]
    claim_nodes = claim_nodes_or_errors  # type: ignore[assignment]
    relations = data_b.get("relations", []) if isinstance(data_b, dict) else []
    graph, relation_errors = materialize_v3_relations(graph, relations, query, claim_nodes)
    if graph is None:
        return None, relation_errors  # type: ignore[return-value]
    return graph, []
