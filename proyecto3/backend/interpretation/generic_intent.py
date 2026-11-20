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


GENERIC_INTENT_SCHEMA = _object({
    "claims": {"type": "array", "items": _object({
        "intent": {"type": "string", "enum": sorted(CLAIM_INTENTS)},
        "quote": {"type": "string"},
    })},
    "relations": {"type": "array", "items": _object({
        "subject": {"type": "string"}, "predicate": {"type": "string"},
        "references": {"type": "array", "items": {"type": "string"}, "minItems": 1},
        "evidence": {"type": "string"},
    })},
    "signals": {"type": "array", "items": _object({
        "kind": {"type": "string", "enum": sorted(MODIFIER_KINDS)},
        "quote": {"type": "string"}, "target": {"type": "string"},
    })},
})


def materialize_generic_intent(data: Any, query: str) -> tuple[dict | None, list[dict[str, str]]]:
    """Convierte intención plana, ya validada sintácticamente, al grafo V3 canónico."""
    errors: list[dict[str, str]] = []

    def error(dimension: str, message: str) -> None:
        errors.append({"dimension": dimension, "message": message})

    if not isinstance(data, dict) or set(data) != {"claims", "relations", "signals"}:
        return None, [{"dimension": "structure", "message": "Intención mínima inválida"}]
    if any(not isinstance(data[key], list) for key in data):
        return None, [{"dimension": "structure", "message": "Listas de intención inválidas"}]

    occurrences: dict[str, int] = {}

    def literal(value: Any, label: str) -> tuple[str | None, dict | None]:
        if not isinstance(value, str) or not value.strip():
            error("structure", f"{label} debe ser texto no vacío")
            return None, None
        key = comparison_key(value, accent_insensitive=False)
        occurrence = occurrences.get(key, 0)
        try:
            span = locate_span(query, value, occurrence)
        except ValueError:
            try:
                recovered = recover_case_literal(query, value, occurrence)
                value, span = recovered["text"], recovered
            except ValueError as exc:
                error("literalness", f"{label}: {exc}")
                return None, None
        occurrences[key] = occurrence + 1
        return span["text"], span

    graph = {"clauses": [], "nodes": [], "relations": [], "modifiers": [], "qualifies": []}
    claim_nodes: dict[str, list[tuple[str, str, dict]]] = {}

    # Nodes must carry occurrence among equal texts, not their global source position.
    node_occurrences: dict[str, int] = {}

    def add_mention(kind: str, text: str, span: dict, evidence: str | None = None) -> str:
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

    for item in data["claims"]:
        if not isinstance(item, dict) or set(item) != {"intent", "quote"}:
            error("structure", "Claim mínimo inválido")
            continue
        intent, text = item.get("intent"), item.get("quote")
        if intent not in CLAIM_INTENTS:
            error("intent", "Intent de claim inválido")
            continue
        text, span = literal(text, "claim.quote")
        if text is None:
            continue
        kind = "location" if intent in {"exclude", "location"} else ("unresolved" if intent == "unresolved" else "concept")
        node_id = add_mention(kind, text, span)
        clause_id = None if intent == "unresolved" else add_clause("want" if intent == "location" else intent, node_id, text)
        claim_nodes.setdefault(text, []).append((node_id, clause_id, span))

    def claim_node(text: Any, role: str) -> tuple[str | None, str | None, dict | None]:
        if not isinstance(text, str) or not text.strip():
            error("structure", f"{role} debe ser texto no vacío")
            return None, None, None
        matches = claim_nodes.get(text)
        if not matches:
            error("references", f"{role} no corresponde a un claim")
            return None, None, None
        return matches[0]

    for item in data["relations"]:
        required = {"subject", "predicate", "references", "evidence"}
        if not isinstance(item, dict) or set(item) != required or not isinstance(item.get("references"), list):
            error("structure", "Relación mínima inválida")
            continue
        subject_id, clause_id, _ = claim_node(item["subject"], "subject")
        predicate, predicate_span = literal(item.get("predicate"), "relation.predicate")
        evidence, evidence_span = literal(item.get("evidence"), "relation.evidence")
        if subject_id is None or clause_id is None or predicate is None or evidence is None:
            continue
        if comparison_key(predicate, accent_insensitive=True) not in RELATION_PREDICATES:
            error("predicate", f"Predicado no admitido: {predicate}")
            continue
        references = []
        for reference in item["references"]:
            text, span = literal(reference, "relation.references")
            if text is None:
                continue
            existing = claim_nodes.get(text)
            references.append(existing[0][0] if existing else add_mention("entity", text, span))
        if not references:
            error("references", "Relación sin referentes literales")
            continue
        if evidence_span["start"] > predicate_span["start"] or evidence_span["end"] < predicate_span["end"]:
            error("literalness", "La evidencia no cubre el predicado")
            continue
        graph["relations"].append({"id": f"r{len(graph['relations']) + 1}", "clause": clause_id,
                                   "predicate": predicate, "predicate_occurrence": 0,
                                   "arguments": [subject_id, *references], "evidence": evidence})

    for item in data["signals"]:
        if not isinstance(item, dict) or set(item) != {"kind", "quote", "target"}:
            error("structure", "Señal mínima inválida")
            continue
        if item.get("kind") not in MODIFIER_KINDS:
            error("signal", "Tipo de señal inválido")
            continue
        target_id, clause_id, target_span = claim_node(item.get("target"), "signal.target")
        text, signal_span = literal(item.get("quote"), "signal.quote")
        if target_id is None or clause_id is None or text is None:
            continue
        modifier_id = f"m{len(graph['modifiers']) + 1}"
        graph["modifiers"].append({"id": modifier_id, "kind": item["kind"], "text": text,
                                   "occurrence": 0, "evidence": text})
        start, end = sorted((signal_span["start"], target_span["start"]))[0], max(signal_span["end"], target_span["end"])
        graph["qualifies"].append({"modifier": modifier_id, "clause": clause_id,
                                   "evidence": query[start:end]})

    if not graph["nodes"]:
        error("empty_extraction", "La consulta no produjo claims")
    return (None, errors) if errors else (deepcopy(graph), [])
