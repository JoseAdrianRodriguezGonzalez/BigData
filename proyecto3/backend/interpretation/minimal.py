"""Contrato experimental V0: extracción literal mínima antes de construir V1."""
import re

from backend.interpretation.query_graph import SIGNALS, validate_graph
from backend.interpretation.text import comparison_key, locate_span


CLAIM_KINDS = {"want", "avoid", "exclude", "location", "unresolved"}
SIGNAL_KINDS = {"mandatory", "flexible", "priority"}


def _object(properties):
    return {"type": "object", "properties": properties,
            "required": list(properties), "additionalProperties": False}


MINIMAL_SCHEMA = _object({
    "claims": {"type": "array", "items": _object({
        "kind": {"type": "string", "enum": sorted(CLAIM_KINDS)},
        "quote": {"type": "string"},
    })},
    "signals": {"type": "array", "items": _object({
        "kind": {"type": "string", "enum": sorted(SIGNAL_KINDS)},
        "quote": {"type": "string"},
    })},
})


def validate_minimal(data, query):
    errors, warnings = [], []
    if not isinstance(data, dict) or set(data) != {"claims", "signals"} or any(not isinstance(data[key], list) for key in ("claims", "signals")):
        return {"valid": False, "errors": [{"dimension": "structure", "message": "Se requieren claims y signals"}], "data": None}
    seen = set()
    for claim in data["claims"]:
        if not isinstance(claim, dict) or set(claim) != {"kind", "quote"} or claim.get("kind") not in CLAIM_KINDS or not isinstance(claim.get("quote"), str) or not claim["quote"].strip():
            errors.append({"dimension": "structure", "message": "Claim mínimo inválido"}); continue
        try:
            locate_span(query, claim["quote"])
        except ValueError as exc:
            errors.append({"dimension": "literalness", "message": f"Claim inválido: {exc}"})
        identity = (claim["kind"], claim["quote"])
        if identity in seen:
            errors.append({"dimension": "duplicates", "message": "Claim repetido"})
        seen.add(identity)
    for signal in data["signals"]:
        if not isinstance(signal, dict) or set(signal) != {"kind", "quote"} or signal.get("kind") not in SIGNAL_KINDS or not isinstance(signal.get("quote"), str) or not signal["quote"].strip():
            errors.append({"dimension": "structure", "message": "Señal mínima inválida"}); continue
        try:
            locate_span(query, signal["quote"])
        except ValueError as exc:
            warnings.append({"dimension": "literalness", "message": f"Señal descartada: {exc}"})
            continue
        if comparison_key(signal["quote"], accent_insensitive=True) not in SIGNALS[signal["kind"]]:
            warnings.append({"dimension": "signal", "message": "Señal no permitida descartada"})
    return {"valid": not errors, "errors": errors, "warnings": warnings, "data": data if not errors else None}


def minimal_to_v1(data, query):
    """Construye V1 con IDs y enlaces deterministas; ante ambigüedad no enlaza."""
    checked = validate_minimal(data, query)
    if not checked["valid"]:
        return None, checked["errors"]
    nodes, edges, spans = [], [], {}
    def add(kind, text, evidence):
        node_id = f"n{len(nodes)}"
        span = locate_span(query, text)
        nodes.append({"id": node_id, "kind": kind, "text": text, "occurrence": 0, "evidence": evidence})
        spans[node_id] = span
        return node_id
    target_ids = []
    for claim in data["claims"]:
        quote, kind = claim["quote"], claim["kind"]
        if kind == "avoid":
            text = re.sub(r"^(?:no quiero(?: ir a)?|sin|nada de|evita|evitar|evito|no tener|no hubiera)\s+", "", quote, flags=re.IGNORECASE)
            target_ids.append(add(kind, text, quote))
        else:
            target_ids.append(add(kind, quote, quote))
    # A signal applies only when exactly one claim begins after it before punctuation.
    for signal in data["signals"]:
        if comparison_key(signal["quote"], accent_insensitive=True) not in SIGNALS[signal["kind"]]:
            continue
        try:
            signal_span = locate_span(query, signal["quote"])
        except ValueError:
            continue
        end = min((index for index in (query.find(".", signal_span["end"]), query.find(";", signal_span["end"]), query.find(",", signal_span["end"])) if index >= 0), default=len(query))
        candidates = [node_id for node_id in target_ids if nodes[int(node_id[1:])]["kind"] in {"want", "avoid", "location"} and signal_span["end"] <= spans[node_id]["start"] < end]
        if len(candidates) != 1:
            continue
        source = add(signal["kind"], signal["quote"], signal["quote"])
        target = candidates[0]
        target_span = spans[target]
        edges.append({"source": source, "target": target, "relation": "modifies", "evidence": query[signal_span["start"]:target_span["end"]]})
    graph = {"nodes": nodes, "edges": edges}
    result = validate_graph(graph, query)
    return (graph if result["valid"] else None), result["errors"]
