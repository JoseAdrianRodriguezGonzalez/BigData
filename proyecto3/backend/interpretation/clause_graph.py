"""Contrato experimental V2: raíces, cláusulas y relaciones reificadas."""
from copy import deepcopy

from backend.interpretation.query_graph import SIGNALS
from backend.interpretation.text import comparison_key, locate_span


ROOT_KINDS = {"want", "avoid", "exclude"}
MODIFIER_KINDS = {"mandatory", "flexible", "priority"}
TARGET_KINDS = {"feature", "location", "entity", "unresolved"}
RELATION_KINDS = {"near", "in"}


def _object(properties):
    return {"type": "object", "properties": properties,
            "required": list(properties), "additionalProperties": False}


CLAUSE_GRAPH_SCHEMA = _object({
    "roots": {"type": "array", "items": _object({
        "id": {"type": "string"}, "kind": {"type": "string", "enum": sorted(ROOT_KINDS)},
    })},
    "modifiers": {"type": "array", "items": _object({
        "id": {"type": "string"}, "kind": {"type": "string", "enum": sorted(MODIFIER_KINDS)},
        "text": {"type": "string"}, "occurrence": {"type": "integer", "minimum": 0},
        "evidence": {"type": "string"},
    })},
    "clauses": {"type": "array", "items": _object({
        "id": {"type": "string"}, "root": {"type": "string"},
        "target": {"type": "string"}, "evidence": {"type": "string"},
    })},
    "nodes": {"type": "array", "items": _object({
        "id": {"type": "string"}, "kind": {"type": "string", "enum": sorted(TARGET_KINDS)},
        "text": {"type": "string"}, "occurrence": {"type": "integer", "minimum": 0},
        "evidence": {"type": "string"},
    })},
    "relations": {"type": "array", "items": _object({
        "id": {"type": "string"}, "kind": {"type": "string", "enum": sorted(RELATION_KINDS)},
        "clause": {"type": "string"}, "subject": {"type": "string"},
        "object": {"type": "string"}, "evidence": {"type": "string"},
    })},
    "qualifies": {"type": "array", "items": _object({
        "modifier": {"type": "string"}, "clause": {"type": "string"}, "evidence": {"type": "string"},
    })},
})


def validate_clause_graph(graph, query):
    """Valida V2 sin fusionar cláusulas ni relaciones de procedencia distinta."""
    errors, spans = [], {}
    def error(dimension, message):
        errors.append({"dimension": dimension, "message": message})
    required = {"roots", "modifiers", "clauses", "nodes", "relations", "qualifies"}
    if not isinstance(query, str) or not query.strip():
        return {"valid": False, "errors": [{"dimension": "input", "message": "Consulta vacía"}], "graph": None}
    if not isinstance(graph, dict) or set(graph) != required or any(not isinstance(graph[key], list) for key in required):
        return {"valid": False, "errors": [{"dimension": "structure", "message": "Estructura V2 inválida"}], "graph": None}
    ids, roots, modifiers, nodes, clauses = set(), {}, {}, {}, {}
    def add(item, target, allowed, literal=True):
        if not isinstance(item, dict) or not isinstance(item.get("id"), str) or not item["id"] or item["id"] in ids or item.get("kind") not in allowed:
            error("structure", "Nodo V2 inválido")
            return
        ids.add(item["id"]); target[item["id"]] = item
        if literal:
            if any(not isinstance(item.get(key), str) or not item[key].strip() for key in ("text", "evidence")) or type(item.get("occurrence")) is not int or item["occurrence"] < 0:
                error("structure", "Mención V2 inválida"); return
            try:
                span = locate_span(query, item["text"], item["occurrence"])
                if not any(query[start:start + len(item["evidence"])] == item["evidence"] and start <= span["start"] and span["end"] <= start + len(item["evidence"]) for start in range(len(query))):
                    raise ValueError("Evidencia no literal o no cubre la aparición")
                spans[item["id"]] = span
            except ValueError as exc:
                error("literalness", f"{item['id']}: {exc}")
    for root in graph["roots"]:
        add(root, roots, ROOT_KINDS, literal=False)
    for modifier in graph["modifiers"]:
        add(modifier, modifiers, MODIFIER_KINDS)
        if modifier.get("kind") in MODIFIER_KINDS and comparison_key(modifier.get("text", ""), accent_insensitive=True) not in SIGNALS[modifier["kind"]]:
            error("signal", f"Señal no cubierta por las reglas explícitas: {modifier.get('text')}")
    for node in graph["nodes"]:
        add(node, nodes, TARGET_KINDS)
    for clause in graph["clauses"]:
        if not isinstance(clause, dict) or set(clause) != {"id", "root", "target", "evidence"} or any(not isinstance(clause.get(key), str) or not clause[key] for key in clause):
            error("structure", "Cláusula V2 inválida"); continue
        if clause["id"] in ids:
            error("references", f"ID repetido: {clause['id']}"); continue
        ids.add(clause["id"]); clauses[clause["id"]] = clause
        root, target = roots.get(clause["root"]), nodes.get(clause["target"])
        if root is None or target is None:
            error("references", "Cláusula sin raíz u objetivo válido"); continue
        if root["kind"] == "exclude" and target["kind"] != "location":
            error("relations", "exclude solo puede apuntar a location")
        if root["kind"] != "exclude" and target["kind"] == "location" and root["kind"] == "avoid":
            error("relations", "avoid no puede apuntar a location")
        span = spans.get(target["id"])
        if span is None or not any(query[start:start + len(clause["evidence"])] == clause["evidence"] and start <= span["start"] and span["end"] <= start + len(clause["evidence"]) for start in range(len(query))):
            error("literalness", "Evidencia de cláusula no cubre su objetivo")
    for relation in graph["relations"]:
        if not isinstance(relation, dict) or set(relation) != {"id", "kind", "clause", "subject", "object", "evidence"} or any(not isinstance(relation.get(key), str) or not relation[key] for key in relation):
            error("structure", "Relación V2 inválida"); continue
        if relation["id"] in ids or relation["kind"] not in RELATION_KINDS:
            error("references", "ID o tipo de relación inválido"); continue
        ids.add(relation["id"])
        clause, subject, object_ = clauses.get(relation["clause"]), nodes.get(relation["subject"]), nodes.get(relation["object"])
        if clause is None or subject is None or object_ is None or subject is object_:
            error("references", "Relación sin cláusula, sujeto u objeto válido"); continue
        if clause["target"] != subject["id"]:
            error("scope", "El sujeto de relación debe ser el objetivo de su cláusula")
        a, b = spans.get(subject["id"]), spans.get(object_["id"])
        if a is None or b is None or not any(query[start:start + len(relation["evidence"])] == relation["evidence"] and start <= min(a["start"], b["start"]) and max(a["end"], b["end"]) <= start + len(relation["evidence"]) for start in range(len(query))):
            error("literalness", "Evidencia de relación no cubre sujeto y objeto")
    for link in graph["qualifies"]:
        if not isinstance(link, dict) or set(link) != {"modifier", "clause", "evidence"} or any(not isinstance(link.get(key), str) or not link[key] for key in link):
            error("structure", "Calificador V2 inválido"); continue
        modifier, clause = modifiers.get(link["modifier"]), clauses.get(link["clause"])
        if modifier is None or clause is None:
            error("references", "Calificador sin modificador o cláusula válida"); continue
        a, b = spans.get(modifier["id"]), spans.get(nodes[clause["target"]]["id"])
        if a is None or b is None or not any(query[start:start + len(link["evidence"])] == link["evidence"] and start <= min(a["start"], b["start"]) and max(a["end"], b["end"]) <= start + len(link["evidence"]) for start in range(len(query))):
            error("literalness", "Evidencia de calificador no cubre ambos extremos")
    enriched = deepcopy(graph)
    return {"valid": not errors, "errors": errors, "graph": enriched if not errors else None}


def clause_graph_to_v1(graph):
    """Proyecta V2 al contrato V1; REC conserva su tratamiento seguro de relaciones."""
    roots = {item["id"]: item for item in graph["roots"]}
    nodes = {item["id"]: item for item in graph["nodes"]}
    modifiers = {item["id"]: item for item in graph["modifiers"]}
    result = {"nodes": [], "edges": []}
    target_ids, modifier_ids = {}, {}
    def add_target(node, kind):
        key = (node["id"], kind)
        if key not in target_ids:
            target_ids[key] = f"n{len(result['nodes'])}"
            result["nodes"].append({"id": target_ids[key], "kind": kind, "text": node["text"], "occurrence": node["occurrence"], "evidence": node["evidence"]})
        return target_ids[key]
    clauses = {item["id"]: item for item in graph["clauses"]}
    for node in graph["nodes"]:
        if node["kind"] == "unresolved":
            add_target(node, "unresolved")
    for clause in graph["clauses"]:
        root, target = roots[clause["root"]], nodes[clause["target"]]
        kind = "exclude" if root["kind"] == "exclude" else ("location" if target["kind"] == "location" else root["kind"])
        add_target(target, kind)
    for relation in graph["relations"]:
        clause, subject, object_ = clauses[relation["clause"]], nodes[relation["subject"]], nodes[relation["object"]]
        root = roots[clause["root"]]
        source = add_target(subject, root["kind"])
        target = add_target(object_, "entity")
        result["edges"].append({"source": source, "target": target, "relation": relation["kind"], "evidence": relation["evidence"]})
    for link in graph["qualifies"]:
        modifier, clause = modifiers[link["modifier"]], clauses[link["clause"]]
        root, target = roots[clause["root"]], nodes[clause["target"]]
        target_id = add_target(target, "exclude" if root["kind"] == "exclude" else (root["kind"] if target["kind"] != "location" else "location"))
        source_id = modifier_ids.get(modifier["id"])
        if source_id is None:
            source_id = f"n{len(result['nodes'])}"
            modifier_ids[modifier["id"]] = source_id
            result["nodes"].append({"id": source_id, "kind": modifier["kind"], "text": modifier["text"], "occurrence": modifier["occurrence"], "evidence": modifier["evidence"]})
        result["edges"].append({"source": source_id, "target": target_id, "relation": "modifies", "evidence": link["evidence"]})
    return result
