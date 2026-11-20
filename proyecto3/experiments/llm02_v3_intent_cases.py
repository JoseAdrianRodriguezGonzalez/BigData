"""Oráculo semántico para los casos humanos V3 escritos en Markdown."""
from __future__ import annotations

import re
from pathlib import Path


QUOTES = re.compile(r"«([^»]+)»")
CASE_SPLIT = re.compile(r"^### Caso:\s*\d+\s*$", re.MULTILINE)


def _section(text: str, title: str) -> str:
    match = re.search(rf"^\*\*{re.escape(title)}:\*\*\s*$([\s\S]*?)(?=^\*\*|\Z)", text,
                      re.MULTILINE)
    return match.group(1) if match else ""


def _items(section: str, label: str) -> list[str]:
    match = re.search(rf"^- {re.escape(label)}:\s*(.*)$", section, re.MULTILINE)
    if not match or match.group(1).strip() == "Ninguna":
        return []
    return QUOTES.findall(match.group(1))


def _relations(section: str) -> list[dict]:
    if "Ninguna" in section:
        return []
    pattern = re.compile(
        r"^- Sujeto: «(?P<subject>[^»]+)»\s*\n\s+Predicado literal: «(?P<predicate>[^»]+)»"
        r"\s*\n\s+Referentes: (?P<references>[^\n]+)\s*\n\s+Intención de la cláusula: (?P<intent>[^\n]+)"
        r"\s*\n\s+Fragmento completo que respalda la relación: «(?P<evidence>[^»]+)»",
        re.MULTILINE,
    )
    return [{"subject": item["subject"], "predicate": item["predicate"],
             "references": QUOTES.findall(item["references"]), "intent": item["intent"].strip(),
             "evidence": item["evidence"]} for item in pattern.finditer(section)]


def _signals(section: str) -> list[dict]:
    pattern = re.compile(r"^- Tipo: (?P<kind>obligatoria|flexible|prioridad)\s*\n"
                         r"\s+Texto literal: «(?P<text>[^»]+)»\s*\n"
                         r"\s+A qué petición afecta: «(?P<target>[^»]+)»", re.MULTILINE)
    return [{"kind": {"obligatoria": "mandatory", "flexible": "flexible", "prioridad": "priority"}[item["kind"]],
             "text": item["text"], "target": item["target"]} for item in pattern.finditer(section)]


def load_intent_cases(path: Path) -> list[dict]:
    """Carga el formato humano sin exponer detalles técnicos del grafo en Markdown."""
    cases = []
    for block in CASE_SPLIT.split(path.read_text(encoding="utf-8"))[1:]:
        query_match = re.search(r"^> (.+)$", _section(block, "Consulta"), re.MULTILINE)
        intent = _section(block, "Intención esperada")
        relations = _relations(_section(block, "Relaciones explícitas"))
        if not query_match:
            raise ValueError(f"Caso sin consulta en {path}")
        cases.append({
            "query": query_match.group(1),
            "want": _items(intent, "Peticiones independientes"),
            "avoid": _items(intent, "Rechazos independientes"),
            "exclude": _items(intent, "Exclusiones de destino"),
            "location": _items(intent, "Ubicaciones solicitadas"),
            "unresolved": _items(intent, "Expresiones ambiguas o no resueltas"),
            "relations": relations,
            "signals": _signals(_section(block, "Señales de alcance")),
        })
    return cases


def compare_intent_case(case: dict, graph: dict | None) -> list[dict[str, str]]:
    """Compara significado, no IDs ni offsets generados por el modelo."""
    if graph is None:
        return [{"dimension": "graph", "message": "No se obtuvo un grafo V3"}]
    nodes = {item["id"]: item for item in graph["nodes"]}
    clauses = graph["clauses"]
    errors = []

    def clause_texts(intent, kind=None):
        return sorted(nodes[item["target"]]["text"] for item in clauses
                      if item["intent"] == intent and (kind is None or nodes[item["target"]]["kind"] == kind))

    expected = {
        "want": sorted(case["want"]), "avoid": sorted(case["avoid"]),
        "exclude": sorted(case["exclude"]), "location": sorted(case["location"]),
        "unresolved": sorted(case["unresolved"]),
    }
    actual = {
        "want": clause_texts("want", "concept"), "avoid": clause_texts("avoid", "concept"),
        "exclude": clause_texts("exclude", "location"),
        "location": sorted(item["text"] for item in nodes.values() if item["kind"] == "location"
                           and item["id"] not in {clause["target"] for clause in clauses if clause["intent"] == "exclude"}),
        "unresolved": sorted(item["text"] for item in nodes.values() if item["kind"] == "unresolved"),
    }
    for field in expected:
        if actual[field] != expected[field]:
            errors.append({"dimension": field, "message": f"{field} distinto: {actual[field]}"})

    actual_relations = sorted((item["predicate"], nodes[item["arguments"][0]]["text"],
                               tuple(nodes[arg]["text"] for arg in item["arguments"][1:]))
                              for item in graph["relations"])
    expected_relations = sorted((item["predicate"], item["subject"], tuple(item["references"]))
                                for item in case["relations"])
    if actual_relations != expected_relations:
        errors.append({"dimension": "relations", "message": "Relaciones distintas de la intención humana"})

    modifier_by_id = {item["id"]: item for item in graph["modifiers"]}
    clause_by_id = {item["id"]: item for item in clauses}
    actual_signals = sorted((modifier_by_id[item["modifier"]]["kind"], modifier_by_id[item["modifier"]]["text"],
                             nodes[clause_by_id[item["clause"]]["target"]]["text"])
                            for item in graph["qualifies"])
    expected_signals = sorted((item["kind"], item["text"], item["target"]) for item in case["signals"])
    if actual_signals != expected_signals:
        errors.append({"dimension": "signals", "message": "Señales o alcance distintos de la intención humana"})
    return errors
