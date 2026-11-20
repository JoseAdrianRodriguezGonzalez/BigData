"""Oráculo semántico para los casos humanos V3 escritos en Markdown."""
from __future__ import annotations

import re
from pathlib import Path


QUOTES = re.compile(r"«([^»]+)»")
CASE_SPLIT = re.compile(r"^### Caso:\s*\d+\s*$", re.MULTILINE)

# Determinadores que no deben penalizarse al comparar intención humana.
# Nunca se eliminan palabras con significado turístico propio.
DETERMINERS = {
    "el", "la", "los", "las", "un", "una", "unos", "unas",
}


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


def _normalize_text(text: str) -> str:
    """Normaliza para comparación: quita determinadores sueltos y normaliza espacios."""
    words = [w for w in text.lower().split() if w not in DETERMINERS]
    return " ".join(words)


def _texts_match(human_text: str, model_text: str) -> bool:
    """Devuelve True si las frases tienen el mismo contenido semántico sin penalizar determinadores."""
    return _normalize_text(human_text) == _normalize_text(model_text)


def compare_intent_case(case: dict, graph: dict | None) -> list[dict[str, str]]:
    """Compara significado, no IDs ni offsets generados por el modelo.

    Los subjects de relations no se cuentan como wants independientes.
    """
    if graph is None:
        return [{"dimension": "graph", "message": "No se obtuvo un grafo V3"}]
    nodes = {item["id"]: item for item in graph["nodes"]}
    clauses = graph["clauses"]
    errors = []

    # Identificar nodos que son subject de alguna relación.
    relation_subject_nodes = set()
    for relation in graph["relations"]:
        if relation["arguments"]:
            relation_subject_nodes.add(relation["arguments"][0])

    def clause_texts(intent: str, kind: str | None = None) -> list[str]:
        return sorted(
            nodes[item["target"]]["text"]
            for item in clauses
            if item["intent"] == intent
            and item["target"] not in relation_subject_nodes
            and (kind is None or nodes[item["target"]]["kind"] == kind)
        )

    expected = {
        "want": sorted(case["want"]),
        "avoid": sorted(case["avoid"]),
        "exclude": sorted(case["exclude"]),
        "location": sorted(case["location"]),
        "unresolved": sorted(case["unresolved"]),
    }
    actual_fields = {
        "want": [_normalize_text(x) for x in clause_texts("want", "concept")],
        "avoid": [_normalize_text(x) for x in clause_texts("avoid", "concept")],
        "exclude": [_normalize_text(x) for x in clause_texts("exclude", "location")],
        "location": [_normalize_text(item["text"]) for item in nodes.values()
                     if item["kind"] == "location"
                     and item["id"] not in {clause["target"] for clause in clauses if clause["intent"] == "exclude"}],
        "unresolved": [_normalize_text(item["text"]) for item in nodes.values()
                       if item["kind"] == "unresolved"],
    }
    for field in expected:
        expected_norm = [_normalize_text(x) for x in expected[field]]
        actual_norm = actual_fields[field]
        if expected_norm != actual_norm:
            errors.append({
                "dimension": field,
                "message": f"{field} distinto. Esperado: {expected[field]}. Obtenido: {actual_fields[field]}",
            })

    actual_relations = sorted(
        (item["predicate"],
         nodes[item["arguments"][0]]["text"],
         tuple(nodes[arg]["text"] for arg in item["arguments"][1:]))
        for item in graph["relations"]
    )
    expected_relations = sorted(
        (item["predicate"], item["subject"], tuple(item["references"]))
        for item in case["relations"]
    )
    if len(actual_relations) != len(expected_relations):
        errors.append({
            "dimension": "relations",
            "message": f"Número de relaciones distinto. Esperado: {len(expected_relations)}. Obtenido: {len(actual_relations)}",
        })
    else:
        for (ep, es, erefs), (ap, asub, arefs) in zip(expected_relations, actual_relations):
            if ep != ap:
                errors.append({"dimension": "relations", "message": f"Predicado distinto: '{ep}' vs '{ap}'"})
            if not _texts_match(es, asub):
                errors.append({"dimension": "relations", "message": f"Subject distinto: '{es}' vs '{asub}'"})
            if len(erefs) != len(arefs):
                errors.append({"dimension": "relations", "message": "Número de referentes distinto"})
            else:
                for eh, ah in zip(erefs, arefs):
                    if not _texts_match(eh, ah):
                        errors.append({"dimension": "relations", "message": f"Referente distinto: '{eh}' vs '{ah}'"})

    modifier_by_id = {item["id"]: item for item in graph["modifiers"]}
    clause_by_id = {item["id"]: item for item in clauses}
    actual_signals = sorted(
        (modifier_by_id[item["modifier"]]["kind"],
         modifier_by_id[item["modifier"]]["text"],
         nodes[clause_by_id[item["clause"]]["target"]]["text"])
        for item in graph["qualifies"]
        if item["modifier"] in modifier_by_id
        and item["clause"] in clause_by_id
        and clause_by_id[item["clause"]]["target"] in nodes
    )
    expected_signals = sorted(
        (item["kind"], item["text"], item["target"]) for item in case["signals"]
    )
    if len(actual_signals) != len(expected_signals):
        errors.append({
            "dimension": "signals",
            "message": f"Número de señales distinto. Esperado: {len(expected_signals)}. Obtenido: {len(actual_signals)}",
        })
    else:
        for (akind, atext, atarget), (ekind, etext, etarget) in zip(actual_signals, expected_signals):
            if akind != ekind:
                errors.append({"dimension": "signals", "message": f"Tipo de señal distinto: '{akind}' vs '{ekind}'"})
            if not _texts_match(atext, etext):
                errors.append({"dimension": "signals", "message": f"Texto de señal distinto: '{atext}' vs '{etext}'"})
            if not _texts_match(atarget, etarget):
                errors.append({"dimension": "signals", "message": f"Target de señal distinto: '{atarget}' vs '{etarget}'"})

    return errors


def compare_case_fields(case: dict, graph: dict | None) -> dict[str, dict]:
    """Devuelve métricas separadas por etapa para diagnóstico."""
    result = {
        "claims": {"passed": False, "errors": []},
        "signals": {"passed": False, "errors": []},
        "relations": {"passed": False, "errors": []},
        "graph_valid": False,
    }

    if graph is None:
        result["claims"]["errors"] = [{"dimension": "graph", "message": "No se obtuvo un grafo V3"}]
        result["claims"]["passed"] = False
        result["signals"]["passed"] = False
        result["relations"]["passed"] = False
        return result

    nodes = {item["id"]: item for item in graph["nodes"]}
    clauses = graph["clauses"]
    relation_subject_nodes = set()
    for relation in graph["relations"]:
        if relation["arguments"]:
            relation_subject_nodes.add(relation["arguments"][0])

    def clause_texts(intent: str, kind: str | None = None) -> list[str]:
        return sorted(
            nodes[item["target"]]["text"]
            for item in clauses
            if item["intent"] == intent
            and item["target"] not in relation_subject_nodes
            and (kind is None or nodes[item["target"]]["kind"] == kind)
        )

    # Claims comparados por etapas.
    actual_want = [_normalize_text(x) for x in clause_texts("want", "concept")]
    expected_want = [_normalize_text(x) for x in sorted(case["want"])]
    result["claims"]["errors"] = []
    if actual_want != expected_want:
        result["claims"]["errors"].append({
            "dimension": "want",
            "message": f"want esperado: {sorted(case['want'])}, obtenido: {actual_want}",
        })
    result["claims"]["passed"] = len(result["claims"]["errors"]) == 0

    actual_avoid = [_normalize_text(x) for x in clause_texts("avoid", "concept")]
    expected_avoid = [_normalize_text(x) for x in sorted(case["avoid"])]
    actual_exclude = [_normalize_text(x) for x in clause_texts("exclude", "location")]
    expected_exclude = [_normalize_text(x) for x in sorted(case["exclude"])]
    result["claims"]["errors"] = result["claims"]["errors"] or []
    if actual_avoid != expected_avoid:
        result["claims"]["errors"].append({
            "dimension": "avoid",
            "message": f"avoid esperado: {sorted(case['avoid'])}, obtenido: {actual_avoid}",
        })
    if actual_exclude != expected_exclude:
        result["claims"]["errors"].append({
            "dimension": "exclude",
            "message": f"exclude esperado: {sorted(case['exclude'])}, obtenido: {actual_exclude}",
        })

    actual_location = sorted(
        [_normalize_text(item["text"]) for item in nodes.values()
         if item["kind"] == "location"
         and item["id"] not in {clause["target"] for clause in clauses if clause["intent"] == "exclude"}]
    )
    expected_location = [_normalize_text(x) for x in sorted(case["location"])]
    if actual_location != expected_location:
        result["claims"]["errors"].append({
            "dimension": "location",
            "message": f"location esperado: {sorted(case['location'])}, obtenido: {actual_location}",
        })
    result["claims"]["passed"] = len(result["claims"]["errors"]) == 0

    # Signals.
    modifier_by_id = {item["id"]: item for item in graph["modifiers"]}
    clause_by_id = {item["id"]: item for item in clauses}
    actual_signals = sorted(
        (modifier_by_id[item["modifier"]]["kind"],
         modifier_by_id[item["modifier"]]["text"],
         nodes[clause_by_id[item["clause"]]["target"]]["text"])
        for item in graph["qualifies"]
        if item["modifier"] in modifier_by_id
        and item["clause"] in clause_by_id
        and clause_by_id[item["clause"]]["target"] in nodes
    )
    expected_signals = sorted(
        (item["kind"], item["text"], item["target"]) for item in case["signals"]
    )
    result["signals"]["errors"] = []
    if actual_signals != expected_signals:
        result["signals"]["errors"].append({
            "dimension": "signals",
            "message": f"señales esperado: {expected_signals}, obtenido: {actual_signals}",
        })
    result["signals"]["passed"] = len(result["signals"]["errors"]) == 0

    # Relations.
    actual_relations = sorted(
        (item["predicate"],
         nodes[item["arguments"][0]]["text"],
         tuple(nodes[arg]["text"] for arg in item["arguments"][1:]))
        for item in graph["relations"]
    )
    expected_relations = sorted(
        (item["predicate"], item["subject"], tuple(item["references"]))
        for item in case["relations"]
    )
    result["relations"]["errors"] = []
    if actual_relations != expected_relations:
        result["relations"]["errors"].append({
            "dimension": "relations",
            "message": f"relaciones esperado: {expected_relations}, obtenido: {actual_relations}",
        })
    result["relations"]["passed"] = len(result["relations"]["errors"]) == 0

    result["graph_valid"] = (
        result["claims"]["passed"]
        and result["signals"]["passed"]
        and result["relations"]["passed"]
    )

    return result
