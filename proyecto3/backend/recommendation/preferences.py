"""Contrato inicial REC-01 y validación conservadora REC-02.

No interpreta lenguaje natural: comprueba la salida de otro componente y conserva
lo que no puede asociar con seguridad a la taxonomía existente.
"""

import json
from copy import deepcopy
from typing import Any

from pipeline.feature_extraction.ontology_loader import load_ontology
from pipeline.preprocessing.documents.town_map import (
    OFFICIAL_TOWN_NAMES,
    OFFICIAL_TOWN_REGIONS,
)


SCHEMA_VERSION = "2.0"

def validate_preferences(payload: str | dict[str, Any]) -> dict[str, Any]:
    """Devuelve status=ready/needs_clarification/invalid y datos seguros.

    `preferences` devueltas solo contienen conceptos activos verificados por la
    ontología. Los conceptos desconocidos se conservan en `unresolved`.
    """
    errors: list[str] = []
    warnings: list[str] = []
    if isinstance(payload, str):
        try:
            payload = json.loads(payload)
        except json.JSONDecodeError as exc:
            return _invalid(f"JSON inválido: {exc.msg}")
    if not isinstance(payload, dict):
        return _invalid("La interpretación debe ser un objeto JSON")

    required = {
        "schema_version": str,
        "original_query": str,
        "preferences": list,
        "locations": list,
        "excluded_destinations": list,
        "unresolved": list,
        "unsupported_conditions": list,
    }
    for key, expected_type in required.items():
        if key not in payload or not isinstance(payload[key], expected_type):
            errors.append(f"{key}: campo obligatorio de tipo {expected_type.__name__}")
    if errors:
        return _invalid(*errors)
    if payload["schema_version"] != SCHEMA_VERSION:
        errors.append(f"schema_version no soportada: {payload['schema_version']}")
    query = payload["original_query"]
    if not query.strip():
        errors.append("original_query no puede estar vacía")

    # Solo conceptos de producción: las extensiones candidatas no son puntuables.
    ontology = load_ontology(validate=True, strict=True, allow_fallback=False)
    allowed = {c["feature_id"] for c in ontology.list_concepts()}
    validated: list[dict[str, Any]] = []
    unresolved: list[dict[str, str]] = []
    unsupported_conditions: list[dict[str, str]] = []
    seen_ids: set[str] = set()
    seen_preferences: dict[tuple[str, str], dict[str, Any]] = {}
    contradictions: set[str] = set()

    def check_text(text: Any, path: str) -> bool:
        if not isinstance(text, str) or not text.strip():
            errors.append(f"{path}: debe ser texto no vacío")
            return False
        if text.casefold() not in query.casefold():
            errors.append(f"{path}: la expresión original no aparece en la consulta")
            return False
        return True

    for index, pref in enumerate(payload["preferences"]):
        path = f"preferences[{index}]"
        if not isinstance(pref, dict):
            errors.append(f"{path}: debe ser un objeto")
            continue
        required_pref = ("id", "category", "attribute", "polarity", "requirement", "weight", "original_text")
        if any(key not in pref for key in required_pref):
            errors.append(f"{path}: faltan campos obligatorios")
            continue
        if any(not isinstance(pref[k], str) or not pref[k].strip() for k in ("id", "category", "attribute")):
            errors.append(f"{path}: id, category y attribute deben ser textos no vacíos")
            continue
        if pref["id"] in seen_ids:
            errors.append(f"{path}: id repetido")
        seen_ids.add(pref["id"])
        if pref["polarity"] not in ("positive", "negative"):
            errors.append(f"{path}: polarity debe ser positive o negative")
            continue
        if pref["requirement"] not in ("mandatory", "flexible"):
            errors.append(f"{path}: requirement debe ser mandatory o flexible")
            continue
        weight = pref["weight"]
        if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not 0 < weight <= 3:
            errors.append(f"{path}: weight debe ser numérico en (0, 3]")
            continue
        if not check_text(pref["original_text"], f"{path}.original_text"):
            continue
        feature_id = f"{pref['category']}:{pref['attribute']}"
        if feature_id not in allowed:
            unresolved.append({
                "original_text": pref["original_text"],
                "reason": f"Concepto no disponible en la taxonomía activa: {feature_id}",
            })
            warnings.append(f"{path}: {feature_id} no se utilizará para el ranking")
            continue
        key = (feature_id, pref["polarity"])
        if key in seen_preferences:
            previous = seen_preferences[key]
            if pref["requirement"] != previous["requirement"] or pref["weight"] != previous["weight"]:
                contradictions.add(feature_id)
                warnings.append(f"{path}: importancia u obligatoriedad incompatibles para {feature_id}")
            else:
                warnings.append(f"{path}: preferencia repetida; se conserva solo la primera")
            continue
        seen_preferences[key] = pref
        if (feature_id, "negative" if pref["polarity"] == "positive" else "positive") in seen_preferences:
            contradictions.add(feature_id)
        validated.append(deepcopy(pref))

    for index, loc in enumerate(payload["locations"]):
        path = f"locations[{index}]"
        if not isinstance(loc, dict) or set(("region", "requirement", "original_text")) - loc.keys():
            errors.append(f"{path}: requiere region, requirement y original_text")
            continue
        if not isinstance(loc["region"], str) or loc["region"] not in set(OFFICIAL_TOWN_REGIONS.values()):
            errors.append(f"{path}: región desconocida")
        if loc["requirement"] not in ("mandatory", "flexible"):
            errors.append(f"{path}: requirement inválido")
        check_text(loc["original_text"], f"{path}.original_text")

    known_destinations = {f"dest_{i:03d}" for i, _ in enumerate(sorted(OFFICIAL_TOWN_NAMES), 1)}
    for index, excluded in enumerate(payload["excluded_destinations"]):
        path = f"excluded_destinations[{index}]"
        if not isinstance(excluded, dict) or set(("destination_id", "original_text")) - excluded.keys():
            errors.append(f"{path}: requiere destination_id y original_text")
            continue
        if not isinstance(excluded["destination_id"], str) or excluded["destination_id"] not in known_destinations:
            errors.append(f"{path}: destino desconocido")
        check_text(excluded["original_text"], f"{path}.original_text")

    for index, item in enumerate(payload["unresolved"]):
        path = f"unresolved[{index}]"
        if not isinstance(item, dict) or not isinstance(item.get("reason"), str) or not item["reason"].strip():
            errors.append(f"{path}: requiere reason no vacío")
            continue
        if check_text(item.get("original_text"), f"{path}.original_text"):
            unresolved.append({"original_text": item["original_text"], "reason": item["reason"]})

    for index, item in enumerate(payload["unsupported_conditions"]):
        path = f"unsupported_conditions[{index}]"
        fields = {"original_text", "reason", "intent", "requirement"}
        if not isinstance(item, dict) or fields - item.keys():
            errors.append(f"{path}: requiere original_text, reason, intent y requirement")
            continue
        valid_text = check_text(item["original_text"], f"{path}.original_text")
        if not isinstance(item["reason"], str) or not item["reason"].strip():
            errors.append(f"{path}.reason: debe ser texto no vacío")
        if item["intent"] not in ("want", "avoid", "exclude"):
            errors.append(f"{path}.intent: debe ser want, avoid o exclude")
        if item["requirement"] not in ("mandatory", "flexible"):
            errors.append(f"{path}.requirement: debe ser mandatory o flexible")
        if (valid_text and isinstance(item["reason"], str) and item["reason"].strip()
                and item["intent"] in ("want", "avoid", "exclude")
                and item["requirement"] in ("mandatory", "flexible")):
            unsupported_conditions.append({key: item[key] for key in fields})

    if errors:
        return _invalid(*errors)
    if contradictions:
        warnings.append("Preferencias contradictorias: " + ", ".join(sorted(contradictions)))
    has_signal = bool(validated or payload["locations"] or payload["excluded_destinations"])
    mandatory_unsupported = any(x["requirement"] == "mandatory" for x in unsupported_conditions)
    status = "needs_clarification" if contradictions or mandatory_unsupported or not has_signal else "ready"
    if unsupported_conditions:
        warnings.append("Hay condiciones comprendidas que REC no puede puntuar ni garantizar.")
    if not has_signal:
        warnings.append("No hay preferencias reconocidas ni filtros suficientes")
    return {
        "status": status,
        "errors": [],
        "warnings": warnings,
        "preferences": validated,
        "locations": deepcopy(payload["locations"]),
        "excluded_destinations": deepcopy(payload["excluded_destinations"]),
        "unresolved": unresolved,
        "unsupported_conditions": unsupported_conditions,
        "original_query": query,
        "schema_version": SCHEMA_VERSION,
    }


def _invalid(*errors: str) -> dict[str, Any]:
    # Fallo cerrado: jamás entregar candidatos puntuables si el contrato es inválido.
    return {"status": "invalid", "errors": list(errors), "warnings": [],
            "preferences": [], "locations": [], "excluded_destinations": [], "unresolved": [],
            "unsupported_conditions": []}
