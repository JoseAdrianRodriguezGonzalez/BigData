"""Validación y distribución de filtros para cada corpus recuperable."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


ALIASES = {
    "category": "feature_category",
    "establishment_type": "type",
}

COMMON_PROFILE_FILTERS = {
    "destination_id",
    "town_id",
    "region",
    "region_name",
}

FILTERS_BY_SOURCE = {
    "destinations": COMMON_PROFILE_FILTERS,
    "features": COMMON_PROFILE_FILTERS | {
        "feature_category",
        "support_status",
        "extraction_method",
    },
    "evidence": COMMON_PROFILE_FILTERS | {
        "feature_category",
        "support_status",
        "assertion",
        "polarity",
        "source_language",
    },
    "reviews": {"town_id", "type", "polarity"},
}


def normalize_filters(filters: Mapping[str, Any] | None) -> dict[str, Any]:
    """Normaliza nombres de filtros y comprueba su forma básica."""
    if filters is None:
        return {}
    if not isinstance(filters, Mapping):
        raise TypeError("filters debe ser un diccionario o None.")

    normalized: dict[str, Any] = {}
    for key, value in filters.items():
        if not isinstance(key, str) or not key.strip():
            raise ValueError("Todos los nombres de filtros deben ser cadenas no vacías.")
        clean_key = ALIASES.get(key.strip(), key.strip())
        if clean_key in normalized:
            raise ValueError(f"El filtro '{clean_key}' se especificó más de una vez.")
        if value is None:
            raise ValueError(f"El filtro '{clean_key}' no puede tener valor None.")
        if isinstance(value, dict):
            if clean_key != "polarity" or set(value) != {"$gte"}:
                raise ValueError(
                    f"Operador no admitido para '{clean_key}'. "
                    "Solo se admite polarity={'$gte': número}."
                )
            threshold = value["$gte"]
            if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
                raise TypeError("El umbral de polarity debe ser numérico.")
        elif isinstance(value, (list, tuple, set)):
            if not value:
                raise ValueError(f"La lista del filtro '{clean_key}' no puede estar vacía.")
        normalized[clean_key] = value
    return normalized


def distribute_filters(
    filters: Mapping[str, Any] | None,
    sources: tuple[str, ...] | list[str],
) -> dict[str, dict[str, Any]]:
    """Distribuye filtros únicamente a corpus que contienen esos campos.

    Si un filtro no es aplicable a ninguna fuente activa, se genera un error
    para evitar que el usuario crea que se aplicó un filtro que fue ignorado.
    """
    normalized = normalize_filters(filters)
    result = {source: {} for source in sources}

    for field, condition in normalized.items():
        applicable = [
            source for source in sources
            if source in FILTERS_BY_SOURCE and field in FILTERS_BY_SOURCE[source]
        ]
        if not applicable:
            raise ValueError(
                f"El filtro '{field}' no está disponible en las fuentes activas: "
                f"{', '.join(sources)}."
            )
        for source in applicable:
            result[source][field] = condition
    return result
