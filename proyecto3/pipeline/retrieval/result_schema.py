
"""Contrato estable de salida de ML-03."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
import math


def _safe_value(value: Any) -> Any:
    """Convierte escalares NumPy y valores no finitos a valores JSON seguros."""
    try:
        import numpy as np

        if isinstance(value, np.generic):
            value = value.item()
    except ImportError:
        pass

    if isinstance(value, float) and not math.isfinite(value):
        return None

    if isinstance(value, dict):
        return {str(k): _safe_value(v) for k, v in value.items()}

    if isinstance(value, (list, tuple, set)):
        return [_safe_value(v) for v in value]

    return value


@dataclass
class RetrievedItem:
    id: str
    entity_type: str
    score: float
    content: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return _safe_value({
            "id": self.id,
            "entity_type": self.entity_type,
            "score": round(float(self.score), 6),
            "content": self.content,
            "metadata": self.metadata,
        })


def item_from_hit(hit: Any, entity_type: str) -> dict[str, Any]:
    """Adapta un Hit existente al contrato común de ML-03."""
    metadata = dict(hit.metadata or {})
    content = metadata.pop("content", "")

    return RetrievedItem(
        id=str(hit.doc_id),
        entity_type=entity_type,
        score=float(hit.score),
        content=str(content or ""),
        metadata=metadata,
    ).to_dict()


def build_response(
    *,
    query: str,
    mode: str,
    model_name: str,
    metric: str,
    filters: dict[str, Any],
    top_k: dict[str, int],
    results: dict[str, Any],
    timing_ms: dict[str, float],
) -> dict[str, Any]:
    """Construye la respuesta general de ML-03."""

    return _safe_value({
        "query": query,
        "retrieval": {
            "mode": mode,
            "model": model_name,
            "metric": metric,
            "filters": filters,
            "top_k": top_k,
            "timing_ms": {
                key: round(float(value), 3)
                for key, value in timing_ms.items()
            },
        },
        "results": results,
    })
