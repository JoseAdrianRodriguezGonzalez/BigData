"""Resolución local de evidencias recuperadas previamente por ML-03."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any


class EvidenceContractError(ValueError):
    """La respuesta de ML no contiene una evidencia trazable."""


@dataclass(frozen=True)
class RecoveredEvidence:
    """Texto fuente y metadatos de una referencia de evidencia."""

    source_id: str
    entity_type: str
    text: str
    score: float | None
    metadata: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_id": self.source_id,
            "entity_type": self.entity_type,
            "text": self.text,
            "score": self.score,
            "metadata": dict(self.metadata),
        }


class EvidenceCatalog:
    """Índice por ID de los textos ya devueltos por ML-03.

    RAG-01 no ejecuta una segunda búsqueda semántica. Recibe los resultados de
    ML-03 y resuelve únicamente las referencias que REC ya utilizó al puntuar.
    """

    def __init__(self, items: Iterable[Mapping[str, Any]]) -> None:
        self._items: dict[str, RecoveredEvidence] = {}
        self._rec_references: dict[tuple[str, str, str], RecoveredEvidence] = {}
        for item in items:
            evidence = _as_recovered(item)
            current = self._items.get(evidence.source_id)
            if current is not None and current != evidence:
                raise EvidenceContractError(
                    f"La evidencia '{evidence.source_id}' aparece con contenido incompatible."
                )
            self._items[evidence.source_id] = evidence
            self._index_rec_reference(evidence)

    @classmethod
    def from_ml_response(cls, response: Mapping[str, Any]) -> "EvidenceCatalog":
        """Crea el catálogo desde la respuesta oficial global o por destino de ML-03."""
        results = response.get("results")
        if not isinstance(results, Mapping):
            raise EvidenceContractError("La respuesta de ML-03 no contiene un objeto 'results'.")

        items: list[Mapping[str, Any]] = []
        _add_items(items, results.get("evidence"))
        _add_items(items, results.get("reviews"))

        destinations = results.get("destinations", [])
        if not isinstance(destinations, list):
            raise EvidenceContractError("'results.destinations' debe ser una lista.")
        for block in destinations:
            if not isinstance(block, Mapping):
                raise EvidenceContractError("Se encontró un bloque de destino inválido en ML-03.")
            features = block.get("features", [])
            if not isinstance(features, list):
                raise EvidenceContractError("Las características de ML-03 deben ser una lista.")
            for feature in features:
                if not isinstance(feature, Mapping):
                    raise EvidenceContractError("Se encontró una característica inválida en ML-03.")
                _add_items(items, feature.get("evidence"))

        return cls(items)

    def resolve(
        self,
        reference: str | Mapping[str, Any],
        destination_id: str | None = None,
        feature_id: str | None = None,
    ) -> RecoveredEvidence | None:
        """Resuelve un ID de ML o un ``doc_id`` de REC sin ampliar su alcance.

        ML-03 identifica evidencia con una clave compuesta, mientras que REC
        conserva su ``doc_id`` original. El segundo índice evita asociar un
        documento homónimo a otro destino o característica.
        """
        if isinstance(reference, str):
            source_id = reference
        elif isinstance(reference, Mapping):
            source_id = reference.get("doc_id", reference.get("id"))
        else:
            raise EvidenceContractError("Una referencia de evidencia debe ser texto u objeto.")
        if not isinstance(source_id, str) or not source_id:
            raise EvidenceContractError("La referencia de evidencia no contiene doc_id ni id.")
        direct = self._items.get(source_id)
        if direct is not None:
            return direct
        if destination_id is None or feature_id is None:
            return None
        return self._rec_references.get((source_id, destination_id, feature_id))

    def _index_rec_reference(self, evidence: RecoveredEvidence) -> None:
        doc_id = evidence.metadata.get("doc_id")
        destination_id = evidence.metadata.get("destination_id")
        feature_id = evidence.metadata.get("feature_id")
        if not all(isinstance(value, str) and value for value in (doc_id, destination_id, feature_id)):
            return
        key = (doc_id, destination_id, feature_id)
        current = self._rec_references.get(key)
        if current is not None and current != evidence:
            raise EvidenceContractError(
                "La referencia REC "
                f"'{doc_id}' para '{destination_id}/{feature_id}' es ambigua."
            )
        self._rec_references[key] = evidence


def _add_items(target: list[Mapping[str, Any]], values: Any) -> None:
    if values is None:
        return
    if not isinstance(values, list):
        raise EvidenceContractError("Una colección de evidencias de ML-03 debe ser una lista.")
    for value in values:
        if not isinstance(value, Mapping):
            raise EvidenceContractError("Una evidencia de ML-03 debe ser un objeto.")
        target.append(value)


def _as_recovered(item: Mapping[str, Any]) -> RecoveredEvidence:
    source_id = item.get("id")
    entity_type = item.get("entity_type")
    text = item.get("content")
    metadata = item.get("metadata", {})
    score = item.get("score")

    if not isinstance(source_id, str) or not source_id:
        raise EvidenceContractError("Una evidencia de ML-03 requiere un ID no vacío.")
    if not isinstance(entity_type, str) or not entity_type:
        raise EvidenceContractError(f"La evidencia '{source_id}' no tiene entity_type.")
    if not isinstance(text, str) or not text.strip():
        raise EvidenceContractError(f"La evidencia '{source_id}' no contiene texto fuente.")
    if not isinstance(metadata, Mapping):
        raise EvidenceContractError(f"Los metadatos de '{source_id}' deben ser un objeto.")
    if score is not None and (isinstance(score, bool) or not isinstance(score, (int, float))):
        raise EvidenceContractError(f"El score de '{source_id}' debe ser numérico o nulo.")

    return RecoveredEvidence(
        source_id=source_id,
        entity_type=entity_type,
        text=text,
        score=float(score) if score is not None else None,
        metadata=dict(metadata),
    )
