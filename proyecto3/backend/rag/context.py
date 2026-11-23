"""Construcción trazable de contexto para explicaciones por destino."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from typing import Any

from backend.rag.evidence import EvidenceCatalog


class ContextContractError(ValueError):
    """REC o ML no proporcionaron datos suficientes para un contexto confiable."""


class EvidenceContextBuilder:
    """Organiza evidencias recuperadas por ML sin modificar la salida de REC."""

    def build(
        self,
        recommendation: Mapping[str, Any],
        catalog: EvidenceCatalog,
    ) -> dict[str, Any]:
        status = recommendation.get("status")
        if not isinstance(status, str) or not status:
            raise ContextContractError("La respuesta de REC requiere un status.")

        original_query = recommendation.get("original_query")
        warnings = recommendation.get("warnings", [])
        if original_query is not None and not isinstance(original_query, str):
            raise ContextContractError("original_query de REC debe ser texto o nulo.")
        if not isinstance(warnings, list) or not all(isinstance(item, str) for item in warnings):
            raise ContextContractError("warnings de REC debe ser una lista de texto.")

        result = {
            "schema_version": "1.0",
            "status": status,
            "original_query": original_query,
            "warnings": list(warnings),
            "destinations": [],
        }
        if status != "ready":
            return result

        seen_destinations: set[str] = set()
        for ranking in ("top", "bottom"):
            selected = recommendation.get(ranking, [])
            if not isinstance(selected, list):
                raise ContextContractError(f"REC.{ranking} debe ser una lista.")
            for rank, destination in enumerate(selected, start=1):
                if not isinstance(destination, Mapping):
                    raise ContextContractError(f"REC.{ranking} contiene un destino inválido.")
                destination_id = destination.get("destination_id")
                if not isinstance(destination_id, str) or not destination_id:
                    raise ContextContractError("Cada destino de REC requiere destination_id.")
                if destination_id in seen_destinations:
                    raise ContextContractError(
                        f"El destino '{destination_id}' aparece más de una vez entre Top y Bottom."
                    )
                seen_destinations.add(destination_id)
                result["destinations"].append(
                    self._build_destination(destination, ranking, rank, catalog)
                )
        return result

    def _build_destination(
        self,
        destination: Mapping[str, Any],
        ranking: str,
        rank: int,
        catalog: EvidenceCatalog,
    ) -> dict[str, Any]:
        destination_id = destination["destination_id"]
        preferences = destination.get("preference_results", [])
        if not isinstance(preferences, list):
            raise ContextContractError(
                f"preference_results de '{destination_id}' debe ser una lista."
            )

        evidence_by_id: dict[str, dict[str, Any]] = {}
        missing: list[dict[str, str]] = []
        context_preferences: list[dict[str, Any]] = []
        for preference in preferences:
            if not isinstance(preference, Mapping):
                raise ContextContractError(
                    f"'{destination_id}' contiene una preferencia de REC inválida."
                )
            preference_id = preference.get("preference_id")
            if not isinstance(preference_id, str) or not preference_id:
                raise ContextContractError(
                    f"Una preferencia de '{destination_id}' no tiene preference_id."
                )
            references = preference.get("evidence", [])
            if not isinstance(references, list):
                raise ContextContractError(
                    f"La evidencia de la preferencia '{preference_id}' debe ser una lista."
                )

            evidence_ids: list[str] = []
            for reference in references:
                recovered = catalog.resolve(
                    reference,
                    destination_id=destination_id,
                    feature_id=preference.get("feature_id"),
                )
                source_id = _reference_id(reference)
                if recovered is None:
                    missing.append({
                        "source_id": source_id,
                        "preference_id": preference_id,
                        "reason": "not_returned_by_ml",
                    })
                    continue

                _validate_association(destination_id, preference, reference, recovered.metadata)
                evidence_ids.append(recovered.source_id)
                context_evidence = evidence_by_id.setdefault(
                    recovered.source_id,
                    {
                        **recovered.to_dict(),
                        "preference_ids": [],
                        "assertions": [],
                    },
                )
                if preference_id not in context_evidence["preference_ids"]:
                    context_evidence["preference_ids"].append(preference_id)
                assertion = reference.get("assertion") if isinstance(reference, Mapping) else None
                if isinstance(assertion, str) and assertion not in context_evidence["assertions"]:
                    context_evidence["assertions"].append(assertion)

            context_preferences.append({
                "preference_id": preference_id,
                "feature_id": preference.get("feature_id"),
                "original_text": preference.get("original_text"),
                "polarity": preference.get("polarity"),
                "requirement": preference.get("requirement"),
                "rec_status": preference.get("status"),
                "evidence_ids": evidence_ids,
            })

        return {
            "destination_id": destination_id,
            "town_id": destination.get("town_id"),
            "town_name": destination.get("town_name"),
            "region": destination.get("region"),
            "ranking": ranking,
            "rank": rank,
            "rec_scores": {
                "compatibility": destination.get("compatibility"),
                "incompatibility": destination.get("incompatibility"),
                "coverage": destination.get("coverage"),
                "eligibility": destination.get("eligibility"),
            },
            "constraint_results": deepcopy(destination.get("constraint_results", [])),
            "preferences": context_preferences,
            "evidences": list(evidence_by_id.values()),
            "missing_evidence": missing,
        }


def _reference_id(reference: Any) -> str:
    if isinstance(reference, str) and reference:
        return reference
    if isinstance(reference, Mapping):
        source_id = reference.get("doc_id", reference.get("id"))
        if isinstance(source_id, str) and source_id:
            return source_id
    raise ContextContractError("REC contiene una referencia de evidencia sin doc_id ni id.")


def _validate_association(
    destination_id: str,
    preference: Mapping[str, Any],
    reference: Any,
    metadata: Mapping[str, Any],
) -> None:
    evidence_destination = metadata.get("destination_id")
    if evidence_destination != destination_id:
        raise ContextContractError(
            f"La evidencia '{_reference_id(reference)}' no pertenece a '{destination_id}'."
        )

    expected_feature = preference.get("feature_id")
    evidence_feature = metadata.get("feature_id")
    if isinstance(expected_feature, str) and expected_feature and evidence_feature != expected_feature:
        raise ContextContractError(
            f"La evidencia '{_reference_id(reference)}' no corresponde a la característica "
            f"'{expected_feature}'."
        )
