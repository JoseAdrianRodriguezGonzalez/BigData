

"""Reducción determinista de contextos RAG al presupuesto del modelo."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import math
from collections.abc import Mapping
from typing import Any


class ContextBudgetError(ValueError):
    """El presupuesto o la estructura del contexto no son válidos."""


@dataclass(frozen=True)
class ContextBudget:
    """Partición explícita de la ventana del modelo por explicación."""

    model_context_tokens: int
    prompt_tokens: int
    completion_tokens: int

    def __post_init__(self) -> None:
        for name, value in {
            "model_context_tokens": self.model_context_tokens,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
        }.items():
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ContextBudgetError(
                    f"{name} debe ser un entero no negativo."
                )

        if self.available_context_tokens <= 0:
            raise ContextBudgetError(
                "La ventana no deja espacio para el contexto."
            )

    @property
    def available_context_tokens(self) -> int:
        return (
            self.model_context_tokens
            - self.prompt_tokens
            - self.completion_tokens
        )


def estimate_tokens(text: str) -> int:
    """Estimación determinista basada en cuatro caracteres por token."""
    if not isinstance(text, str):
        raise TypeError("El texto para estimar tokens debe ser una cadena.")

    return math.ceil(len(text) / 4) if text else 0


class ContextLimiter:
    """Renderiza un contexto por destino sin ocultar evidencia omitida."""

    def apply(
        self,
        context: dict[str, Any],
        budget: ContextBudget,
    ) -> dict[str, Any]:
        if not isinstance(context, dict):
            raise ContextBudgetError("El contexto debe ser un objeto.")

        if not isinstance(budget, ContextBudget):
            raise ContextBudgetError("Se requiere una instancia de ContextBudget.")

        result = deepcopy(context)

        if result.get("status") != "ready":
            return result

        destinations = result.get("destinations")

        if not isinstance(destinations, list):
            raise ContextBudgetError(
                "El contexto debe contener una lista de destinos."
            )

        result["destinations"] = [
            self._limit_destination(destination, budget)
            for destination in destinations
        ]

        return result

    def _limit_destination(
        self,
        destination: dict[str, Any],
        budget: ContextBudget,
    ) -> dict[str, Any]:
        if not isinstance(destination, dict):
            raise ContextBudgetError(
                "Cada destino del contexto debe ser un objeto."
            )

        evidences = destination.get("evidences")
        preferences = destination.get("preferences")

        if not isinstance(evidences, list):
            raise ContextBudgetError(
                "El destino debe contener una lista de evidencias."
            )

        if not isinstance(preferences, list):
            raise ContextBudgetError(
                "El destino debe contener una lista de preferencias."
            )

        evidence_by_id = _index_evidences(evidences)
        required_ids = _first_evidence_per_preference(preferences)

        # Ninguna referencia puede desaparecer silenciosamente.
        for preference in preferences:
            for source_id in preference["evidence_ids"]:
                if source_id not in evidence_by_id:
                    raise ContextBudgetError(
                        f"La preferencia '{preference['preference_id']}' "
                        f"referencia '{source_id}', pero la evidencia "
                        "no existe en el contexto."
                    )

        prefix = _render_prefix(destination)
        used_tokens = estimate_tokens(prefix)

        if used_tokens > budget.available_context_tokens:
            raise ContextBudgetError(
                "No hay presupuesto para conservar el contexto base "
                f"de '{destination.get('destination_id')}'."
            )

        optional_ids = [
            item["source_id"]
            for item in evidences
            if item["source_id"] not in required_ids
        ]

        # Las evidencias esenciales siempre se procesan primero.
        ordered_ids = required_ids + optional_ids

        included: list[dict[str, Any]] = []
        omitted: list[dict[str, str]] = []
        lines = [prefix]

        for source_id in ordered_ids:
            evidence = evidence_by_id[source_id]
            line = _render_evidence(evidence)
            line_tokens = estimate_tokens(line)

            if used_tokens + line_tokens <= budget.available_context_tokens:
                included.append(evidence)
                lines.append(line)
                used_tokens += line_tokens
                continue

            if source_id in required_ids:
                raise ContextBudgetError(
                    "No hay presupuesto para conservar la evidencia "
                    f"esencial '{source_id}'."
                )

            omitted.append({
                "source_id": source_id,
                "reason": "context_budget",
            })

        destination["included_evidence_ids"] = [
            item["source_id"] for item in included
        ]
        destination["omitted_evidence"] = omitted
        destination["context_text"] = "\n".join(lines)
        destination["budget"] = {
            "model_context_tokens": budget.model_context_tokens,
            "prompt_tokens": budget.prompt_tokens,
            "completion_tokens": budget.completion_tokens,
            "available_context_tokens": budget.available_context_tokens,
            "estimated_context_tokens": used_tokens,
        }

        return destination


def _index_evidences(
    evidences: list[Any],
) -> dict[str, dict[str, Any]]:
    evidence_by_id: dict[str, dict[str, Any]] = {}

    for evidence in evidences:
        if not isinstance(evidence, dict):
            raise ContextBudgetError(
                "Cada evidencia debe ser un objeto."
            )

        source_id = evidence.get("source_id")

        if not isinstance(source_id, str) or not source_id:
            raise ContextBudgetError(
                "Una evidencia contiene un source_id inválido."
            )

        if source_id in evidence_by_id:
            raise ContextBudgetError(
                f"El ID de evidencia '{source_id}' está duplicado."
            )

        text = evidence.get("text")

        if not isinstance(text, str) or not text.strip():
            raise ContextBudgetError(
                f"La evidencia '{source_id}' no contiene texto válido."
            )

        evidence_by_id[source_id] = evidence

    return evidence_by_id


def _first_evidence_per_preference(
    preferences: list[Any],
) -> list[str]:
    required: list[str] = []

    for preference in preferences:
        if not isinstance(preference, dict):
            raise ContextBudgetError(
                "Cada preferencia debe ser un objeto."
            )

        preference_id = preference.get("preference_id")

        if not isinstance(preference_id, str) or not preference_id:
            raise ContextBudgetError(
                "Una preferencia no contiene un preference_id válido."
            )

        evidence_ids = preference.get("evidence_ids", [])

        if not isinstance(evidence_ids, list):
            raise ContextBudgetError(
                f"evidence_ids de '{preference_id}' debe ser una lista."
            )

        for source_id in evidence_ids:
            if not isinstance(source_id, str) or not source_id:
                raise ContextBudgetError(
                    f"'{preference_id}' contiene un source_id inválido."
                )

        if evidence_ids:
            source_id = evidence_ids[0]

            if source_id not in required:
                required.append(source_id)

    return required


def _render_prefix(destination: dict[str, Any]) -> str:
    scores = destination.get("rec_scores", {})

    if not isinstance(scores, Mapping):
        raise ContextBudgetError(
            "rec_scores debe ser un objeto."
        )

    preferences = destination.get("preferences", [])

    if not isinstance(preferences, list):
        raise ContextBudgetError(
            "Las preferencias del contexto deben ser una lista."
        )

    preference_lines = []

    for preference in preferences:
        if not isinstance(preference, dict):
            raise ContextBudgetError(
                "Una preferencia del contexto no es válida."
            )

        preference_lines.append(
            "{id}: {text} | {polarity} | {status}".format(
                id=preference.get("preference_id"),
                text=preference.get("original_text"),
                polarity=preference.get("polarity"),
                status=preference.get("rec_status"),
            )
        )

    return "\n".join([
        "Destino: {name} [{destination_id}] | {ranking} #{rank}".format(
            name=destination.get("town_name"),
            destination_id=destination.get("destination_id"),
            ranking=destination.get("ranking"),
            rank=destination.get("rank"),
        ),
        "REC: c={compatibility}; i={incompatibility}; cobertura={coverage}".format(
            compatibility=scores.get("compatibility"),
            incompatibility=scores.get("incompatibility"),
            coverage=scores.get("coverage"),
        ),
        "Preferencias:",
        *preference_lines,
        "Evidencias:",
    ])


def _render_evidence(evidence: dict[str, Any]) -> str:
    source_id = evidence.get("source_id")
    text = evidence.get("text")
    preference_ids = evidence.get("preference_ids", [])
    assertions = evidence.get("assertions", [])

    if not isinstance(preference_ids, list) or not all(
        isinstance(item, str) for item in preference_ids
    ):
        raise ContextBudgetError(
            f"preference_ids de '{source_id}' no es una lista de texto."
        )

    if not isinstance(assertions, list) or not all(
        isinstance(item, str) for item in assertions
    ):
        raise ContextBudgetError(
            f"assertions de '{source_id}' no es una lista de texto."
        )

    if not isinstance(text, str) or not text.strip():
        raise ContextBudgetError(
            f"La evidencia '{source_id}' no contiene texto."
        )

    return "[{source_id}] {preferences}; {assertions}; {text}".format(
        source_id=source_id,
        preferences=",".join(preference_ids),
        assertions=",".join(assertions),
        text=text,
    )

