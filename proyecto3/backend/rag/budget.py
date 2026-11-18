"""Reducción determinista de contextos RAG al presupuesto del modelo."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import math
from typing import Any


class ContextBudgetError(ValueError):
    """El presupuesto no alcanza para conservar una justificación mínima."""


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
                raise ContextBudgetError(f"{name} debe ser un entero no negativo.")
        if self.available_context_tokens <= 0:
            raise ContextBudgetError("La ventana no deja espacio para evidencia.")

    @property
    def available_context_tokens(self) -> int:
        return self.model_context_tokens - self.prompt_tokens - self.completion_tokens


def estimate_tokens(text: str) -> int:
    """Estimación reproducible de reserva cuando Ollama no expone tokenización."""
    return math.ceil(len(text) / 4) if text else 0


class ContextLimiter:
    """Renderiza un contexto por destino sin ocultar evidencia omitida."""

    def apply(self, context: dict[str, Any], budget: ContextBudget) -> dict[str, Any]:
        result = deepcopy(context)
        if result.get("status") != "ready":
            return result
        destinations = result.get("destinations")
        if not isinstance(destinations, list):
            raise ContextBudgetError("El contexto debe contener una lista de destinos.")
        result["destinations"] = [
            self._limit_destination(destination, budget) for destination in destinations
        ]
        return result

    def _limit_destination(self, destination: dict[str, Any], budget: ContextBudget) -> dict[str, Any]:
        evidences = destination.get("evidences")
        preferences = destination.get("preferences")
        if not isinstance(evidences, list) or not isinstance(preferences, list):
            raise ContextBudgetError("El destino no contiene evidencias y preferencias válidas.")

        evidence_by_id = {item.get("source_id"): item for item in evidences}
        if len(evidence_by_id) != len(evidences) or None in evidence_by_id:
            raise ContextBudgetError("El contexto contiene IDs de evidencia duplicados o inválidos.")

        prefix = _render_prefix(destination)
        used_tokens = estimate_tokens(prefix)
        if used_tokens > budget.available_context_tokens:
            raise ContextBudgetError(
                f"No hay presupuesto para conservar el contexto base y la evidencia esencial "
                f"de '{destination.get('destination_id')}'."
            )

        required_ids = _first_evidence_per_preference(preferences)
        ordered_ids = required_ids + [
            item["source_id"] for item in evidences if item["source_id"] not in required_ids
        ]
        included: list[dict[str, Any]] = []
        omitted: list[dict[str, str]] = []
        lines = [prefix]
        for source_id in ordered_ids:
            evidence = evidence_by_id.get(source_id)
            if evidence is None:
                if source_id in required_ids:
                    raise ContextBudgetError(
                        f"La preferencia requiere '{source_id}', pero su fuente no existe en el contexto."
                    )
                continue
            line = _render_evidence(evidence)
            line_tokens = estimate_tokens(line)
            if used_tokens + line_tokens <= budget.available_context_tokens:
                included.append(evidence)
                lines.append(line)
                used_tokens += line_tokens
            elif source_id in required_ids:
                raise ContextBudgetError(
                    f"No hay presupuesto para conservar la evidencia esencial '{source_id}'."
                )
            else:
                omitted.append({"source_id": source_id, "reason": "context_budget"})

        destination["included_evidence_ids"] = [item["source_id"] for item in included]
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


def _first_evidence_per_preference(preferences: list[dict[str, Any]]) -> list[str]:
    required: list[str] = []
    for preference in preferences:
        evidence_ids = preference.get("evidence_ids", [])
        if not isinstance(evidence_ids, list):
            raise ContextBudgetError("evidence_ids de una preferencia debe ser una lista.")
        if evidence_ids:
            source_id = evidence_ids[0]
            if not isinstance(source_id, str) or not source_id:
                raise ContextBudgetError("Una preferencia contiene un source_id inválido.")
            if source_id not in required:
                required.append(source_id)
    return required


def _render_prefix(destination: dict[str, Any]) -> str:
    scores = destination.get("rec_scores", {})
    preference_lines = []
    for preference in destination.get("preferences", []):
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
    return "[{source_id}] {preferences}; {assertions}; {text}".format(
        source_id=evidence["source_id"],
        preferences=",".join(evidence.get("preference_ids", [])),
        assertions=",".join(evidence.get("assertions", [])),
        text=evidence["text"],
    )
