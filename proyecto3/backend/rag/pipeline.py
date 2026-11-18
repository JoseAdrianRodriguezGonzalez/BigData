"""Orquestación RAG-03 de contextualización y explicaciones por destino."""
from __future__ import annotations

from typing import Any, Mapping

from backend.rag.budget import ContextBudget, ContextBudgetError, ContextLimiter
from backend.rag.context import ContextContractError, EvidenceContextBuilder
from backend.rag.evidence import EvidenceCatalog, EvidenceContractError
from backend.rag.explanation import ExplanationContractError, ExplanationGenerator
from backend.rag.ollama import OllamaExplanationClient, OllamaRequestError


DEFAULT_EXPLANATION_MODEL = "hf.co/Lepopardo/qwen3-travel-style:Q4_K_M"


class RagPipeline:
    """Une RAG-01 y RAG-02 sin ampliar la recuperación de ML-03."""

    def __init__(
        self,
        generator: ExplanationGenerator,
        budget: ContextBudget,
        builder: EvidenceContextBuilder | None = None,
        limiter: ContextLimiter | None = None,
    ) -> None:
        self.generator = generator
        self.budget = budget
        self.builder = builder or EvidenceContextBuilder()
        self.limiter = limiter or ContextLimiter()

    @classmethod
    def with_ollama(
        cls,
        budget: ContextBudget,
        model: str = DEFAULT_EXPLANATION_MODEL,
        **client_kwargs: Any,
    ) -> "RagPipeline":
        return cls(ExplanationGenerator(OllamaExplanationClient(model=model, **client_kwargs)), budget)

    def run(self, recommendation: Mapping[str, Any], ml_response: Mapping[str, Any]) -> dict[str, Any]:
        original_query = recommendation.get("original_query") if isinstance(recommendation, Mapping) else None
        try:
            catalog = EvidenceCatalog.from_ml_response(ml_response)
            context = self.builder.build(recommendation, catalog)
            limited = self.limiter.apply(context, self.budget)
        except (ContextBudgetError, ContextContractError, EvidenceContractError, TypeError, ValueError) as error:
            return _invalid(original_query, "context_contract", str(error))

        if limited["status"] != "ready":
            return {
                "schema_version": "1.0",
                "status": limited["status"],
                "original_query": limited["original_query"],
                "warnings": limited["warnings"],
                "destinations": [],
            }

        destinations = []
        for destination in limited["destinations"]:
            item = {
                "destination_id": destination["destination_id"],
                "ranking": destination["ranking"],
                "rank": destination["rank"],
                "context_status": "ready",
            }
            try:
                item["explanation"] = self.generator.generate(destination, limited["original_query"])
            except (OllamaRequestError, ExplanationContractError, ValueError, TypeError):
                item["context_status"] = "generation_failed"
                item["explanation"] = None
            destinations.append(item)

        status = "partial" if any(item["context_status"] != "ready" for item in destinations) else "ready"
        return {
            "schema_version": "1.0",
            "status": status,
            "original_query": limited["original_query"],
            "warnings": limited["warnings"],
            "destinations": destinations,
        }


def _invalid(original_query: Any, code: str, detail: str) -> dict[str, Any]:
    return {
        "schema_version": "1.0",
        "status": "invalid",
        "original_query": original_query if isinstance(original_query, str) else None,
        "warnings": [],
        "errors": [{"code": code, "detail": detail}],
        "destinations": [],
    }
