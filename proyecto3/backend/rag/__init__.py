"""Componentes de contexto y generación de explicaciones fundamentadas."""

from backend.rag.budget import ContextBudget, ContextBudgetError, ContextLimiter
from backend.rag.context import ContextContractError, EvidenceContextBuilder
from backend.rag.evidence import EvidenceCatalog, EvidenceContractError, RecoveredEvidence
from backend.rag.explanation import (
    EXPLANATION_SCHEMA,
    ExplanationContractError,
    ExplanationGenerator,
    build_explanation_messages,
    controlled_explanation,
    parse_and_validate_explanation,
)
from backend.rag.fidelity import (
    FidelityAuditor,
    FidelityContractError,
    evaluate_cases,
    summarize_audits,
)
from backend.rag.ollama import OllamaExplanationClient, OllamaRequestError
from backend.rag.pipeline import DEFAULT_EXPLANATION_MODEL, RagPipeline

__all__ = [
    "ContextBudget",
    "ContextBudgetError",
    "ContextContractError",
    "ContextLimiter",
    "DEFAULT_EXPLANATION_MODEL",
    "EvidenceCatalog",
    "EvidenceContextBuilder",
    "EvidenceContractError",
    "EXPLANATION_SCHEMA",
    "ExplanationContractError",
    "ExplanationGenerator",
    "FidelityAuditor",
    "FidelityContractError",
    "evaluate_cases",
    "OllamaExplanationClient",
    "OllamaRequestError",
    "RecoveredEvidence",
    "RagPipeline",
    "build_explanation_messages",
    "controlled_explanation",
    "parse_and_validate_explanation",
    "summarize_audits",
]
