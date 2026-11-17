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
from backend.rag.ollama import OllamaExplanationClient, OllamaRequestError

__all__ = [
    "ContextBudget",
    "ContextBudgetError",
    "ContextContractError",
    "ContextLimiter",
    "EvidenceCatalog",
    "EvidenceContextBuilder",
    "EvidenceContractError",
    "EXPLANATION_SCHEMA",
    "ExplanationContractError",
    "ExplanationGenerator",
    "OllamaExplanationClient",
    "OllamaRequestError",
    "RecoveredEvidence",
    "build_explanation_messages",
    "controlled_explanation",
    "parse_and_validate_explanation",
]
