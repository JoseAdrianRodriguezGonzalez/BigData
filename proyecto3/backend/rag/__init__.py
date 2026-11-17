"""Componentes de contexto y generación de explicaciones fundamentadas."""

from backend.rag.budget import ContextBudget, ContextBudgetError, ContextLimiter
from backend.rag.context import ContextContractError, EvidenceContextBuilder
from backend.rag.evidence import EvidenceCatalog, EvidenceContractError, RecoveredEvidence

__all__ = [
    "ContextBudget",
    "ContextBudgetError",
    "ContextContractError",
    "ContextLimiter",
    "EvidenceCatalog",
    "EvidenceContextBuilder",
    "EvidenceContractError",
    "RecoveredEvidence",
]
