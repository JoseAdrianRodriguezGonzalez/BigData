"""Auditoría reproducible de fidelidad para explicaciones RAG."""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
import re
from typing import Any


VERDICTS = {"supported", "unsupported", "contradicted", "unverifiable"}


class FidelityContractError(ValueError):
    """Un caso de auditoría no conserva el contrato RAG-01/RAG-02."""


class FidelityAuditor:
    """Combina comprobaciones mecánicas con veredictos semánticos anotados."""

    def audit(
        self,
        destination: Mapping[str, Any],
        explanation: Mapping[str, Any],
        annotations: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        destination_id = _text(destination.get("destination_id"), "destination_id")
        ranking = destination.get("ranking")
        if ranking not in {"top", "bottom"}:
            raise FidelityContractError("El contexto requiere ranking top o bottom.")
        if explanation.get("destination_id") != destination_id:
            raise FidelityContractError("La explicación cambió destination_id.")
        if explanation.get("ranking") != ranking:
            raise FidelityContractError("La explicación cambió ranking.")
        claims = explanation.get("claims")
        if not isinstance(claims, list):
            raise FidelityContractError("La explicación requiere una lista claims.")

        annotations = annotations or {}
        claim_annotations = annotations.get("claims", [])
        if not isinstance(claim_annotations, list) or len(claim_annotations) != len(claims):
            raise FidelityContractError("Cada claim requiere una anotación de fidelidad.")

        preferences = {
            item.get("preference_id"): item
            for item in destination.get("preferences", [])
            if isinstance(item, Mapping) and isinstance(item.get("preference_id"), str)
        }
        evidence = {
            item.get("source_id"): item
            for item in destination.get("evidences", [])
            if isinstance(item, Mapping) and isinstance(item.get("source_id"), str)
        }
        findings = [
            self._audit_claim(claim, claim_annotations[index], preferences, evidence)
            for index, claim in enumerate(claims)
        ]
        traced = _untraced_sentences(explanation.get("explanation"), claims)
        return {
            "destination_id": destination_id,
            "ranking": ranking,
            "claim_findings": findings,
            "untraced_explanation_sentences": traced,
        }

    def _audit_claim(
        self,
        claim: Any,
        annotation: Any,
        preferences: Mapping[str, Any],
        evidence: Mapping[str, Any],
    ) -> dict[str, Any]:
        if not isinstance(claim, Mapping):
            raise FidelityContractError("Cada claim debe ser un objeto.")
        if not isinstance(annotation, Mapping) or annotation.get("verdict") not in VERDICTS:
            raise FidelityContractError("Cada anotación requiere un veredicto válido.")
        preference_id = claim.get("preference_id")
        evidence_ids = claim.get("evidence_ids")
        claim_status = claim.get("status")
        if not isinstance(preference_id, str) or not isinstance(evidence_ids, list):
            raise FidelityContractError("El claim requiere preference_id y evidence_ids válidos.")

        reasons: list[str] = []
        cited = [evidence.get(source_id) for source_id in evidence_ids]
        if preference_id not in preferences:
            reasons.append("unknown_preference")
        if any(item is None for item in cited):
            reasons.append("evidence_outside_context")
        valid_evidence = [item for item in cited if item is not None]
        if any(preference_id not in item.get("preference_ids", []) for item in valid_evidence):
            reasons.append("evidence_for_other_preference")

        assertions = {
            assertion
            for item in valid_evidence
            for assertion in item.get("assertions", [])
            if isinstance(assertion, str)
        }
        automatic = "supported"
        if reasons:
            automatic = "unsupported"
        elif claim_status == "insufficient_evidence":
            automatic = "unverifiable" if not evidence_ids else "unsupported"
            if evidence_ids:
                reasons.append("insufficient_claim_cites_evidence")
        elif not evidence_ids:
            automatic = "unsupported"
            reasons.append("factual_claim_without_evidence")
        elif claim_status == "supported" and "negated" in assertions and "affirmed" not in assertions:
            # A supported claim can accurately describe a negation; its semantics need annotation.
            reasons.append("negated_evidence_requires_semantic_review")
        elif claim_status == "contradicted" and "negated" not in assertions:
            automatic = "unsupported"
            reasons.append("contradicted_claim_lacks_negated_evidence")

        expected = annotation["verdict"]
        if automatic != expected:
            reasons.append("semantic_annotation_differs")
        return {
            "preference_id": preference_id,
            "automatic_verdict": automatic,
            "verdict": expected,
            "category": annotation.get("category", "unclassified"),
            "reasons": reasons,
        }


def summarize_audits(audits: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Calcula métricas de fidelidad separadas para Top y Bottom."""
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for audit in audits:
        ranking = audit.get("ranking")
        if ranking not in {"top", "bottom"}:
            raise FidelityContractError("La auditoría requiere ranking top o bottom.")
        grouped[ranking].append(audit)
    return {"top": _summary(grouped["top"]), "bottom": _summary(grouped["bottom"])}


def evaluate_cases(cases: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Audita casos anotados y devuelve sus hallazgos y métricas agregadas."""
    auditor = FidelityAuditor()
    audits = []
    for case in cases:
        if not isinstance(case, Mapping):
            raise FidelityContractError("Cada caso de evaluación debe ser un objeto.")
        audit = auditor.audit(
            case.get("destination", {}),
            case.get("explanation", {}),
            case.get("annotations"),
        )
        audits.append({"case_id": _text(case.get("case_id"), "case_id"), **audit})
    return {"audits": audits, "metrics": summarize_audits(audits)}


def _summary(audits: list[Mapping[str, Any]]) -> dict[str, Any]:
    verdicts = Counter(
        finding["verdict"]
        for audit in audits
        for finding in audit.get("claim_findings", [])
    )
    total = sum(verdicts.values())
    untraced = sum(len(audit.get("untraced_explanation_sentences", [])) for audit in audits)
    categories = Counter(
        finding.get("category")
        for audit in audits
        for finding in audit.get("claim_findings", [])
        if finding.get("category") not in {None, "none", "unclassified"}
    )
    return {
        "destinations": len(audits),
        "total_claims": total,
        "supported_claims": verdicts["supported"],
        "unsupported_claims": verdicts["unsupported"],
        "contradicted_claims": verdicts["contradicted"],
        "unverifiable_claims": verdicts["unverifiable"],
        "grounded_ratio": verdicts["supported"] / total if total else 0.0,
        "untraced_explanation_sentences": untraced,
        "error_categories": dict(sorted(categories.items())),
    }


def _untraced_sentences(explanation: Any, claims: list[Any]) -> list[str]:
    if not isinstance(explanation, str):
        raise FidelityContractError("La explicación debe ser texto.")
    claim_tokens = {
        token
        for claim in claims
        if isinstance(claim, Mapping)
        for token in _tokens(claim.get("text"))
    }
    return [
        sentence.strip()
        for sentence in re.split(r"[.!?]+", explanation)
        if sentence.strip() and not set(_tokens(sentence)).issubset(claim_tokens)
    ]


def _tokens(value: Any) -> list[str]:
    return re.findall(r"[\wáéíóúüñ]+", value.lower()) if isinstance(value, str) else []


def _text(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise FidelityContractError(f"El contexto requiere {name}.")
    return value
