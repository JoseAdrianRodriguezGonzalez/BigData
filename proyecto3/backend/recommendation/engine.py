"""REC-03: conservative, explainable destination scoring.

Unknown evidence is represented as ``None`` and is never silently converted to
zero. Semantic evidence can be supplied by an adapter, keeping retrieval/model
choices outside the ranking contract.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Protocol

from backend.infrastructure.profile_repository import ProfileRepository
from backend.recommendation.preferences import validate_preferences
from pipeline.indexing.schema import ProfileEvidence, ProfileFeature


class SemanticEvidenceProvider(Protocol):
    """Return ranked evidence for one preference and destination.

    Each item must contain a similarity in [0, 1], a traceable ``doc_id`` and
    text (or an equivalent evidence reference). No result means unknown.
    """

    def retrieve(self, preference: dict[str, Any], destination_id: str) -> list[dict[str, Any]]: ...


@dataclass
class ScoringWeights:
    semantic: float = 0.5
    structured: float = 0.5

    def __post_init__(self) -> None:
        if self.semantic < 0 or self.structured < 0 or self.semantic + self.structured <= 0:
            raise ValueError("Los pesos deben ser no negativos y alguno debe ser positivo")


@dataclass
class PreferenceResult:
    preference_id: str
    feature_id: str
    polarity: str
    requirement: str
    original_text: str
    weight: float
    status: str
    compatibility: float | None = None
    incompatibility: float | None = None
    semantic_score: float | None = None
    structured_score: float | None = None
    evidence: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


class RecommendationEngine:
    """Score all canonical destinations from validated preferences and profiles."""

    def __init__(
        self,
        profile_repository: ProfileRepository,
        semantic_provider: SemanticEvidenceProvider | None = None,
        weights: ScoringWeights | None = None,
    ) -> None:
        self.repository = profile_repository
        self.semantic_provider = semantic_provider
        self.weights = weights or ScoringWeights()

    def recommend(self, preferences: dict[str, Any] | str) -> dict[str, Any]:
        validated = validate_preferences(preferences)
        if validated["status"] != "ready":
            return {
                "status": validated["status"],
                "errors": validated.get("errors", []),
                "warnings": validated.get("warnings", []),
                "unsupported_conditions": validated.get("unsupported_conditions", []),
                "top": [], "bottom": [], "scores": [],
                "original_query": validated.get("original_query"),
            }

        destinations = self.repository.list_destinations()
        scored: list[dict[str, Any]] = []
        excluded = {x["destination_id"] for x in validated["excluded_destinations"]}
        for destination in destinations:
            if destination.destination_id in excluded:
                continue
            if any(
                loc["requirement"] == "mandatory" and destination.region != loc["region"]
                for loc in validated["locations"]
            ):
                continue

            results = [
                self._score_preference(destination.destination_id, pref)
                for pref in validated["preferences"]
            ]
            scored.append(self._aggregate(destination, results))

        ranked = select_top_bottom(scored)
        return {
            "status": "ready",
            "original_query": validated["original_query"],
            "top": ranked["top"],
            "bottom": ranked["bottom"],
            "warnings": validated.get("warnings", []) + ranked["warnings"],
            "unsupported_conditions": validated.get("unsupported_conditions", []),
            "metadata": {"weights": asdict(self.weights), "destination_count": len(destinations)},
        }

    def _score_preference(self, destination_id: str, pref: dict[str, Any]) -> PreferenceResult:
        feature_id = f"{pref['category']}:{pref['attribute']}"
        features = [f for f in self.repository.get_features(destination_id) if f.feature_id == feature_id]
        evidence = self.repository.get_evidences(destination_id, feature_id)
        feature = features[0] if features else None
        affirmed = [e for e in evidence if e.assertion == "affirmed"]
        negated = [e for e in evidence if e.assertion == "negated"]
        ambiguous = [e for e in evidence if e.assertion == "ambiguous"]

        # A status or score is usable only when the builder records positive support.
        structural: float | None = None
        if feature and feature.support_status in ("supported", "low_support"):
            value = feature.adjusted_score
            if value is not None and affirmed:
                structural = min(1.0, max(0.0, float(value)))

        semantic: float | None = None
        semantic_evidence: list[dict[str, Any]] = []
        if self.semantic_provider is not None:
            candidates = self.semantic_provider.retrieve(pref, destination_id)
            valid = [
                item for item in candidates
                if isinstance(item.get("similarity"), (int, float))
                and not isinstance(item.get("similarity"), bool)
                and 0 <= item["similarity"] <= 1
                and item.get("doc_id") and item.get("text")
                and item.get("assertion") in ("affirmed", "negated", "ambiguous")
            ]
            if valid:
                best = max(valid, key=lambda item: float(item["similarity"]))
                semantic = float(best["similarity"])
                semantic_evidence = [dict(best)]

        signals = [x for x in (semantic, structural) if x is not None]
        score = None
        if signals:
            numerator = (self.weights.semantic * semantic if semantic is not None else 0.0) + (
                self.weights.structured * structural if structural is not None else 0.0
            )
            denominator = (self.weights.semantic if semantic is not None else 0.0) + (
                self.weights.structured if structural is not None else 0.0
            )
            score = numerator / denominator

        compatible = incompatible = None
        status = "unknown"
        selected_evidence: list[ProfileEvidence] = []
        semantic_assertions = {item.get("assertion") for item in semantic_evidence}
        has_affirmed = bool(affirmed) or "affirmed" in semantic_assertions
        has_negated = bool(negated) or "negated" in semantic_assertions
        if has_affirmed and has_negated:
            status = "conflicting_evidence"
            selected_evidence = affirmed + negated
        elif pref["polarity"] == "positive":
            if (affirmed or "affirmed" in semantic_assertions) and score is not None:
                compatible, status = score, "compatible_evidence"
                selected_evidence = affirmed
            elif negated or "negated" in semantic_assertions:
                incompatible, status = 1.0, "incompatible_evidence"
                selected_evidence = negated
            elif ambiguous or "ambiguous" in semantic_assertions:
                status = "ambiguous_evidence"
                selected_evidence = ambiguous
        else:
            if affirmed or "affirmed" in semantic_assertions:
                incompatible, status = (score if score is not None else 1.0), "incompatible_evidence"
                selected_evidence = affirmed
            elif (negated or "negated" in semantic_assertions) and score is not None:
                compatible, status = score, "compatible_evidence"
                selected_evidence = negated
            elif ambiguous or "ambiguous" in semantic_assertions:
                status = "ambiguous_evidence"
                selected_evidence = ambiguous

        proof = [
            {"doc_id": e.doc_id, "feature_id": e.feature_id, "assertion": e.assertion,
             "text": e.text_snippet, "source_language": e.source_language}
            for e in selected_evidence
        ] + semantic_evidence
        if status == "conflicting_evidence":
            return PreferenceResult(
                preference_id=pref["id"], feature_id=feature_id, polarity=pref["polarity"],
                requirement=pref["requirement"], original_text=pref["original_text"],
                weight=float(pref["weight"]), status=status,
                semantic_score=semantic, structured_score=structural, evidence=proof,
                warnings=["Hay evidencias afirmativas y negativas; no se decidió arbitrariamente."],
            )
        return PreferenceResult(
            preference_id=pref["id"], feature_id=feature_id, polarity=pref["polarity"],
            requirement=pref["requirement"], original_text=pref["original_text"],
            weight=float(pref["weight"]),
            status=status, compatibility=compatible, incompatibility=incompatible,
            semantic_score=semantic, structured_score=structural, evidence=proof,
            warnings=["Señales semántica y estructurada pueden compartir reseña; revisar doble conteo."]
            if semantic is not None and structural is not None else [],
        )
    def _aggregate(
        self,
        destination: Any,
        results: list[PreferenceResult],
    ) -> dict[str, Any]:

        compatible = [
            r for r in results
            if r.compatibility is not None
        ]

        incompatible = [
            r for r in results
            if r.incompatibility is not None
        ]

        compatible_weight = sum(r.weight for r in compatible)
        incompatible_weight = sum(r.weight for r in incompatible)

        compat = (
            sum(r.compatibility * r.weight for r in compatible)
            / compatible_weight
            if compatible_weight else None
        )

        incompat = (
            sum(r.incompatibility * r.weight for r in incompatible)
            / incompatible_weight
            if incompatible_weight else None
        )

    # Continúa aquí el resto de tu implementación actual.        constraints = []
        for r in results:
            if r.requirement != "mandatory":
                continue
            outcome = "unknown"
            if r.polarity == "positive" and r.compatibility is not None:
                outcome = "satisfied"
            elif r.polarity == "positive" and r.incompatibility is not None:
                outcome = "violated"
            elif r.polarity == "negative" and r.incompatibility is not None:
                outcome = "violated"
            elif r.polarity == "negative" and r.compatibility is not None:
                outcome = "satisfied"
            constraints.append({"preference_id": r.preference_id, "status": outcome})
        eligibility = "ineligible" if any(c["status"] == "violated" for c in constraints) else (
            "unverified" if any(c["status"] == "unknown" for c in constraints) else "eligible"
        )
        coverage = sum(r.weight for r in results if r.status in ("compatible_evidence", "incompatible_evidence")) / sum(r.weight for r in results) if results else 0.0
        return {
            "destination_id": destination.destination_id,
            "town_id": destination.town_id,
            "town_name": destination.town_name,
            "region": destination.region,
            "eligibility": eligibility,
            "compatibility": compat,
            "incompatibility": incompat,
            "coverage": coverage,
            "constraint_results": constraints,
            "preference_results": [asdict(r) for r in results],
            "evidence": [e for r in results for e in r.evidence],
        }




def select_top_bottom(
    scored: list[dict[str, Any]],
    limit: int = 5,
) -> dict[str, Any]:
    """Selecciona destinos únicos con compatibilidad e incompatibilidad demostradas."""

    if type(limit) is not int or limit < 0:
        raise ValueError("limit debe ser un entero no negativo")

    top_candidates = [
        x for x in scored
        if x["eligibility"] == "eligible"
        and x["compatibility"] is not None
    ]

    bottom_candidates = [
        x for x in scored
        if x["incompatibility"] is not None
    ]

    top_candidates.sort(
        key=lambda x: (
            -x["compatibility"],
            -x["coverage"],
            x["destination_id"],
        )
    )

    bottom_candidates.sort(
        key=lambda x: (
            -x["incompatibility"],
            -x["coverage"],
            x["destination_id"],
        )
    )

    def unique_destinations(items):
        """Conserva el primer registro de cada destination_id."""
        seen = set()
        unique = []
        duplicates = 0

        for item in items:
            destination_id = item.get("destination_id")

            if not isinstance(destination_id, str) or not destination_id:
                raise ValueError("Destino sin destination_id válido")

            if destination_id in seen:
                duplicates += 1
                continue

            seen.add(destination_id)
            unique.append(item)

        return unique, duplicates

    # Top: destinos únicos.
    top_candidates, top_duplicates = unique_destinations(top_candidates)
    top = top_candidates[:limit]

    # Bottom: destinos únicos y excluyendo los del Top.
    top_ids = {x["destination_id"] for x in top}

    bottom_candidates = [
        x for x in bottom_candidates
        if x["destination_id"] not in top_ids
    ]

    bottom_candidates, bottom_duplicates = unique_destinations(
        bottom_candidates
    )
    bottom = bottom_candidates[:limit]

    unverified, _ = unique_destinations(
        [x for x in scored if x["eligibility"] == "unverified"]
    )

    warnings = []

    if len(top) < limit or len(bottom) < limit:
        warnings.append(
            "No hay evidencia suficiente para justificar un Top o Bottom completo."
        )

    if top_duplicates or bottom_duplicates:
        warnings.append(
            "Se detectaron registros duplicados de destinos y se conservaron "
            "únicamente sus primeras apariciones en los rankings."
        )

    return {
        "top": top,
        "bottom": bottom,
        "unverified": unverified,
        "warnings": warnings,
    }

