
# Definición de esquemas de documentos, metadatos y resultados
from dataclasses import dataclass, field
from typing import Any

INDEXED_FILTER_FIELDS = {"town_id", "type", "polarity"}
PAYLOAD_FIELDS = {
    "vector_row",
    "doc_id",
    "raw_row",
    "town_name",
    "region",
    "type_es",
    "title",
    "review",
    "embedding_text",
    "n_chars",
    "n_words",
    "title_missing",
    "review_short",
    "label_conflict",
    "lang_guess",
}


@dataclass
class Hit:
    """
    Representa una coincidencia individual retornada por una búsqueda
    vectorial de reseñas.

    Contrato de score:
    - Una puntuación mayor siempre representa un resultado más relevante.
    - Cosine: similitud coseno.
    - IP/Dot: producto interno.
    - L2/Euclidean: distancia euclidiana negativa (o su equivalente),
      para mantener el criterio de que mayor es mejor.

    Cada backend es responsable de adaptar su puntuación a este contrato.
    """
    doc_id: str
    score: float
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "score": round(float(self.score), 4),
            "metadata": self.metadata,
        }


@dataclass
class DestinationHit:
    """
    Representa una coincidencia de destino retornada por una búsqueda
    vectorial de perfiles.

    Contrato de score:
    Una puntuación mayor siempre representa un destino más relevante.
    """
    destination_id: str
    score: float
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "destination_id": self.destination_id,
            "score": round(float(self.score), 4),
            "metadata": self.metadata,
        }


@dataclass
class DestinationProfile:
    # Representa la entidad canónica de un Pueblo Mágico (unidad de acción del recomendador)
    destination_id: str
    town_id: str
    town_name: str
    region: str
    region_name: str
    n_reviews: int
    polarity_mean: float
    polarity_std: float
    pol_1_pct: float
    pol_2_pct: float
    pol_3_pct: float
    pol_4_pct: float
    pol_5_pct: float
    hotel_count: int
    hotel_pct: float
    restaurant_count: int
    restaurant_pct: float
    attractive_count: int
    attractive_pct: float
    other_count: int = 0
    other_pct: float = 0.0
    profile_text: str = ""
    contract_version: str = "1.2.0"

    def to_dict(self) -> dict[str, Any]:
        return {
            "destination_id": self.destination_id,
            "town_id": self.town_id,
            "town_name": self.town_name,
            "region": self.region,
            "region_name": self.region_name,
            "n_reviews": int(self.n_reviews),
            "polarity_mean": round(float(self.polarity_mean), 4),
            "polarity_std": round(float(self.polarity_std), 4),
            "pol_1_pct": round(float(self.pol_1_pct), 4),
            "pol_2_pct": round(float(self.pol_2_pct), 4),
            "pol_3_pct": round(float(self.pol_3_pct), 4),
            "pol_4_pct": round(float(self.pol_4_pct), 4),
            "pol_5_pct": round(float(self.pol_5_pct), 4),
            "hotel_count": int(self.hotel_count),
            "hotel_pct": round(float(self.hotel_pct), 4),
            "restaurant_count": int(self.restaurant_count),
            "restaurant_pct": round(float(self.restaurant_pct), 4),
            "attractive_count": int(self.attractive_count),
            "attractive_pct": round(float(self.attractive_pct), 4),
            "other_count": int(self.other_count),
            "other_pct": round(float(self.other_pct), 4),
            "profile_text": self.profile_text,
            "contract_version": self.contract_version,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DestinationProfile":
        return cls(
            destination_id=str(data["destination_id"]),
            town_id=str(data["town_id"]),
            town_name=str(data["town_name"]),
            region=str(data["region"]),
            region_name=str(data["region_name"]),
            n_reviews=int(data["n_reviews"]),
            polarity_mean=float(data["polarity_mean"]),
            polarity_std=float(data["polarity_std"]),
            pol_1_pct=float(data["pol_1_pct"]),
            pol_2_pct=float(data["pol_2_pct"]),
            pol_3_pct=float(data["pol_3_pct"]),
            pol_4_pct=float(data["pol_4_pct"]),
            pol_5_pct=float(data["pol_5_pct"]),
            hotel_count=int(data["hotel_count"]),
            hotel_pct=float(data["hotel_pct"]),
            restaurant_count=int(data["restaurant_count"]),
            restaurant_pct=float(data["restaurant_pct"]),
            attractive_count=int(data["attractive_count"]),
            attractive_pct=float(data["attractive_pct"]),
            other_count=int(data.get("other_count", 0)),
            other_pct=float(data.get("other_pct", 0.0)),
            profile_text=str(data.get("profile_text", "")),
            contract_version=str(data.get("contract_version", "1.2.0")),
        )


@dataclass
class ProfileFeature:
    # Representa un aspecto o atributo evaluado en un destino (clave compuesta destination_id + feature_id)
    destination_id: str
    town_id: str
    feature_id: str
    feature_category: str
    feature_value: str
    extraction_method: str
    affirmative_review_count: int
    negated_review_count: int
    ambiguous_review_count: int
    selected_evidence_count: int
    affirmative_prevalence: float
    negated_prevalence: float
    bayesian_prior: float
    adjusted_score: float | None
    support_status: str  # "supported", "low_support", "unknown"

    def to_dict(self) -> dict[str, Any]:
        return {
            "destination_id": self.destination_id,
            "town_id": self.town_id,
            "feature_id": self.feature_id,
            "feature_category": self.feature_category,
            "feature_value": self.feature_value,
            "extraction_method": self.extraction_method,
            "affirmative_review_count": int(self.affirmative_review_count),
            "negated_review_count": int(self.negated_review_count),
            "ambiguous_review_count": int(self.ambiguous_review_count),
            "selected_evidence_count": int(self.selected_evidence_count),
            "affirmative_prevalence": round(float(self.affirmative_prevalence), 4),
            "negated_prevalence": round(float(self.negated_prevalence), 4),
            "bayesian_prior": round(float(self.bayesian_prior), 4),
            "adjusted_score": (
                round(float(self.adjusted_score), 4)
                if self.adjusted_score is not None
                else None
            ),
            "support_status": self.support_status,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ProfileFeature":
        adj = data.get("adjusted_score")
        if adj is not None:
            import math

            adj = None if (isinstance(adj, float) and math.isnan(adj)) else float(adj)

        return cls(
            destination_id=str(data["destination_id"]),
            town_id=str(data["town_id"]),
            feature_id=str(data["feature_id"]),
            feature_category=str(data["feature_category"]),
            feature_value=str(data["feature_value"]),
            extraction_method=str(data.get("extraction_method", "rule_vocabulary_v1")),
            affirmative_review_count=int(data["affirmative_review_count"]),
            negated_review_count=int(data["negated_review_count"]),
            ambiguous_review_count=int(data["ambiguous_review_count"]),
            selected_evidence_count=int(data.get("selected_evidence_count", 0)),
            affirmative_prevalence=float(data["affirmative_prevalence"]),
            negated_prevalence=float(data["negated_prevalence"]),
            bayesian_prior=float(data["bayesian_prior"]),
            adjusted_score=adj,
            support_status=str(data["support_status"]),
        )


@dataclass
class ProfileEvidence:
    # Representa una cita textual representativa seleccionada para explicabilidad
    destination_id: str
    feature_id: str
    doc_id: str
    town_id: str
    polarity: int
    assertion: str  # "affirmed", "negated", "ambiguous"
    matched_terms: str
    text_snippet: str
    source_language: str = "es"

    def to_dict(self) -> dict[str, Any]:
        return {
            "destination_id": self.destination_id,
            "feature_id": self.feature_id,
            "doc_id": self.doc_id,
            "town_id": self.town_id,
            "polarity": int(self.polarity),
            "assertion": self.assertion,
            "matched_terms": self.matched_terms,
            "text_snippet": self.text_snippet,
            "source_language": self.source_language,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ProfileEvidence":
        return cls(
            destination_id=str(data["destination_id"]),
            feature_id=str(data["feature_id"]),
            doc_id=str(data["doc_id"]),
            town_id=str(data["town_id"]),
            polarity=int(data["polarity"]),
            assertion=str(data["assertion"]),
            matched_terms=str(data["matched_terms"]),
            text_snippet=str(data["text_snippet"]),
            source_language=str(data.get("source_language", "es")),
        )


def matches_filter(metadata: dict[str, Any], where: dict[str, Any] | None) -> bool:
    # Evalúa si los metadatos de un documento satisfacen la condición 'where'
    if not where:
        return True

    for key, condition in where.items():
        val = metadata.get(key)

        # Filtro de polaridad con operador >= o entero directo
        if key == "polarity":
            if isinstance(condition, dict) and "$gte" in condition:
                if val is None or val < condition["$gte"]:
                    return False
            elif isinstance(condition, (int, float)):
                if val is None or val != condition:
                    return False
            continue

        # Filtro de igualdad o pertenencia en lista para town_id o type
        if isinstance(condition, (list, set, tuple)):
            if val not in condition:
                return False
        else:
            if val != condition:
                return False

    return True
