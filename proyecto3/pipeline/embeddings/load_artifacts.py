
"""Carga y validación de los artefactos de DATA-03 para ML-01."""

from dataclasses import dataclass

import pandas as pd

from pipeline.embeddings.config import (
    DESTINATIONS_PATH,
    PROFILE_FEATURES_PATH,
    PROFILE_EVIDENCE_PATH,
)


@dataclass
class ExperimentData:
    destinations: pd.DataFrame
    features: pd.DataFrame
    evidence: pd.DataFrame


REQUIRED_COLUMNS = {
    "destinations": {
        "destination_id",
        "town_id",
        "town_name",
        "region_name",
        "n_reviews",
        "profile_text",
    },
    "features": {
        "destination_id",
        "town_id",
        "feature_id",
        "feature_category",
        "feature_value",
        "affirmative_review_count",
        "negated_review_count",
        "ambiguous_review_count",
        "selected_evidence_count",
        "adjusted_score",
        "support_status",
    },
    "evidence": {
        "destination_id",
        "feature_id",
        "doc_id",
        "town_id",
        "polarity",
        "assertion",
        "text_snippet",
        "source_language",
    },
}


def _validate_columns(
    dataframe: pd.DataFrame,
    required: set[str],
    name: str,
) -> None:
    """Comprueba que estén presentes las columnas necesarias."""

    missing = required - set(dataframe.columns)

    if missing:
        raise ValueError(
            f"El archivo {name} no contiene las columnas: "
            f"{sorted(missing)}"
        )


def load_artifacts() -> ExperimentData:
    """Carga los tres artefactos principales del experimento."""

    destinations = pd.read_parquet(DESTINATIONS_PATH)
    features = pd.read_parquet(PROFILE_FEATURES_PATH)
    evidence = pd.read_parquet(PROFILE_EVIDENCE_PATH)

    _validate_columns(
        destinations,
        REQUIRED_COLUMNS["destinations"],
        "data03_destinations.parquet",
    )

    _validate_columns(
        features,
        REQUIRED_COLUMNS["features"],
        "data03_profile_features.parquet",
    )

    _validate_columns(
        evidence,
        REQUIRED_COLUMNS["evidence"],
        "data03_profile_evidence.parquet",
    )

    data = ExperimentData(
        destinations=destinations,
        features=features,
        evidence=evidence,
    )

    validate_artifacts(data)

    return data


def validate_artifacts(data: ExperimentData) -> None:
    """Valida integridad básica y relaciones entre artefactos."""

    destinations = data.destinations
    features = data.features
    evidence = data.evidence

    # 1. Identificadores únicos de destinos.
    if destinations["destination_id"].duplicated().any():
        raise ValueError("Hay destination_id duplicados.")

    # 2. Comprobar que cada destino tenga texto de perfil.
    if destinations["profile_text"].isna().any():
        raise ValueError("Hay destinos sin profile_text.")

    if destinations["profile_text"].str.strip().eq("").any():
        raise ValueError("Hay destinos con profile_text vacío.")

    # 3. Comprobar unicidad de características por destino.
    feature_keys = ["destination_id", "feature_id"]

    if features.duplicated(feature_keys).any():
        raise ValueError(
            "Hay características duplicadas para un mismo destino."
        )

    # 4. Comprobar referencias de características a destinos.
    destination_ids = set(destinations["destination_id"])
    feature_destination_ids = set(features["destination_id"])

    invalid_features = feature_destination_ids - destination_ids

    if invalid_features:
        raise ValueError(
            f"Hay características asociadas a destinos inexistentes: "
            f"{sorted(invalid_features)[:10]}"
        )

    # 5. Comprobar referencias de evidencias a características.
    valid_feature_keys = set(
        zip(features["destination_id"], features["feature_id"])
    )

    evidence_feature_keys = set(
        zip(evidence["destination_id"], evidence["feature_id"])
    )

    invalid_evidence = evidence_feature_keys - valid_feature_keys

    if invalid_evidence:
        raise ValueError(
            "Hay evidencias asociadas a características inexistentes. "
            f"Ejemplos: {list(invalid_evidence)[:5]}"
        )

    # 6. Revisar valores nulos en campos importantes.
    for name, dataframe, columns in [
        (
            "destinos",
            destinations,
            ["destination_id", "town_name", "profile_text"],
        ),
        (
            "características",
            features,
            ["destination_id", "feature_id", "feature_value"],
        ),
        (
            "evidencias",
            evidence,
            ["destination_id", "feature_id", "doc_id", "assertion"],
        ),
    ]:
        null_counts = dataframe[columns].isna().sum()
        null_counts = null_counts[null_counts > 0]

        if not null_counts.empty:
            print(f"\nAdvertencia: valores nulos en {name}:")
            print(null_counts.to_string())


def print_summary(data: ExperimentData) -> None:
    """Imprime un resumen de los datos cargados."""

    print("\n" + "=" * 65)
    print("RESUMEN DE ARTEFACTOS PARA ML-01")
    print("=" * 65)

    print(f"\nDestinos: {len(data.destinations):,}")
    print(f"Características: {len(data.features):,}")
    print(f"Evidencias: {len(data.evidence):,}")

    print("\nCaracterísticas por categoría:")
    print(
        data.features["feature_category"]
        .value_counts()
        .to_string()
    )

    print("\nEstado de soporte de características:")
    print(
        data.features["support_status"]
        .value_counts(dropna=False)
        .to_string()
    )

    print("\nTipos de afirmación en las evidencias:")
    print(
        data.evidence["assertion"]
        .value_counts(dropna=False)
        .to_string()
    )

    print("\nIdiomas de las evidencias:")
    print(
        data.evidence["source_language"]
        .value_counts(dropna=False)
        .to_string()
    )

    print("\n" + "=" * 65)
    print("VALIDACIÓN COMPLETADA")
    print("=" * 65)


if __name__ == "__main__":
    experiment_data = load_artifacts()
    print_summary(experiment_data)
