"""Prepara los corpus de destinos, características y evidencias para ML-01."""

import json
from pathlib import Path

import pandas as pd

from pipeline.embeddings.config import (
    DESTINATIONS_PATH,
    PROFILE_FEATURES_PATH,
    PROFILE_EVIDENCE_PATH,
    RESULTS_DIR,
)
from pipeline.embeddings.queries import get_queries


OUTPUT_DIR = RESULTS_DIR / "corpus"
OUTPUT_PARQUET = OUTPUT_DIR / "corpus_documents.parquet"
OUTPUT_CSV = OUTPUT_DIR / "corpus_documents.csv"
OUTPUT_QUERIES = OUTPUT_DIR / "queries.json"


def clean_value(value):
    """Convierte valores faltantes en texto vacío."""
    if pd.isna(value):
        return ""
    return str(value).strip()


def format_number(value, decimals=3):
    """Formatea valores numéricos sin generar texto para valores faltantes."""
    if pd.isna(value):
        return ""
    return f"{float(value):.{decimals}f}"


def format_prevalence(value):
    """Representa prevalencias entre 0 y 1 como porcentajes."""
    if pd.isna(value):
        return ""
    return f"{float(value):.1%}"


def load_data():
    """Carga los tres artefactos generados por DATA-03."""

    destinations = pd.read_parquet(DESTINATIONS_PATH)
    features = pd.read_parquet(PROFILE_FEATURES_PATH)
    evidence = pd.read_parquet(PROFILE_EVIDENCE_PATH)

    print("Artefactos cargados:")
    print(f"  Destinos:       {len(destinations):,}")
    print(f"  Características: {len(features):,}")
    print(f"  Evidencias:     {len(evidence):,}")

    return destinations, features, evidence


def validate_columns(destinations, features, evidence):
    """Comprueba que existan las columnas necesarias."""

    required = {
        "destinos": (
            destinations,
            {
                "destination_id",
                "town_id",
                "town_name",
                "region_name",
                "profile_text",
            },
        ),
        "características": (
            features,
            {
                "destination_id",
                "town_id",
                "feature_id",
                "feature_category",
                "feature_value",
                "affirmative_review_count",
                "negated_review_count",
                "selected_evidence_count",
                "affirmative_prevalence",
                "negated_prevalence",
                "adjusted_score",
                "support_status",
            },
        ),
        "evidencias": (
            evidence,
            {
                "destination_id",
                "feature_id",
                "doc_id",
                "town_id",
                "assertion",
                "text_snippet",
                "source_language",
            },
        ),
    }

    for name, (df, columns) in required.items():
        missing = columns - set(df.columns)

        if missing:
            raise ValueError(
                f"Faltan columnas en el artefacto de {name}: "
                f"{sorted(missing)}"
            )


def prepare_destination_documents(destinations):
    """Genera un documento por destino utilizando profile_text."""

    documents = []

    for _, row in destinations.iterrows():
        text = clean_value(row["profile_text"])

        if not text:
            continue

        documents.append({
            "document_id": f"destination_{row['destination_id']}",
            "document_type": "destination",
            "destination_id": clean_value(row["destination_id"]),
            "town_id": clean_value(row["town_id"]),
            "town_name": clean_value(row["town_name"]),
            "region": clean_value(row["region_name"]),
            "feature_id": "",
            "feature_category": "",
            "feature_value": "",
            "support_status": "",
            "assertion": "",
            "source_language": "",
            "text": text,
        })

    return documents


def prepare_feature_documents(features, destinations):
    """Genera un documento por característica de cada destino."""

    destination_info = (
        destinations[
            ["destination_id", "town_name", "region_name"]
        ]
        .drop_duplicates("destination_id")
        .set_index("destination_id")
        .to_dict("index")
    )

    documents = []

    for _, row in features.iterrows():
        destination_id = clean_value(row["destination_id"])
        info = destination_info.get(destination_id, {})

        town_name = clean_value(info.get("town_name"))
        region = clean_value(info.get("region_name"))

        category = clean_value(row["feature_category"])
        value = clean_value(row["feature_value"])
        status = clean_value(row["support_status"])

        text_parts = [
            f"Destino: {town_name}.",
            f"Región: {region}." if region else "",
            f"Característica turística: {value}.",
            f"Categoría: {category}.",
            f"Estado de soporte: {status}.",
            (
                "Reseñas afirmativas: "
                f"{clean_value(row['affirmative_review_count'])}."
            ),
            (
                "Reseñas negativas: "
                f"{clean_value(row['negated_review_count'])}."
            ),
            (
                "Evidencias seleccionadas: "
                f"{clean_value(row['selected_evidence_count'])}."
            ),
        ]

        affirmative = format_prevalence(
            row["affirmative_prevalence"]
        )
        negated = format_prevalence(
            row["negated_prevalence"]
        )
        score = format_number(row["adjusted_score"])

        if affirmative:
            text_parts.append(
                f"Prevalencia afirmativa: {affirmative}."
            )

        if negated:
            text_parts.append(
                f"Prevalencia negativa: {negated}."
            )

        if score:
            text_parts.append(
                f"Puntuación ajustada: {score}."
            )

        text = " ".join(part for part in text_parts if part)

        documents.append({
            "document_id": (
                f"feature_{destination_id}_{clean_value(row['feature_id'])}"
            ),
            "document_type": "feature",
            "destination_id": destination_id,
            "town_id": clean_value(row["town_id"]),
            "town_name": town_name,
            "region": region,
            "feature_id": clean_value(row["feature_id"]),
            "feature_category": category,
            "feature_value": value,
            "support_status": status,
            "assertion": "",
            "source_language": "",
            "text": text,
        })

    return documents


def prepare_evidence_documents(evidence, features, destinations):
    """Genera documentos de evidencia conservando su tipo de afirmación."""

    feature_info = (
        features[
            [
                "destination_id",
                "feature_id",
                "feature_category",
                "feature_value",
                "support_status",
            ]
        ]
        .drop_duplicates(["destination_id", "feature_id"])
        .set_index(["destination_id", "feature_id"])
        .to_dict("index")
    )

    destination_info = (
        destinations[
            ["destination_id", "town_name", "region_name"]
        ]
        .drop_duplicates("destination_id")
        .set_index("destination_id")
        .to_dict("index")
    )

    assertion_labels = {
        "affirmed": "afirmación",
        "negated": "negación",
        "ambiguous": "ambigua",
    }

    documents = []

    for i, (_, row) in enumerate(evidence.iterrows()):
        destination_id = clean_value(row["destination_id"])
        feature_id = clean_value(row["feature_id"])

        destination = destination_info.get(destination_id, {})
        feature = feature_info.get(
            (destination_id, feature_id), {}
        )

        town_name = clean_value(destination.get("town_name"))
        region = clean_value(destination.get("region_name"))

        category = clean_value(
            feature.get("feature_category")
        )
        value = clean_value(
            feature.get("feature_value")
        )
        status = clean_value(
            feature.get("support_status")
        )

        assertion = clean_value(row["assertion"])
        assertion_label = assertion_labels.get(
            assertion,
            assertion,
        )

        snippet = clean_value(row["text_snippet"])

        if not snippet:
            continue

        text_parts = [
            f"Destino: {town_name}.",
            f"Región: {region}." if region else "",
            f"Característica relacionada: {value}." if value else "",
            f"Categoría: {category}." if category else "",
            f"Estado de soporte de la característica: {status}."
            if status else "",
            f"Tipo de evidencia: {assertion_label}.",
            f"Fragmento de reseña: {snippet}",
        ]

        text = " ".join(part for part in text_parts if part)

        documents.append({
            "document_id": (f"evidence_{destination_id}_{feature_id}_"
                            f"{clean_value(row['doc_id'])}_{i}"),
            "document_type": "evidence",
            "destination_id": destination_id,
            "town_id": clean_value(row["town_id"]),
            "town_name": town_name,
            "region": region,
            "feature_id": feature_id,
            "feature_category": category,
            "feature_value": value,
            "support_status": status,
            "assertion": assertion,
            "source_language": clean_value(row["source_language"]),
            "text": text,
        })

    return documents


def save_queries():
    """Guarda las consultas originales y sus conceptos esperados."""

    queries = get_queries()

    OUTPUT_QUERIES.write_text(
        json.dumps(
            queries,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    return queries


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    destinations, features, evidence = load_data()

    validate_columns(destinations, features, evidence)

    destination_docs = prepare_destination_documents(
        destinations
    )

    feature_docs = prepare_feature_documents(
        features,
        destinations,
    )

    evidence_docs = prepare_evidence_documents(
        evidence,
        features,
        destinations,
    )

    all_documents = (
        destination_docs
        + feature_docs
        + evidence_docs
    )

    corpus = pd.DataFrame(all_documents)

    if corpus.empty:
        raise ValueError("El corpus generado está vacío.")

    if corpus["document_id"].duplicated().any():
        duplicates = corpus.loc[
            corpus["document_id"].duplicated(),
            "document_id",
        ].tolist()

        raise ValueError(
            f"Se encontraron identificadores duplicados: {duplicates[:10]}"
        )

    if corpus["text"].isna().any():
        raise ValueError(
            "El corpus contiene documentos sin texto."
        )

    corpus.to_parquet(
        OUTPUT_PARQUET,
        index=False,
    )

    corpus.to_csv(
        OUTPUT_CSV,
        index=False,
        encoding="utf-8-sig",
    )

    queries = save_queries()

    print("\nCORPUS GENERADO CORRECTAMENTE")
    print("-" * 45)

    print(f"Destinos:       {len(destination_docs):,}")
    print(f"Características: {len(feature_docs):,}")
    print(f"Evidencias:     {len(evidence_docs):,}")
    print(f"Total:          {len(corpus):,}")
    print(f"Consultas:      {len(queries):,}")

    print("\nDocumentos por tipo:")
    print(corpus["document_type"].value_counts())

    print("\nEvidencias por tipo de afirmación:")
    print(
        corpus.loc[
            corpus["document_type"] == "evidence",
            "assertion",
        ].value_counts()
    )

    print("\nArchivos generados:")
    print(f"  {OUTPUT_PARQUET}")
    print(f"  {OUTPUT_CSV}")
    print(f"  {OUTPUT_QUERIES}")


if __name__ == "__main__":
    main()