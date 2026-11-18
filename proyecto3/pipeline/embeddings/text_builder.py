
"""Construcción de textos e identificadores para ML-02."""

from dataclasses import dataclass

import pandas as pd

from pipeline.preprocessing.documents.config import OUTPUT_DOCS_PATH
from pipeline.embeddings.load_artifacts import load_artifacts


# ============================================================
# CONFIGURACIÓN
# ============================================================

INCLUDE_UNKNOWN_FEATURES = True

FEATURE_SUPPORT_STATUSES = {
    "supported",
    "low_support",
    "unknown",
}


# ============================================================
# ESTRUCTURA DE RESULTADOS
# ============================================================

@dataclass
class EmbeddingInput:
    """Textos e identificadores preparados para generar embeddings."""

    ids: list[str]
    texts: list[str]
    metadata: list[dict]


@dataclass
class ML02TextData:
    documents: EmbeddingInput
    destinations: EmbeddingInput
    features: EmbeddingInput
    evidence: EmbeddingInput


# ============================================================
# FUNCIONES AUXILIARES
# ============================================================

def _clean_text(value):
    """
    Comprueba que un valor pueda utilizarse como texto.

    No modifica el contenido original; únicamente comprueba
    si está vacío y devuelve su representación textual.
    """

    if pd.isna(value):
        return None

    text = str(value)

    if not text.strip():
        return None

    return text


def _prepare_input(ids, texts, metadata):
    """Construye una estructura de entrada y omite textos vacíos."""

    valid_ids = []
    valid_texts = []
    valid_metadata = []

    skipped = 0

    for identifier, text, meta in zip(ids, texts, metadata):

        clean_text = _clean_text(text)

        if clean_text is None:
            skipped += 1
            continue

        valid_ids.append(str(identifier))
        valid_texts.append(clean_text)
        valid_metadata.append(meta)

    return EmbeddingInput(
        ids=valid_ids,
        texts=valid_texts,
        metadata=valid_metadata,
    ), skipped


# ============================================================
# DESTINOS
# ============================================================

def build_destination_inputs(destinations):

    ids = destinations["destination_id"].tolist()
    texts = destinations["profile_text"].tolist()

    metadata = []

    for _, row in destinations.iterrows():
        metadata.append({
            "entity_type": "destination",
            "destination_id": str(row["destination_id"]),
            "town_id": str(row["town_id"]),
            "town_name": str(row["town_name"]),
            "region_name": str(row["region_name"]),
            "n_reviews": int(row["n_reviews"]),
        })

    return _prepare_input(ids, texts, metadata)


# ============================================================
# CARACTERÍSTICAS
# ============================================================

def build_feature_text(row):
    """Construye el texto semántico de una característica."""

    return (
        f"Característica: {row['feature_category']}. "
        f"Valor: {row['feature_value']}. "
        f"Estado de soporte: {row['support_status']}."
    )


def build_feature_inputs(features):

    dataframe = features.copy()

    dataframe["support_status"] = (
        dataframe["support_status"]
        .astype("string")
        .str.strip()
        .str.lower()
    )

    invalid_statuses = (
        set(dataframe["support_status"].dropna().unique())
        - FEATURE_SUPPORT_STATUSES
    )

    if invalid_statuses:
        raise ValueError(
            "Se encontraron estados de soporte desconocidos: "
            f"{sorted(invalid_statuses)}"
        )

    if not INCLUDE_UNKNOWN_FEATURES:
        dataframe = dataframe[
            dataframe["support_status"].isin(
                {"supported", "low_support"}
            )
        ]

    ids = []
    texts = []
    metadata = []

    for _, row in dataframe.iterrows():

        identifier = (
            f"{row['destination_id']}::"
            f"{row['feature_id']}"
        )

        ids.append(identifier)
        texts.append(build_feature_text(row))

        metadata.append({
            "entity_type": "feature",
            "destination_id": str(row["destination_id"]),
            "town_id": str(row["town_id"]),
            "feature_id": str(row["feature_id"]),
            "feature_category": str(row["feature_category"]),
            "feature_value": str(row["feature_value"]),
            "support_status": str(row["support_status"]),
            "affirmative_review_count": int(
                row["affirmative_review_count"]
            ),
            "negated_review_count": int(
                row["negated_review_count"]
            ),
            "ambiguous_review_count": int(
                row["ambiguous_review_count"]
            ),
            "selected_evidence_count": int(
                row["selected_evidence_count"]
            ),
            "adjusted_score": float(row["adjusted_score"]),
        })

    return _prepare_input(ids, texts, metadata)


# ============================================================
# EVIDENCIAS
# ============================================================

def build_evidence_inputs(evidence):

    ids = []
    texts = []
    metadata = []

    for _, row in evidence.iterrows():

        identifier = (
            f"{row['destination_id']}::"
            f"{row['feature_id']}::"
            f"{row['doc_id']}"
        )

        ids.append(identifier)
        texts.append(row["text_snippet"])

        matched_terms = row.get("matched_terms", [])

        if isinstance(matched_terms, (list, tuple)):
            matched_terms = list(matched_terms)
        elif matched_terms is None:
            matched_terms = []
        elif isinstance(matched_terms, float) and pd.isna(matched_terms):
            matched_terms = []
        else:
            matched_terms = [str(matched_terms)]

        metadata.append({
            "entity_type": "evidence",
            "destination_id": str(row["destination_id"]),
            "feature_id": str(row["feature_id"]),
            "doc_id": str(row["doc_id"]),
            "town_id": str(row["town_id"]),
            "polarity": str(row["polarity"]),
            "assertion": str(row["assertion"]),
            "matched_terms": matched_terms,
            "source_language": str(row["source_language"]),
        })

    return _prepare_input(ids, texts, metadata)


# ============================================================
# DOCUMENTOS
# ============================================================


def build_document_inputs(
    documents,
    text_field="embedding_text",
):
    """
    Prepara documentos utilizando el campo textual oficial.

    Conserva el texto original sin modificar para respetar
    los hashes del contrato de documentos.
    """

    required_columns = {
        "doc_id",
        "town_id",
        "town_name",
        "region_name",
        "type",
        "polarity",
        text_field,
    }

    missing = required_columns - set(documents.columns)

    if missing:
        raise ValueError(
            "El archivo de documentos no contiene las columnas: "
            f"{sorted(missing)}"
        )

    if documents["doc_id"].duplicated().any():
        raise ValueError(
            "Hay doc_id duplicados en el archivo de documentos."
        )

    ids = documents["doc_id"].tolist()
    texts = documents[text_field].tolist()

    metadata = []

    for _, row in documents.iterrows():
        metadata.append({
            "entity_type": "document",
            "doc_id": str(row["doc_id"]),
            "town_id": str(row["town_id"]),
            "town_name": str(row["town_name"]),
            "region_name": str(row["region_name"]),
            "type": str(row["type"]),
            "polarity": int(row["polarity"]),
        })

    return _prepare_input(ids, texts, metadata)


# ============================================================
# CONSTRUCCIÓN GENERAL
# ============================================================

def build_profile_inputs():

    data = load_artifacts()

    destinations, skipped_destinations = (
        build_destination_inputs(data.destinations)
    )

    features, skipped_features = (
        build_feature_inputs(data.features)
    )

    evidence, skipped_evidence = (
        build_evidence_inputs(data.evidence)
    )

    print("\n" + "=" * 65)
    print("TEXTOS PREPARADOS PARA ML-02")
    print("=" * 65)

    print(f"Destinos: {len(destinations.ids):,}")
    print(f"Características: {len(features.ids):,}")
    print(f"Evidencias: {len(evidence.ids):,}")

    print("\nRegistros omitidos por texto vacío:")

    print(f"Destinos: {skipped_destinations}")
    print(f"Características: {skipped_features}")
    print(f"Evidencias: {skipped_evidence}")

    return destinations, features, evidence




def build_document_artifact():

    documents = pd.read_parquet(OUTPUT_DOCS_PATH)

    result, skipped = build_document_inputs(
        documents,
        text_field="embedding_text",
    )

    print("\n" + "=" * 65)
    print("DOCUMENTOS PREPARADOS PARA ML-02")
    print("=" * 65)

    print(f"Registros originales: {len(documents):,}")
    print(f"Documentos válidos: {len(result.ids):,}")
    print(f"Documentos omitidos: {skipped:,}")
    print(f"Campo textual: embedding_text")

    return result



def build_all_inputs():

    documents = build_document_artifact()

    destinations, features, evidence = build_profile_inputs()

    data = ML02TextData(
        documents=documents,
        destinations=destinations,
        features=features,
        evidence=evidence,
    )

    print("\n" + "=" * 65)
    print("RESUMEN GENERAL DE ML-02")
    print("=" * 65)

    print(f"Documentos: {len(data.documents.ids):,}")
    print(f"Destinos: {len(data.destinations.ids):,}")
    print(f"Características: {len(data.features.ids):,}")
    print(f"Evidencias: {len(data.evidence.ids):,}")

    return data
