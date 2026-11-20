
"""Evalúa la recuperación de documentos y destinos mediante similitud coseno."""

import json
import re
import unicodedata

import numpy as np
import pandas as pd

from pipeline.embeddings.config import (
    CANDIDATE_MODELS,
    RESULTS_DIR,
)
from pipeline.embeddings.queries_ml04 import get_queries


CORPUS_PATH = RESULTS_DIR / "corpus" / "corpus_documents.parquet"
MODELS_DIR = RESULTS_DIR / "models"

TOP_K = 10
TOP_K_TYPE = 5

# Cantidad de documentos de evidencia o características
# que se guardarán como ejemplos por destino.
TOP_K_EVIDENCE = 3


def normalize_text(text):
    """Normaliza texto para comparar conceptos de manera léxica."""

    text = str(text).lower()

    text = unicodedata.normalize("NFD", text)

    text = "".join(
        char
        for char in text
        if unicodedata.category(char) != "Mn"
    )

    text = re.sub(r"[^a-z0-9\s]", " ", text)

    return " ".join(text.split())


def find_concepts(expected_concepts, texts):
    """Identifica conceptos esperados presentes literalmente en los textos."""

    combined_text = normalize_text(" ".join(texts))

    matched = []

    for concept in expected_concepts:
        normalized_concept = normalize_text(concept)

        if normalized_concept and normalized_concept in combined_text:
            matched.append(concept)

    return matched


def load_model_data(model_config):
    """Carga los embeddings y metadatos de un modelo."""

    model_dir = RESULTS_DIR /"models"/ model_config.name

    document_embeddings = np.load(
        model_dir / "document_embeddings_ml04.npy"
    )

    query_embeddings = np.load(
        model_dir / "query_embeddings_ml04.npy"
    )

    metadata = pd.read_parquet(
        model_dir / "document_metadata_ml04.parquet"
    )

    return document_embeddings, query_embeddings, metadata


def validate_model_data(
    document_embeddings,
    query_embeddings,
    metadata,
    corpus,
    queries,
):
    """Comprueba que los vectores y metadatos estén alineados."""

    if len(document_embeddings) != len(corpus):
        raise ValueError(
            "La cantidad de embeddings no coincide con el corpus."
        )

    if len(metadata) != len(corpus):
        raise ValueError(
            "La cantidad de metadatos no coincide con el corpus."
        )

    if len(query_embeddings) != len(queries):
        raise ValueError(
            "La cantidad de embeddings no coincide con las consultas."
        )

    if not np.isfinite(document_embeddings).all():
        raise ValueError("Hay valores no finitos en los documentos.")

    if not np.isfinite(query_embeddings).all():
        raise ValueError("Hay valores no finitos en las consultas.")


def retrieve(
    query_embedding,
    document_embeddings,
    corpus,
    metadata,
    top_k,
):
    """Recupera los documentos más similares a una consulta."""

    similarities = document_embeddings @ query_embedding

    indices = np.argsort(similarities)[::-1][:top_k]

    results = []

    for rank, index in enumerate(indices, start=1):
        results.append({
            "rank": rank,
            "similarity": float(similarities[index]),
            "document_id": metadata.iloc[index]["document_id"],
            "document_type": metadata.iloc[index]["document_type"],
            "destination_id": metadata.iloc[index]["destination_id"],
            "town_name": metadata.iloc[index]["town_name"],
            "feature_category": metadata.iloc[index]["feature_category"],
            "feature_value": metadata.iloc[index]["feature_value"],
            "support_status": metadata.iloc[index]["support_status"],
            "assertion": metadata.iloc[index]["assertion"],
            "text": corpus.iloc[index]["text"],
        })

    return results


def get_max_similarity(documents):
    """Obtiene la máxima similitud de un grupo de documentos."""

    if documents.empty:
        return np.nan

    return float(documents["similarity"].max())


def get_top_documents_json(documents, top_k=TOP_K_EVIDENCE):
    """Convierte los documentos más similares en una cadena JSON."""

    if documents.empty:
        return "[]"

    columns = [
        "document_id",
        "similarity",
        "document_type",
        "feature_category",
        "feature_value",
        "support_status",
        "assertion",
        "text",
    ]

    available_columns = [
        column
        for column in columns
        if column in documents.columns
    ]

    selected = (
        documents
        .sort_values("similarity", ascending=False)
        .head(top_k)
    )

    records = []

    for _, row in selected[available_columns].iterrows():

        record = {}

        for column in available_columns:
            value = row[column]

            if pd.isna(value):
                value = None
            elif isinstance(value, np.generic):
                value = value.item()

            record[column] = value

        records.append(record)

    return json.dumps(records, ensure_ascii=False)


def rank_destinations(
    query_embedding,
    document_embeddings,
    corpus,
    metadata,
):
    """
    Genera un ranking de destinos únicos.

    La puntuación positiva se calcula con el promedio de las
    máximas similitudes disponibles en tres canales:

    1. Perfil general del destino.
    2. Características con soporte suficiente.
    3. Evidencias afirmativas.

    Las evidencias negativas y ambiguas se conservan por separado.
    No aumentan ni reducen directamente la puntuación positiva.
    """

    scored_documents = metadata.copy().reset_index(drop=True)

    scored_documents["text"] = (
        corpus["text"].astype(str).to_numpy()
    )

    scored_documents["similarity"] = (
        document_embeddings @ query_embedding
    )

    # Normalizar los campos categóricos para evitar
    # diferencias por mayúsculas o espacios.
    scored_documents["document_type"] = (
        scored_documents["document_type"]
        .fillna("")
        .astype(str)
        .str.strip()
        .str.lower()
    )

    scored_documents["support_status"] = (
        scored_documents["support_status"]
        .fillna("")
        .astype(str)
        .str.strip()
        .str.lower()
    )

    scored_documents["assertion"] = (
        scored_documents["assertion"]
        .fillna("")
        .astype(str)
        .str.strip()
        .str.lower()
    )

    rankings = []

    # Agrupar todos los documentos pertenecientes a una localidad.
    for destination_id, destination_docs in (
        scored_documents
        .dropna(subset=["destination_id"])
        .groupby("destination_id", sort=False)
    ):

        destination_documents = destination_docs[
            destination_docs["document_type"] == "destination"
        ]

        feature_documents = destination_docs[
            destination_docs["document_type"] == "feature"
        ]

        evidence_documents = destination_docs[
            destination_docs["document_type"] == "evidence"
        ]

        # Solo características con soporte suficiente.
        supported_features = feature_documents[
            feature_documents["support_status"] == "supported"
        ]

        # Separar las evidencias según su polaridad.
        affirmed_evidence = evidence_documents[
            evidence_documents["assertion"] == "affirmed"
        ]

        negated_evidence = evidence_documents[
            evidence_documents["assertion"] == "negated"
        ]

        ambiguous_evidence = evidence_documents[
            evidence_documents["assertion"] == "ambiguous"
        ]

        # Similitud máxima de cada canal.
        destination_similarity = get_max_similarity(
            destination_documents
        )

        supported_feature_similarity = get_max_similarity(
            supported_features
        )

        affirmed_evidence_similarity = get_max_similarity(
            affirmed_evidence
        )

        negated_evidence_similarity = get_max_similarity(
            negated_evidence
        )

        ambiguous_evidence_similarity = get_max_similarity(
            ambiguous_evidence
        )

        # La puntuación positiva utiliza únicamente:
        # perfil general, características soportadas y afirmaciones.
        positive_channels = [
            destination_similarity,
            supported_feature_similarity,
            affirmed_evidence_similarity,
        ]

        positive_channels = [
            score
            for score in positive_channels
            if not pd.isna(score)
        ]

        positive_score = (
            float(np.mean(positive_channels))
            if positive_channels
            else np.nan
        )

        # Nombre del destino.
        town_names = (
            destination_docs["town_name"]
            .dropna()
            .astype(str)
        )

        town_name = (
            town_names.iloc[0]
            if not town_names.empty
            else "Desconocido"
        )

        rankings.append({
            "destination_id": destination_id,
            "town_name": town_name,

            # Puntuación utilizada para ordenar destinos.
            "positive_score": positive_score,

            # Similitudes independientes por canal.
            "destination_similarity": destination_similarity,
            "supported_feature_similarity": (
                supported_feature_similarity
            ),
            "affirmed_evidence_similarity": (
                affirmed_evidence_similarity
            ),

            # Señales que no se incorporan a la puntuación positiva.
            "negated_evidence_similarity": (
                negated_evidence_similarity
            ),
            "ambiguous_evidence_similarity": (
                ambiguous_evidence_similarity
            ),

            # Cantidad de documentos disponibles.
            "total_documents": len(destination_docs),
            "feature_count": len(feature_documents),
            "supported_feature_count": len(supported_features),
            "affirmed_evidence_count": len(affirmed_evidence),
            "negated_evidence_count": len(negated_evidence),
            "ambiguous_evidence_count": len(ambiguous_evidence),

            # Ejemplos para inspeccionar los resultados.
            "top_supported_features": get_top_documents_json(
                supported_features
            ),
            "top_affirmed_evidence": get_top_documents_json(
                affirmed_evidence
            ),
            "top_negated_evidence": get_top_documents_json(
                negated_evidence
            ),
            "top_ambiguous_evidence": get_top_documents_json(
                ambiguous_evidence
            ),
        })

    ranking_df = pd.DataFrame(rankings)

    if ranking_df.empty:
        return ranking_df

    # Ordenar por compatibilidad positiva.
    # La similitud del perfil general se utiliza como desempate.
    ranking_df = (
        ranking_df
        .sort_values(
            by=[
                "positive_score",
                "destination_similarity",
            ],
            ascending=[False, False],
            na_position="last",
            kind="mergesort",
        )
        .reset_index(drop=True)
    )

    ranking_df.insert(
        0,
        "rank",
        np.arange(1, len(ranking_df) + 1),
    )

    return ranking_df


def evaluate_query(
    model_name,
    query,
    query_embedding,
    document_embeddings,
    corpus,
    metadata,
):
    """Evalúa una consulta en el corpus completo y por tipo documental."""

    results = []
    coverage_results = []

    scopes = {
        "all": np.arange(len(corpus)),
        "destination": np.where(
            metadata["document_type"].values == "destination"
        )[0],
        "feature": np.where(
            metadata["document_type"].values == "feature"
        )[0],
        "evidence": np.where(
            metadata["document_type"].values == "evidence"
        )[0],
    }

    for scope, indices in scopes.items():

        if len(indices) == 0:
            continue

        scope_embeddings = document_embeddings[indices]

        scope_corpus = corpus.iloc[indices].reset_index(drop=True)

        scope_metadata = metadata.iloc[indices].reset_index(drop=True)

        top_k = TOP_K if scope == "all" else TOP_K_TYPE

        retrieved = retrieve(
            query_embedding,
            scope_embeddings,
            scope_corpus,
            scope_metadata,
            top_k,
        )

        for item in retrieved:
            results.append({
                "model_name": model_name,
                "query_id": query["query_id"],
                "intent": query["intent"],
                "scope": scope,
                **item,
            })

        # La cobertura se calcula sobre los primeros cinco resultados.
        top_five = retrieved[:5]

        matched_concepts = find_concepts(
            query["expected_concepts"],
            [item["text"] for item in top_five],
        )

        expected_count = len(query["expected_concepts"])

        coverage = (
            len(matched_concepts) / expected_count
            if expected_count else 0
        )

        coverage_results.append({
            "model_name": model_name,
            "query":query["query"],
            "query_id": query["query_id"],
            "intent": query["intent"],
            "scope": scope,
            "expected_concepts": json.dumps(
                query["expected_concepts"],
                ensure_ascii=False,
            ),
            "matched_concepts": json.dumps(
                matched_concepts,
                ensure_ascii=False,
            ),
            "expected_count": expected_count,
            "matched_count": len(matched_concepts),
            "concept_coverage_at_5": coverage,
        })

    return results, coverage_results


def main():
    if not CORPUS_PATH.is_file():
        raise FileNotFoundError(
            "No se encontró el corpus. "
            "Ejecuta primero prepare_corpus.py."
        )

    output_dir = RESULTS_DIR / "evaluation"
    output_dir.mkdir(parents=True, exist_ok=True)

    corpus = pd.read_parquet(CORPUS_PATH)
    queries = get_queries()

    all_results = []
    all_coverage = []
    all_destination_rankings = []

    print("=" * 65)
    print("EVALUACIÓN DE RELEVANCIA SEMÁNTICA - ML-01")
    print("=" * 65)

    print(f"Documentos: {len(corpus):,}")
    print(f"Consultas: {len(queries)}")

    for model_config in CANDIDATE_MODELS:

        print(f"\nEvaluando: {model_config.name}")

        (
            document_embeddings,
            query_embeddings,
            metadata,
        ) = load_model_data(model_config)

        validate_model_data(
            document_embeddings,
            query_embeddings,
            metadata,
            corpus,
            queries,
        )

        if not np.array_equal(
            metadata["document_id"].astype(str).values,
            corpus["document_id"].astype(str).values,
        ):
            raise ValueError(
                f"El orden de los documentos no coincide para "
                f"{model_config.name}."
            )

        for i, query in enumerate(queries):

            query_embedding = query_embeddings[i]

            # Evaluación documental original.
            results, coverage = evaluate_query(
                model_config.name,
                query,
                query_embedding,
                document_embeddings,
                corpus,
                metadata,
            )

            all_results.extend(results)
            all_coverage.extend(coverage)

            # Nueva evaluación: ranking de destinos únicos.
            destination_ranking = rank_destinations(
                query_embedding,
                document_embeddings,
                corpus,
                metadata,
            )

            if not destination_ranking.empty:

                destination_ranking.insert(
                    0,
                    "intent",
                    query["intent"],
                )

                destination_ranking.insert(
                    0,
                    "query_id",
                    query["query_id"],
                )

                destination_ranking.insert(
                    0,
                    "model_name",
                    model_config.name,
                )

                all_destination_rankings.extend(
                    destination_ranking.to_dict("records")
                )

        print(f"  Consultas evaluadas: {len(queries)}")

        del document_embeddings
        del query_embeddings

    results_df = pd.DataFrame(all_results)
    coverage_df = pd.DataFrame(all_coverage)
    destination_rankings_df = pd.DataFrame(
        all_destination_rankings
    )

    # Guardar evaluación documental.
    results_df.to_csv(
        output_dir / "retrieval_results.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # Guardar cobertura léxica.
    coverage_df.to_csv(
        output_dir / "concept_coverage.csv",
        index=False,
        encoding="utf-8-sig",
    )

    summary = (
        coverage_df
        .groupby(["model_name", "scope"])
        ["concept_coverage_at_5"]
        .mean()
        .reset_index()
    )

    summary.to_csv(
        output_dir / "concept_coverage_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # Guardar nuevo ranking de destinos.
    destination_rankings_df.to_csv(
        output_dir / "destination_ranking.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print("\n" + "=" * 65)
    print("EVALUACIÓN FINALIZADA")
    print("=" * 65)

    print("\nCobertura léxica promedio de conceptos en Top 5:")
    print(
        summary.pivot(
            index="model_name",
            columns="scope",
            values="concept_coverage_at_5",
        ).round(3).to_string()
    )

    print("\nRanking de destinos generado:")
    print(
        f"  Filas: {len(destination_rankings_df):,}"
    )

    print("\nArchivos generados:")
    print(output_dir / "retrieval_results.csv")
    print(output_dir / "concept_coverage.csv")
    print(output_dir / "concept_coverage_summary.csv")
    print(output_dir / "destination_ranking.csv")


if __name__ == "__main__":
    main()
