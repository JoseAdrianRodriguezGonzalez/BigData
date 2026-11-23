"""Genera candidatos para la evaluación manual de relevancia de ML-01."""

import numpy as np
import pandas as pd

from pipeline.embeddings.config import (
    CANDIDATE_MODELS,
    RESULTS_DIR,
)
from pipeline.embeddings.queries_ml04 import get_queries


CORPUS_PATH = RESULTS_DIR / "corpus" / "corpus_documents.parquet"
MODELS_DIR = RESULTS_DIR / "models"
OUTPUT_DIR = RESULTS_DIR / "evaluation"
OUTPUT_PATH = OUTPUT_DIR / "relevance_candidates_ml04.csv"

TOP_K = 10


def main():
    print("=" * 65)
    print("GENERACIÓN DE CANDIDATOS PARA EVALUACIÓN MANUAL")
    print("=" * 65)

    # Cargar corpus y consultas.
    corpus = pd.read_parquet(CORPUS_PATH)
    queries = get_queries()

    if corpus["document_id"].duplicated().any():
        raise ValueError("El corpus contiene document_id duplicados.")

    print(f"\nDocumentos del corpus: {len(corpus)}")
    print(f"Consultas: {len(queries)}")
    print(f"Modelos: {len(CANDIDATE_MODELS)}")
    print(f"Top-K: {TOP_K}")

    candidates = {}

    # Evaluar cada modelo utilizando sus embeddings existentes.
    for model_config in CANDIDATE_MODELS:
        model_name = model_config.name
        model_dir = MODELS_DIR / model_name

        print(f"\nProcesando: {model_name}")

        document_embeddings = np.load(
            model_dir / "document_embeddings_ml04.npy"
        )

        query_embeddings = np.load(
            model_dir / "query_embeddings_ml04.npy"
        )

        metadata = pd.read_parquet(
            model_dir / "document_metadata_ml04.parquet"
        )

        # Comprobar dimensiones y alineación.
        if document_embeddings.shape[0] != len(corpus):
            raise ValueError(
                f"{model_name}: cantidad de embeddings incorrecta."
            )

        if query_embeddings.shape[0] != len(queries):
            raise ValueError(
                f"{model_name}: cantidad de consultas incorrecta."
            )

        if len(metadata) != len(corpus):
            raise ValueError(
                f"{model_name}: cantidad de metadatos incorrecta."
            )

        if not np.array_equal(
            metadata["document_id"].to_numpy(),
            corpus["document_id"].to_numpy(),
        ):
            raise ValueError(
                f"{model_name}: los metadatos no están alineados "
                "con el corpus."
            )

        if not np.isfinite(document_embeddings).all():
            raise ValueError(
                f"{model_name}: embeddings de documentos no finitos."
            )

        if not np.isfinite(query_embeddings).all():
            raise ValueError(
                f"{model_name}: embeddings de consultas no finitos."
            )

        model_count = 0

        for query_index, query in enumerate(queries):
            query_embedding = query_embeddings[query_index]

            # Los embeddings están normalizados: producto punto = coseno.
            similarities = document_embeddings @ query_embedding

            # Recuperar los primeros TOP_K documentos.
            indices = np.argsort(
                -similarities,
                kind="mergesort",
            )[:TOP_K]

            for rank, index in enumerate(indices, start=1):
                document_id = str(metadata.iloc[index]["document_id"])
                key = (query["query_id"], document_id)

                if key not in candidates:
                    row = {
                        "query_id": query["query_id"],
                        "query": query["query"],
                        "intent": query["intent"],
                        "document_id": document_id,
                    }

                    # Metadatos descriptivos del documento.
                    for column in [
                        "document_type",
                        "destination_id",
                        "town_id",
                        "town_name",
                        "region",
                        "feature_id",
                        "feature_category",
                        "feature_value",
                        "support_status",
                        "assertion",
                        "source_language",
                    ]:
                        row[column] = metadata.iloc[index][column]

                    row["text"] = corpus.iloc[index]["text"]

                    # Espacios para la revisión manual.
                    row["relevance"] = ""
                    row["review_notes"] = ""

                    candidates[key] = row

                candidates[key][f"rank_{model_name}"] = rank
                candidates[key][f"similarity_{model_name}"] = float(
                    similarities[index]
                )

                model_count += 1

        print(
            f"  Resultados recuperados: {model_count}"
        )

    # Construir tabla consolidada.
    results = list(candidates.values())
    candidates_df = pd.DataFrame(results)

    model_names = [
        model.name for model in CANDIDATE_MODELS
    ]

    rank_columns = [
        f"rank_{name}" for name in model_names
    ]

    similarity_columns = [
        f"similarity_{name}" for name in model_names
    ]

    # Registrar qué modelos recuperaron cada documento.
    candidates_df["models_retrieved"] = candidates_df.apply(
        lambda row: ", ".join(
            name
            for name in model_names
            if pd.notna(row.get(f"rank_{name}"))
        ),
        axis=1,
    )

    candidates_df["n_models_retrieved"] = (
        candidates_df["models_retrieved"]
        .str.split(", ")
        .str.len()
    )

    # Mejor posición obtenida entre los modelos.
    candidates_df["best_rank"] = (
        candidates_df[rank_columns].min(axis=1)
    )

    # Ordenar por consulta y mejor posición.
    query_order = {
        query["query_id"]: index
        for index, query in enumerate(queries)
    }

    candidates_df["_query_order"] = (
        candidates_df["query_id"].map(query_order)
    )

    candidates_df = candidates_df.sort_values(
        ["_query_order", "best_rank", "document_id"],
        kind="mergesort",
    ).drop(columns="_query_order")

    # Organizar columnas para facilitar la revisión.
    base_columns = [
        "query_id",
        "query",
        "intent",
        "document_id",
        "document_type",
        "destination_id",
        "town_id",
        "town_name",
        "region",
        "feature_id",
        "feature_category",
        "feature_value",
        "support_status",
        "assertion",
        "source_language",
        "text",
    ]

    review_columns = [
        "relevance",
        "review_notes",
    ]

    summary_columns = [
        "models_retrieved",
        "n_models_retrieved",
        "best_rank",
    ]

    final_columns = (
        base_columns
        + rank_columns
        + similarity_columns
        + summary_columns
        + review_columns
    )

    candidates_df = candidates_df[final_columns]

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    candidates_df.to_csv(
        OUTPUT_PATH,
        index=False,
        encoding="utf-8-sig",
    )

    print("\n" + "=" * 65)
    print("GENERACIÓN COMPLETADA")
    print("=" * 65)
    print(f"Documentos candidatos únicos por consulta: {len(candidates_df)}")
    print(
        "Promedio de candidatos por consulta: "
        f"{len(candidates_df) / len(queries):.1f}"
    )
    print(
        "Documentos recuperados por los cuatro modelos: "
        f"{(candidates_df['n_models_retrieved'] == 4).sum()}"
    )
    print(
        "Documentos recuperados por al menos dos modelos: "
        f"{(candidates_df['n_models_retrieved'] >= 2).sum()}"
    )
    print(f"\nArchivo generado:\n{OUTPUT_PATH}")


if __name__ == "__main__":
    main()
