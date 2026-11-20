"""Genera y compara embeddings de los modelos candidatos de ML-01."""

import json
import time
import warnings

import numpy as np
import pandas as pd
import psutil
import torch

from sentence_transformers import SentenceTransformer

from pipeline.embeddings.config import (
    CANDIDATE_MODELS,
    BATCH_SIZE,
    NORMALIZE_EMBEDDINGS,
    RESULTS_DIR,
)
from pipeline.embeddings.queries_ml04 import get_queries


CORPUS_PATH = RESULTS_DIR / "corpus" / "corpus_documents.parquet"
OUTPUT_DIR = RESULTS_DIR / "models"

PROCESS = psutil.Process()


def get_memory_mb():
    """Obtiene el consumo actual de RAM del proceso en MB."""
    return PROCESS.memory_info().rss / (1024 ** 2)


def get_device():
    """Selecciona el dispositivo disponible."""
    if torch.cuda.is_available():
        return "cuda"

    return "cpu"


def prepare_queries(model_config, queries):
    """Aplica los prefijos correspondientes a las consultas."""

    return [
        model_config.query_prefix + item["query"]
        for item in queries
    ]


def prepare_documents(model_config, documents):
    """Aplica los prefijos correspondientes a los documentos."""

    return [
        model_config.document_prefix + text
        for text in documents
    ]


def encode_texts(model, texts, description):
    """Genera embeddings y mide el tiempo de procesamiento."""

    start = time.perf_counter()

    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=NORMALIZE_EMBEDDINGS,
    )

    elapsed = time.perf_counter() - start

    return embeddings, elapsed


def compare_model(model_config, corpus, queries, device):
    """Carga un modelo y genera los embeddings de documentos y consultas."""

    print("\n" + "=" * 65)
    print(f"MODELO: {model_config.name}")
    print(f"ID: {model_config.model_id}")
    print("=" * 65)

    memory_before = get_memory_mb()

    # 1. Cargar modelo
    print("\nCargando modelo...")

    load_start = time.perf_counter()

    model = SentenceTransformer(
        model_config.model_id,
        device=device,
    )

    load_time = time.perf_counter() - load_start

    memory_after_load = get_memory_mb()

    # 2. Obtener dimensión real
    dimension = model.get_sentence_embedding_dimension()

    print(f"Dimensión real: {dimension}")
    print(f"Dimensión esperada: {model_config.expected_dimension}")

    if dimension != model_config.expected_dimension:
        warnings.warn(
            f"La dimensión real de {model_config.name} "
            f"no coincide con la esperada."
        )

    # 3. Preparar documentos y consultas
    document_texts = prepare_documents(
        model_config,
        corpus["text"].tolist(),
    )

    query_texts = prepare_queries(
        model_config,
        queries,
    )

    # 4. Generar embeddings de documentos
    print("\nGenerando embeddings de documentos...")

    document_embeddings, document_time = encode_texts(
        model,
        document_texts,
        "Documentos",
    )

    # 5. Generar embeddings de consultas
    print("\nGenerando embeddings de consultas...")

    query_embeddings, query_time = encode_texts(
        model,
        query_texts,
        "Consultas",
    )

    # 6. Validar resultados
    if document_embeddings.shape != (
        len(corpus),
        dimension,
    ):
        raise ValueError(
            f"Dimensiones incorrectas para documentos: "
            f"{document_embeddings.shape}"
        )

    if query_embeddings.shape != (
        len(queries),
        dimension,
    ):
        raise ValueError(
            f"Dimensiones incorrectas para consultas: "
            f"{query_embeddings.shape}"
        )

    if not np.isfinite(document_embeddings).all():
        raise ValueError(
            "Se encontraron valores NaN o infinitos en documentos."
        )

    if not np.isfinite(query_embeddings).all():
        raise ValueError(
            "Se encontraron valores NaN o infinitos en consultas."
        )

    # 7. Guardar embeddings
    model_dir = OUTPUT_DIR / model_config.name
    model_dir.mkdir(parents=True, exist_ok=True)

    np.save(
        model_dir / "document_embeddings_ml04.npy",
        document_embeddings,
    )

    np.save(
        model_dir / "query_embeddings_ml04.npy",
        query_embeddings,
    )

    # Guardar metadatos para conservar el orden de los vectores
    corpus.drop(columns=["text"]).to_parquet(
        model_dir / "document_metadata_ml04.parquet",
        index=False,
    )

    pd.DataFrame(queries).to_json(
        model_dir / "query_metadata_ml04.json",
        orient="records",
        force_ascii=False,
        indent=2,
    )

    # 8. Calcular métricas
    memory_after = get_memory_mb()

    total_documents = len(document_texts)

    documents_per_second = (
        total_documents / document_time
        if document_time > 0 else 0
    )

    metrics = {
        "model_name": model_config.name,
        "model_id": model_config.model_id,
        "device": device,
        "expected_dimension": model_config.expected_dimension,
        "actual_dimension": dimension,
        "number_of_documents": total_documents,
        "number_of_queries": len(queries),
        "batch_size": BATCH_SIZE,
        "normalized_embeddings": NORMALIZE_EMBEDDINGS,
        "model_load_time_seconds": round(load_time, 3),
        "document_encoding_time_seconds": round(
            document_time, 3
        ),
        "query_encoding_time_seconds": round(
            query_time, 3
        ),
        "documents_per_second": round(
            documents_per_second, 3
        ),
        "memory_before_mb": round(memory_before, 2),
        "memory_after_load_mb": round(memory_after_load, 2),
        "memory_after_encoding_mb": round(memory_after, 2),
        "embedding_dtype": str(document_embeddings.dtype),
        "document_embedding_shape": list(
            document_embeddings.shape
        ),
        "query_embedding_shape": list(
            query_embeddings.shape
        ),
    }

    with open(
        model_dir / "metrics.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            metrics,
            file,
            ensure_ascii=False,
            indent=4,
        )

    print("\nRESULTADOS:")
    print(f"Tiempo de carga:       {load_time:.2f} segundos")
    print(f"Tiempo documentos:     {document_time:.2f} segundos")
    print(f"Tiempo consultas:      {query_time:.2f} segundos")
    print(f"Documentos por segundo: {documents_per_second:.2f}")
    print(f"RAM después de carga:  {memory_after_load:.2f} MB")
    print(f"RAM después de encode: {memory_after:.2f} MB")
    print(f"Embeddings documentos: {document_embeddings.shape}")
    print(f"Embeddings consultas:  {query_embeddings.shape}")

    # Liberar el modelo antes de cargar el siguiente
    del model
    del document_embeddings
    del query_embeddings

    if device == "cuda":
        torch.cuda.empty_cache()

    return metrics


def main():
    if not CORPUS_PATH.is_file():
        raise FileNotFoundError(
            f"No se encontró el corpus: {CORPUS_PATH}\n"
            "Ejecuta primero prepare_corpus.py."
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    corpus = pd.read_parquet(CORPUS_PATH)
    queries = get_queries()

    device = get_device()

    print("=" * 65)
    print("EXPERIMENTO ML-01: COMPARACIÓN DE MODELOS")
    print("=" * 65)

    print(f"Documentos: {len(corpus):,}")
    print(f"Consultas: {len(queries)}")
    print(f"Modelos: {len(CANDIDATE_MODELS)}")
    print(f"Dispositivo: {device}")
    print(f"Batch size: {BATCH_SIZE}")

    results = []

    for model_config in CANDIDATE_MODELS:
        metrics = compare_model(
            model_config,
            corpus,
            queries,
            device,
        )

        results.append(metrics)

    # Consolidar resultados
    results_df = pd.DataFrame(results)

    results_df.to_csv(
        OUTPUT_DIR / "comparison_results.csv",
        index=False,
        encoding="utf-8-sig",
    )

    with open(
        OUTPUT_DIR / "comparison_results.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            results,
            file,
            ensure_ascii=False,
            indent=4,
        )

    print("\n" + "=" * 65)
    print("COMPARACIÓN FINALIZADA")
    print("=" * 65)

    columns = [
        "model_name",
        "actual_dimension",
        "document_encoding_time_seconds",
        "query_encoding_time_seconds",
        "documents_per_second",
    ]

    print(results_df[columns].to_string(index=False))

    print(f"\nResultados guardados en: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()