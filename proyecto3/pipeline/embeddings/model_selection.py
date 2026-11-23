"""Seleccion final del modelo de embeddings mediante matriz ponderada."""

import time
import json
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime, timezone
from pipeline.paths import ARTIFACTS_DIR
from pipeline.embeddings.config import CANDIDATE_MODELS, RESULTS_DIR

# ============================================================
# CONFIGURACION
# ============================================================

EVALUATION_DIR = RESULTS_DIR / "evaluation"
MODELS_DIR = RESULTS_DIR / "models"

CANDIDATES_PATH = EVALUATION_DIR / "relevance_candidates.csv"
OUTPUT_PATH = EVALUATION_DIR / "model_selection_matrix.csv"
SELECTED_MODEL_PATH = ARTIFACTS_DIR / "embedding_model.json"

TOP_K = 5
SEARCH_REPETITIONS = 20

WEIGHTS = {
    "quality": 0.60,
    "generation": 0.15,
    "search": 0.10,
    "memory": 0.10,
    "dimension": 0.05,
}

# ============================================================
# CARGA DE METRICAS DE RECURSOS
# ============================================================

def load_resource_data(model_names):
    """Carga automaticamente las metricas de cada modelo."""

    resource_data = {}

    for model_name in model_names:
        metrics_path = MODELS_DIR / model_name / "metrics.json"

        if not metrics_path.exists():
            raise FileNotFoundError(
                f"No se encontro el archivo de metricas: {metrics_path}"
            )

        with open(metrics_path, "r", encoding="utf-8") as file:
            metrics = json.load(file)

        required_fields = [
            "document_encoding_time_seconds",
            "memory_after_encoding_mb",
            "actual_dimension",
        ]

        missing_fields = [
            field for field in required_fields
            if field not in metrics
        ]

        if missing_fields:
            raise ValueError(
                f"Faltan metricas en {metrics_path}: {missing_fields}"
            )

        resource_data[model_name] = {
            "generation_seconds": float(
                metrics["document_encoding_time_seconds"]
            ),
            "ram_mb": float(
                metrics["memory_after_encoding_mb"]
            ),
            "dimension": int(
                metrics["actual_dimension"]
            ),
        }

    return resource_data


# ============================================================
# NORMALIZACION DE PUNTUACIONES
# ============================================================

def cost_score(values):
    """Convierte una variable de costo a una escala de 1 a 10.
    Menor costo = mayor puntuacion.
    """
    values = np.asarray(values, dtype=float)

    minimum = values.min()
    maximum = values.max()

    if np.isclose(minimum, maximum):
        return np.full(len(values), 10.0)

    return 1 + 9 * (maximum - values) / (maximum - minimum)


# ============================================================
# VALIDACION DE ETIQUETAS
# ============================================================

def validate_labels(candidates):
    if "relevance" not in candidates.columns:
        raise ValueError("No existe la columna relevance.")

    candidates["relevance"] = pd.to_numeric(
        candidates["relevance"],
        errors="coerce",
    )

    invalid = candidates["relevance"].notna() & (
        ~candidates["relevance"].isin([0, 1, 2])
    )

    if invalid.any():
        raise ValueError(
            "Hay etiquetas invalidas. Solo se permiten 0, 1 y 2."
        )

    pending = candidates["relevance"].isna()

    if pending.any():
        print("\nEVALUACION MANUAL INCOMPLETA")
        print("-" * 60)
        print(f"Candidatos totales: {len(candidates)}")
        print(f"Candidatos etiquetados: {(~pending).sum()}")
        print(f"Candidatos pendientes: {pending.sum()}")

        print("\nPendientes por consulta:")
        print(
            candidates[pending]
            .groupby("query_id")
            .size()
            .to_string()
        )

        raise SystemExit(
            "\nCompleta las etiquetas antes de calcular "
            "la seleccion definitiva."
        )

    print("Validacion de etiquetas: correcta.")


# ============================================================
# METRICAS DE RECUPERACION
# ============================================================

def calculate_query_metrics(group, rank_column):
    """Calcula metricas para una consulta y un modelo."""

    retrieved = group[group[rank_column].notna()].copy()

    retrieved = retrieved.sort_values(
        rank_column,
        kind="mergesort",
    )

    top_results = retrieved.head(TOP_K)

    relevance = top_results["relevance"].to_numpy(dtype=float)

    # Precision@5: relevancia binaria (1 o 2 cuentan como relevantes).
    precision = np.sum(relevance >= 1) / TOP_K

    # Recall@5 sobre el conjunto de candidatos juzgados.
    total_relevant = np.sum(group["relevance"].to_numpy() >= 1)

    if total_relevant == 0:
        raise ValueError(
            f"La consulta {group['query_id'].iloc[0]} "
            "no tiene documentos relevantes etiquetados."
        )

    recall = np.sum(relevance >= 1) / total_relevant

    # Reciprocal Rank.
    relevant_positions = np.where(relevance >= 1)[0]

    if len(relevant_positions):
        mrr = 1 / (relevant_positions[0] + 1)
    else:
        mrr = 0.0

    # NDCG@5 con relevancia graduada 0, 1 y 2.
    gains = (2 ** relevance) - 1
    discounts = np.log2(np.arange(2, TOP_K + 2))

    dcg = np.sum(gains / discounts)

    ideal_relevance = np.sort(
        group["relevance"].to_numpy(dtype=float)
    )[::-1][:TOP_K]

    ideal_gains = (2 ** ideal_relevance) - 1
    idcg = np.sum(ideal_gains / discounts)

    ndcg = dcg / idcg if idcg > 0 else 0.0

    return {
        "precision_at_5": precision,
        "recall_at_5": recall,
        "mrr": mrr,
        "ndcg_at_5": ndcg,
    }


def calculate_retrieval_metrics(candidates, model_names):
    results = []

    for model_name in model_names:
        rank_column = f"rank_{model_name}"

        query_results = []

        for query_id, group in candidates.groupby(
            "query_id",
            sort=False,
        ):
            metrics = calculate_query_metrics(
                group,
                rank_column,
            )

            metrics["query_id"] = query_id
            query_results.append(metrics)

        query_df = pd.DataFrame(query_results)

        results.append({
            "model_name": model_name,
            "precision_at_5": query_df["precision_at_5"].mean(),
            "recall_at_5": query_df["recall_at_5"].mean(),
            "mrr": query_df["mrr"].mean(),
            "ndcg_at_5": query_df["ndcg_at_5"].mean(),
        })

    return pd.DataFrame(results)


# ============================================================
# TIEMPO DE BUSQUEDA
# ============================================================

def benchmark_search(model_name):
    model_dir = MODELS_DIR / model_name

    documents = np.load(
        model_dir / "document_embeddings_ml04.npy"
    )

    queries = np.load(
        model_dir / "query_embeddings_ml04.npy"
    )

    if documents.shape[1] != queries.shape[1]:
        raise ValueError(
            f"Dimensiones incompatibles en {model_name}."
        )

    def search_all_queries():
        for query_embedding in queries:
            similarities = documents @ query_embedding

            indices = np.argpartition(
                similarities,
                -TOP_K,
            )[-TOP_K:]

            indices = indices[
                np.argsort(-similarities[indices])
            ]

    # Calentamiento.
    search_all_queries()

    times = []

    for _ in range(SEARCH_REPETITIONS):
        start = time.perf_counter()
        search_all_queries()
        elapsed = time.perf_counter() - start

        times.append(elapsed)

    average_seconds = np.mean(times)

    return (
        average_seconds / len(queries) * 1000
    )


# ============================================================
# MATRIZ DE SELECCION
# ============================================================

def build_selection_matrix(candidates, model_names):

    retrieval = calculate_retrieval_metrics(
        candidates,
        model_names,
    )

    retrieval["quality_raw"] = retrieval[
        [
            "precision_at_5",
            "recall_at_5",
            "mrr",
            "ndcg_at_5",
        ]
    ].mean(axis=1)

    retrieval["quality_score"] = (
        retrieval["quality_raw"] * 10
    )

    search_times = []

    for model_name in model_names:
        print(f"Midiendo busqueda: {model_name}")

        search_times.append({
            "model_name": model_name,
            "search_ms_per_query": benchmark_search(model_name),
        })

    search_df = pd.DataFrame(search_times)

    matrix = retrieval.merge(
        search_df,
        on="model_name",
    )

    resource_data = load_resource_data(model_names)

    matrix["generation_seconds"] = matrix["model_name"].map(
        lambda name: resource_data[name]["generation_seconds"]
    )

    matrix["ram_mb"] = matrix["model_name"].map(
        lambda name: resource_data[name]["ram_mb"]
    )

    matrix["dimension"] = matrix["model_name"].map(
        lambda name: resource_data[name]["dimension"]
    )

    # Puntuaciones de eficiencia: menor costo es mejor.
    matrix["generation_score"] = cost_score(
        matrix["generation_seconds"]
    )

    matrix["search_score"] = cost_score(
        matrix["search_ms_per_query"]
    )

    matrix["memory_score"] = cost_score(
        matrix["ram_mb"]
    )

    matrix["dimension_score"] = cost_score(
        matrix["dimension"]
    )

    # Contribuciones ponderadas.
    matrix["quality_weighted"] = (
        matrix["quality_score"] * WEIGHTS["quality"]
    )

    matrix["generation_weighted"] = (
        matrix["generation_score"] * WEIGHTS["generation"]
    )

    matrix["search_weighted"] = (
        matrix["search_score"] * WEIGHTS["search"]
    )

    matrix["memory_weighted"] = (
        matrix["memory_score"] * WEIGHTS["memory"]
    )

    matrix["dimension_weighted"] = (
        matrix["dimension_score"] * WEIGHTS["dimension"]
    )

    weighted_columns = [
        "quality_weighted",
        "generation_weighted",
        "search_weighted",
        "memory_weighted",
        "dimension_weighted",
    ]

    matrix["final_score"] = matrix[weighted_columns].sum(axis=1)

    matrix = matrix.sort_values(
        "final_score",
        ascending=False,
    ).reset_index(drop=True)

    matrix.insert(
        0,
        "position",
        np.arange(1, len(matrix) + 1),
    )

    return matrix


# ============================================================
# PERSISTENCIA DEL MODELO SELECCIONADO
# ============================================================

def save_selected_model(winner):
    """
    Guarda la configuración del modelo ganador de ML-01.

    Esta información será consumida posteriormente por ML-02.
    """

    model_name = str(winner["model_name"])

    # Recuperar la configuración original del modelo.
    model_config = next(
        (
            model
            for model in CANDIDATE_MODELS
            if model.name == model_name
        ),
        None,
    )

    if model_config is None:
        raise ValueError(
            f"No se encontró la configuración del modelo: {model_name}"
        )

    selected_model = {
        "model_name": model_config.name,
        "model_id": model_config.model_id,
        "dimension": int(model_config.expected_dimension),
        "normalized": True,
        "metric": "cosine",
        "query_prefix": model_config.query_prefix,
        "document_prefix": model_config.document_prefix,
        "final_score": float(winner["final_score"]),
        "selected_at": datetime.now(timezone.utc).isoformat(),
    }

    SELECTED_MODEL_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Escritura temporal para evitar dejar un JSON incompleto.
    temporary_path = SELECTED_MODEL_PATH.with_suffix(".tmp")

    with temporary_path.open("w", encoding="utf-8") as file:
        json.dump(
            selected_model,
            file,
            ensure_ascii=False,
            indent=4,
        )

    temporary_path.replace(SELECTED_MODEL_PATH)

    print("\nConfiguración del modelo ganador guardada en:")
    print(SELECTED_MODEL_PATH)

    return selected_model


# ============================================================
# EJECUCION
# ============================================================

def main():

    print("=" * 75)
    print("SELECCION FINAL DEL MODELO DE EMBEDDINGS - ML-01")
    print("=" * 75)

    candidates = pd.read_csv(CANDIDATES_PATH)

    model_names = [
        model.name for model in CANDIDATE_MODELS
    ]

    validate_labels(candidates)

    print("\nConsultas:", candidates["query_id"].nunique())
    print("Candidatos:", len(candidates))
    print("Modelos:", len(model_names))

    matrix = build_selection_matrix(
        candidates,
        model_names,
    )

    # Columnas para el resultado final.
    display_columns = [
        "position",
        "model_name",
        "precision_at_5",
        "recall_at_5",
        "mrr",
        "ndcg_at_5",
        "quality_score",
        "generation_score",
        "search_score",
        "memory_score",
        "dimension_score",
        "quality_weighted",
        "generation_weighted",
        "search_weighted",
        "memory_weighted",
        "dimension_weighted",
        "final_score",
    ]

    print("\n" + "=" * 75)
    print("MATRIZ DE DECISION PONDERADA")
    print("=" * 75)

    print(
        matrix[display_columns].to_string(
            index=False,
            formatters={
                column: "{:.4f}".format
                for column in display_columns
                if column not in ["position", "model_name"]
            },
        )
    )

    print("\n" + "=" * 75)
    print("DATOS DE RENDIMIENTO Y RECURSOS")
    print("=" * 75)

    resource_columns = [
        "model_name",
        "generation_seconds",
        "search_ms_per_query",
        "ram_mb",
        "dimension",
    ]

    print(
        matrix[resource_columns].to_string(
            index=False,
            formatters={
                "generation_seconds": "{:.3f}".format,
                "search_ms_per_query": "{:.4f}".format,
                "ram_mb": "{:.2f}".format,
            },
        )
    )

    winner = matrix.iloc[0]

    print("\n" + "=" * 75)
    print("MODELO SELECCIONADO")
    print("=" * 75)

    print(f"Modelo: {winner['model_name']}")
    print(f"Puntuacion final: {winner['final_score']:.4f} / 10")

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    matrix.to_csv(
        OUTPUT_PATH,
        index=False,
        encoding="utf-8-sig",
    )

    print(f"\nMatriz guardada en:\n{OUTPUT_PATH}")

    # --------------------------------------------------------
    # 7. GUARDAR CONFIGURACION DEL MODELO GANADOR
    # --------------------------------------------------------

    selected_model = save_selected_model(winner)

    print("\n" + "=" * 75)
    print("CONFIGURACION DISPONIBLE PARA ML-02")
    print("=" * 75)

    print(
        json.dumps(
            selected_model,
            ensure_ascii=False,
            indent=4,
        )
    )

    return selected_model


if __name__ == "__main__":
    main()


#(uni) ruve1@RUVELAPTOP:/mnt/c/Users/ruve1/Desktop/Abi/Universidad/7mo_semestre/Grandes_Volumenes_Datos/proyecto3$ python -m pipeline.embeddings.model_selection
#===========================================================================
#SELECCION FINAL DEL MODELO DE EMBEDDINGS - ML-01
#===========================================================================
#Validacion de etiquetas: correcta.

#Consultas: 18
#Candidatos: 578
#Modelos: 4
#Midiendo busqueda: minilm_multilingual
#Midiendo busqueda: multilingual_e5_small
#Midiendo busqueda: multilingual_e5_base
#Midiendo busqueda: bge_m3

#===========================================================================
#MATRIZ DE DECISION PONDERADA
#===========================================================================
# position            model_name precision_at_5 recall_at_5    mrr ndcg_at_5 quality_score generation_score search_score memory_score dimension_score quality_weighted generation_weighted search_weighted memory_weighted dimension_weighted final_score
#        1   minilm_multilingual         0.8889      0.1627 0.9556    0.7886        6.9895          10.0000      10.0000      10.0000         10.0000           4.1937              1.5000          1.0000          1.0000             0.5000      8.1937
#        2 multilingual_e5_small         0.9000      0.1665 0.9722    0.8163        7.1374           9.9922       8.6322       8.0277         10.0000           4.2825              1.4988          0.8632          0.8028             0.5000      7.9473
#        3  multilingual_e5_base         0.8111      0.1498 0.9074    0.7013        6.4239           7.4847       7.2916       6.7115          4.6000           3.8544              1.1227          0.7292          0.6712             0.2300      6.6074
#        4                bge_m3         0.9667      0.1790 1.0000    0.9171        7.6570           1.0000       1.0000       1.0000          1.0000           4.5942              0.1500          0.1000          0.1０００             ０.０５００      4.９９４２

#===========================================================================
#DATOS DE RENDIMIENTO Y RECURSOS
#===========================================================================
#           model_name generation_seconds search_ms_per_query  ram_mb  dimension
#  minilm_multilingual            284.303              2.6420 1718.55        384
#multilingual_e5_small            286.326              2.8430 2347.79        384
# multilingual_e5_base            936.560              3.0400 2767.72        768
#               bge_m3           2618.164              3.9644 4589.94       1024

#===========================================================================
#MODELO SELECCIONADO
#===========================================================================
#Modelo: minilm_multilingual
#Puntuacion final: 8.1937 / 10

#Matriz guardada en:
#/mnt/c/Users/ruve1/Desktop/Abi/Universidad/7mo_semestre/Grandes_Volumenes_Datos/proyecto3/experiments/embeddings/results/evaluation/model_selection_matrix.csv
