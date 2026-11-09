""" Recuperación semántica y evaluación de consultas.
    Carga los embeddings existentes de ML-02. No genera
    embeddings ni modifica/carga datos en MongoDB """

import argparse
import csv
import json
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pipeline.paths import ARTIFACTS_DIR
from pipeline.retrieval import SemanticRetriever


# ============================================================
# CONFIGURACIÓN
# ============================================================

OUTPUT_DIR = ARTIFACTS_DIR / "ml03"

# Ejemplos de consultas predeterminadas para evaluación
DEFAULT_QUERIES = [
    "Busco un destino tranquilo con atractivos naturales",
    "Quiero conocer la gastronomía típica y probar comida local",
    "Me interesan los pueblos con arquitectura colonial e historia",
    "Busco actividades al aire libre y contacto con la naturaleza",
    "Necesito un destino con buena accesibilidad y servicios cómodos",
]

DEFAULT_MODE = "per_destination"
DEFAULT_K_DESTINATIONS = 5
DEFAULT_K_FEATURES = 3
DEFAULT_K_EVIDENCE = 3


# ============================================================
# ARGUMENTOS
# ============================================================

def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Ejecuta el flujo de recuperación semántica ML-03."
    )
    parser.add_argument(
        "--mode",
        choices=["per_destination", "global"],
        default=DEFAULT_MODE,
        help="Modo de recuperación. Por defecto: per_destination.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Dispositivo para el codificador, por ejemplo cpu o cuda.",
    )
    parser.add_argument(
        "--k-destinations",
        type=int,
        default=DEFAULT_K_DESTINATIONS,
        help=f"Destinos por consulta. Predeterminado: {DEFAULT_K_DESTINATIONS}.",
    )
    parser.add_argument(
        "--k-features",
        type=int,
        default=DEFAULT_K_FEATURES,
        help=f"Características por destino. Predeterminado: {DEFAULT_K_FEATURES}.",
    )
    parser.add_argument(
        "--k-evidence",
        type=int,
        default=DEFAULT_K_EVIDENCE,
        help=f"Evidencias por característica. Predeterminado: {DEFAULT_K_EVIDENCE}.",
    )
    parser.add_argument(
        "--query",
        action="append",
        dest="queries",
        default=None,
        help=(
            "Consulta personalizada. Puede repetirse. "
            "Si se proporciona, sustituye las consultas predeterminadas."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_DIR,
        help=f"Directorio de salida. Predeterminado: {OUTPUT_DIR}.",
    )
    return parser.parse_args()


def validate_arguments(args):
    for name, value in (
        ("k_destinations", args.k_destinations),
        ("k_features", args.k_features),
        ("k_evidence", args.k_evidence),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} debe ser un entero positivo.")

    if args.queries is not None:
        args.queries = [
            query.strip()
            for query in args.queries
            if query and query.strip()
        ]
        if not args.queries:
            raise ValueError(
                "Se proporcionó --query, pero ninguna consulta contiene texto."
            )
    else:
        args.queries = DEFAULT_QUERIES.copy()


# ============================================================
# UTILIDADES
# ============================================================

def execute_step(step_name, function):
    """Ejecuta una etapa y mide su duración."""
    print("\n" + "-" * 75)
    print(step_name)
    print("-" * 75)

    start = time.perf_counter()
    result = function()
    elapsed = time.perf_counter() - start

    print(f"\nEtapa completada en {elapsed:.2f} segundos.")
    return result, elapsed


def save_json(path: Path, data: Any):
    """Guarda un objeto como JSON UTF-8."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )


def get_search_kwargs(args):
    """Construye los parámetros de recuperación."""
    return {
        "k_destinations": args.k_destinations,
        "k_features": args.k_features,
        "k_evidence": args.k_evidence,
        "include_reviews": False,
    }


# ============================================================
# VALIDACIÓN DE RESULTADOS
# ============================================================

def validate_response(response: dict[str, Any], mode: str) -> dict[str, Any]:
    """
    Valida la estructura y las asociaciones jerárquicas.

    En per_destination:
      destino -> características -> evidencias.
    """
    errors = []
    results = response.get("results")

    if not isinstance(results, dict):
        return {
            "valid": False,
            "errors": ["La propiedad 'results' no es un objeto."],
            "n_destinations": 0,
            "n_features": 0,
            "n_evidence": 0,
            "invalid_associations": 0,
        }

    destinations = results.get("destinations", [])
    if not isinstance(destinations, list):
        return {
            "valid": False,
            "errors": ["'results.destinations' no es una lista."],
            "n_destinations": 0,
            "n_features": 0,
            "n_evidence": 0,
            "invalid_associations": 0,
        }

    n_features = 0
    n_evidence = 0
    invalid_associations = 0

    if mode == "per_destination":
        for destination_block in destinations:
            if not isinstance(destination_block, dict):
                errors.append("Se encontró un bloque de destino inválido.")
                continue

            destination = destination_block.get("destination")
            features = destination_block.get("features", [])

            if not isinstance(destination, dict):
                errors.append("Un bloque no contiene un objeto 'destination'.")
                continue
            if not isinstance(features, list):
                errors.append("La propiedad 'features' no es una lista.")
                continue

            destination_metadata = destination.get("metadata") or {}
            destination_id = destination_metadata.get("destination_id")

            for feature in features:
                n_features += 1
                if not isinstance(feature, dict):
                    errors.append("Se encontró una característica inválida.")
                    invalid_associations += 1
                    continue

                if feature.get("entity_type") != "feature":
                    errors.append(
                        "Un elemento de características tiene entity_type incorrecto."
                    )

                feature_metadata = feature.get("metadata") or {}
                feature_destination_id = feature_metadata.get("destination_id")
                feature_id = feature_metadata.get("feature_id")

                if (
                    destination_id is not None
                    and feature_destination_id is not None
                    and str(destination_id) != str(feature_destination_id)
                ):
                    errors.append(
                        "Una característica está asociada a un destino distinto."
                    )
                    invalid_associations += 1

                evidence_list = feature.get("evidence", [])
                if not isinstance(evidence_list, list):
                    errors.append("La propiedad 'evidence' no es una lista.")
                    continue

                for evidence in evidence_list:
                    n_evidence += 1
                    if not isinstance(evidence, dict):
                        errors.append("Se encontró una evidencia inválida.")
                        invalid_associations += 1
                        continue

                    if evidence.get("entity_type") != "evidence":
                        errors.append("Una evidencia tiene entity_type incorrecto.")

                    evidence_metadata = evidence.get("metadata") or {}
                    evidence_destination_id = evidence_metadata.get("destination_id")
                    evidence_feature_id = evidence_metadata.get("feature_id")

                    if (
                        destination_id is not None
                        and evidence_destination_id is not None
                        and str(destination_id) != str(evidence_destination_id)
                    ):
                        errors.append(
                            "Una evidencia está asociada a un destino distinto."
                        )
                        invalid_associations += 1

                    if (
                        feature_id is not None
                        and evidence_feature_id is not None
                        and str(feature_id) != str(evidence_feature_id)
                    ):
                        errors.append(
                            "Una evidencia está asociada a una característica distinta."
                        )
                        invalid_associations += 1
    else:
        features = results.get("features", [])
        evidence = results.get("evidence", [])
        if not isinstance(features, list):
            errors.append("'results.features' no es una lista.")
            features = []
        if not isinstance(evidence, list):
            errors.append("'results.evidence' no es una lista.")
            evidence = []
        n_features = len(features)
        n_evidence = len(evidence)

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "n_destinations": len(destinations),
        "n_features": n_features,
        "n_evidence": n_evidence,
        "invalid_associations": invalid_associations,
    }


# ============================================================
# EVALUACIÓN
# ============================================================

def build_evaluation_row(
    query: str,
    response: dict[str, Any],
    validation: dict[str, Any],
) -> dict[str, Any]:
    """Extrae métricas de una consulta."""
    timing = response.get("retrieval", {}).get("timing_ms", {})
    return {
        "query": query,
        "mode": response.get("retrieval", {}).get("mode", ""),
        "total_ms": float(timing.get("total", 0.0)),
        "encoding_ms": float(timing.get("encoding", 0.0)),
        "destination_ranking_ms": float(
            timing.get("destination_ranking", 0.0)
        ),
        "per_destination_retrieval_ms": float(
            timing.get("per_destination_retrieval", 0.0)
        ),
        "n_destinations": validation["n_destinations"],
        "n_features": validation["n_features"],
        "n_evidence": validation["n_evidence"],
        "valid": validation["valid"],
        "invalid_associations": validation["invalid_associations"],
    }


def build_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Calcula estadísticas globales de la ejecución."""
    if not rows:
        return {
            "n_queries": 0,
            "valid_queries": 0,
            "invalid_queries": 0,
            "mean_total_ms": 0.0,
            "median_total_ms": 0.0,
            "min_total_ms": 0.0,
            "max_total_ms": 0.0,
            "total_destinations": 0,
            "total_features": 0,
            "total_evidence": 0,
            "invalid_associations": 0,
        }

    times = [row["total_ms"] for row in rows]
    return {
        "n_queries": len(rows),
        "valid_queries": sum(bool(row["valid"]) for row in rows),
        "invalid_queries": sum(not row["valid"] for row in rows),
        "mean_total_ms": round(statistics.mean(times), 3),
        "median_total_ms": round(statistics.median(times), 3),
        "min_total_ms": round(min(times), 3),
        "max_total_ms": round(max(times), 3),
        "total_destinations": sum(row["n_destinations"] for row in rows),
        "total_features": sum(row["n_features"] for row in rows),
        "total_evidence": sum(row["n_evidence"] for row in rows),
        "invalid_associations": sum(
            row["invalid_associations"] for row in rows
        ),
    }


def save_metrics_csv(path: Path, rows: list[dict[str, Any]]):
    """Guarda las métricas por consulta en CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return

    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


# ============================================================
# EJECUCIÓN COMPLETA DE ML-03
# ============================================================

def run_ml03(args) -> bool:
    """
    Ejecuta ML-03:
    1. Carga y validación de artefactos.
    2. Inicialización del recuperador semántico.
    3. Ejecución de consultas.
    4. Validación de resultados y asociaciones.
    5. Generación de métricas y archivos de salida.
    """
    print("\n" + "=" * 75)
    print("INICIO DEL FLUJO DE RECUPERACIÓN SEMÁNTICA ML-03")
    print("=" * 75)

    retriever, load_elapsed = execute_step(
        "ML-03 / 1. CARGA Y VALIDACIÓN DE ARTEFACTOS",
        lambda: SemanticRetriever.from_artifacts(device=args.device),
    )

    print(f"Modelo seleccionado: {retriever.encoder.config['model_name']}")
    print(f"Dimensión: {retriever.encoder.dimension}")
    print(f"Métrica: {retriever.encoder.config['metric']}")

    print("\n" + "=" * 75)
    print("ML-03 / 2. EJECUCIÓN DE CONSULTAS")
    print("=" * 75)

    kwargs = get_search_kwargs(args)
    all_results = []
    metric_rows = []
    all_valid = True
    query_start = time.perf_counter()

    for index, query in enumerate(args.queries, start=1):
        print("\n" + "-" * 75)
        print(f"CONSULTA {index}/{len(args.queries)}")
        print("-" * 75)
        print(query)

        response = retriever.search(
            query,
            mode=args.mode,
            **kwargs,
        )
        validation = validate_response(response, args.mode)
        row = build_evaluation_row(query, response, validation)

        all_results.append({
            "response": response,
            "validation": validation,
        })
        metric_rows.append(row)

        print(
            f"Destinos: {validation['n_destinations']} | "
            f"Características: {validation['n_features']} | "
            f"Evidencias: {validation['n_evidence']}"
        )
        print(
            f"Tiempo: {row['total_ms']:.3f} ms | "
            f"Validación: {'CORRECTA' if validation['valid'] else 'ERROR'}"
        )

        if not validation["valid"]:
            all_valid = False
            for error in validation["errors"]:
                print(f"  - {error}")

    query_elapsed = time.perf_counter() - query_start
    summary = build_summary(metric_rows)

    execution_metadata = {
            "created_at": datetime.now(timezone.utc).isoformat(),
            "mode": args.mode,
            "model": retriever.encoder.config["model_name"],
            "metric": retriever.encoder.config["metric"],
            "dimension": retriever.encoder.dimension,
            "device": retriever.encoder.device,
            "top_k": {
                "destinations": args.k_destinations,
                "features_per_destination": args.k_features,
                "evidence_per_feature": args.k_evidence,
            },
            "include_reviews": False,
            "n_queries": len(args.queries),
            "artifact_loading_seconds": round(load_elapsed, 3),
            "queries_execution_seconds": round(query_elapsed, 3),
        }

    results_document = {
        "execution": execution_metadata,
        "summary": summary,
        "queries": all_results,
    }
    summary_document = {
        "execution": execution_metadata,
        "summary": summary,
        "metrics": metric_rows,
    }

    print("\n" + "=" * 75)
    print("ML-03 / 3. GUARDADO DE RESULTADOS")
    print("=" * 75)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    results_path = args.output_dir / "retrieval_results.json"
    summary_path = args.output_dir / "evaluation_summary.json"
    metrics_path = args.output_dir / "evaluation_metrics.csv"

    save_json(results_path, results_document)
    save_json(summary_path, summary_document)
    save_metrics_csv(metrics_path, metric_rows)

    print(f"Resultados completos: {results_path}")
    print(f"Resumen de evaluación: {summary_path}")
    print(f"Métricas por consulta: {metrics_path}")

    print("\n" + "=" * 75)
    print("RESUMEN FINAL ML-03")
    print("=" * 75)
    print(f"Consultas ejecutadas: {summary['n_queries']}")
    print(f"Consultas válidas: {summary['valid_queries']}")
    print(f"Consultas con errores: {summary['invalid_queries']}")
    print(f"Destinos recuperados: {summary['total_destinations']}")
    print(f"Características recuperadas: {summary['total_features']}")
    print(f"Evidencias recuperadas: {summary['total_evidence']}")
    print(f"Asociaciones incorrectas: {summary['invalid_associations']}")
    print(f"Tiempo promedio por consulta: {summary['mean_total_ms']:.3f} ms")
    print(f"Tiempo mediano por consulta: {summary['median_total_ms']:.3f} ms")
    print(f"Tiempo total de consultas: {query_elapsed:.2f} segundos")
    print("\n" + "=" * 75)

    if all_valid:
        print("ML-03 FINALIZADO CORRECTAMENTE.")
    else:
        print("ML-03 FINALIZADO CON ERRORES DE VALIDACIÓN.")
    print("=" * 75)

    return all_valid


# ============================================================
# PUNTO DE ENTRADA
# ============================================================

def main():
    """Permite ejecutar ML-03 de forma independiente."""
    start_time = time.perf_counter()
    args = parse_arguments()
    validate_arguments(args)

    completed = run_ml03(args)

    elapsed = time.perf_counter() - start_time
    print(f"\nTiempo total de ML-03: {elapsed:.2f} segundos.")
    return completed


if __name__ == "__main__":
    main()
