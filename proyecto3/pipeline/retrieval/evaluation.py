"""Evaluación básica de tiempos y comportamiento de ML-03."""

from __future__ import annotations

from statistics import mean, median
from typing import Any, Iterable

import pandas as pd

from pipeline.retrieval.semantic_retriever import SemanticRetriever


def benchmark_queries(
    retriever: SemanticRetriever,
    queries: Iterable[str],
    mode: str = "global",
    **search_kwargs: Any,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Ejecuta un conjunto de consultas y resume sus latencias.

    La primera consulta puede incluir el costo de inicialización diferida de
    componentes externos (por ejemplo, la primera conexión a MongoDB).
    Para medir tiempos estables, conviene ejecutar un calentamiento previo.
    """
    rows = []
    for query in queries:
        response = retriever.search(query, mode=mode, **search_kwargs)
        timing = response["timing_ms"]
        result_block = response["results"]
        if mode in {"per_destination", "per-destination"}:
            destination_blocks = result_block.get("destinations", [])
            n_features = sum(len(block.get("features", [])) for block in destination_blocks)
            n_evidence = sum(len(block.get("evidence", [])) for block in destination_blocks)
        else:
            n_features = len(result_block.get("features", []))
            n_evidence = len(result_block.get("evidence", []))

        rows.append({
            "query": query,
            "mode": mode,
            "total_ms": timing.get("total", 0.0),
            "encoding_ms": timing.get("encoding", 0.0),
            "retrieval_ms": sum(
                value for key, value in timing.items()
                if key not in {"encoding", "total"}
            ),
            "n_destinations": len(result_block.get("destinations", [])),
            "n_features": n_features,
            "n_evidence": n_evidence,
            "n_reviews": len(result_block.get("reviews", [])),
        })

    dataframe = pd.DataFrame(rows)
    if dataframe.empty:
        return dataframe, {}

    totals = dataframe["total_ms"].astype(float).tolist()
    summary = {
        "n_queries": float(len(totals)),
        "mean_total_ms": float(mean(totals)),
        "median_total_ms": float(median(totals)),
        "min_total_ms": float(min(totals)),
        "max_total_ms": float(max(totals)),
        "p95_total_ms": float(dataframe["total_ms"].quantile(0.95)),
    }
    return dataframe, summary
