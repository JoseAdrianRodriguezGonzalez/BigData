"""Recuperación semántica de destinos para el flujo de fallback."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


class SemanticFallbackRetriever:
    """Recupera destinos mediante similitud entre embeddings."""

    def __init__(
        self,
        model: Any,
        docs: pd.DataFrame,
        doc_embeddings: np.ndarray,
        normalized: bool = True,
    ) -> None:
        self.model = model
        self.docs = docs.reset_index(drop=True)
        self.doc_embeddings = np.asarray(doc_embeddings, dtype=np.float32)
        self.normalized = normalized

        if len(self.docs) != len(self.doc_embeddings):
            raise ValueError(
                "El número de documentos no coincide con el número de embeddings: "
                f"{len(self.docs)} != {len(self.doc_embeddings)}"
            )

        if self.doc_embeddings.ndim != 2:
            raise ValueError("Los embeddings de documentos deben ser una matriz 2D.")

        required_columns = {"town_name", "region_name", "review"}
        missing = required_columns - set(self.docs.columns)

        if missing:
            raise ValueError(
                f"Faltan columnas requeridas en los documentos: {sorted(missing)}"
            )

    @staticmethod
    def _normalize_destination(value: str) -> str:
        return " ".join(str(value).strip().casefold().split())

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        evidence_per_destination: int = 3,
    ) -> dict[str, list[dict[str, Any]]]:
        """Devuelve los destinos más y menos relacionados con la consulta."""

        if not query or not query.strip():
            raise ValueError("La consulta no puede estar vacía.")

        if top_k < 1 or evidence_per_destination < 1:
            raise ValueError("top_k y evidence_per_destination deben ser positivos.")

        query_embedding = self.model.encode(
            query.strip(),
            normalize_embeddings=self.normalized,
        )

        query_embedding = np.asarray(query_embedding, dtype=np.float32).reshape(-1)

        if query_embedding.shape[0] != self.doc_embeddings.shape[1]:
            raise ValueError(
                "La dimensión del embedding de consulta no coincide con "
                "la dimensión de los embeddings de documentos."
            )

        similarities = self.doc_embeddings @ query_embedding

        destinations: dict[str, dict[str, Any]] = {}

        for index, score in enumerate(similarities):
            row = self.docs.iloc[index]

            town = row["town_name"]
            region = row["region_name"]

            if pd.isna(town) or pd.isna(region):
                continue

            town = str(town).strip()
            region = str(region).strip()

            if not town or not region:
                continue

            town_key = self._normalize_destination(town)
            region_key = self._normalize_destination(region)
            destination_key = f"{town_key}::{region_key}"

            destination = destinations.setdefault(
                destination_key,
                {
                    "destination_key": destination_key,
                    "town_name": town,
                    "region_name": region,
                    "score": float(score),
                    "evidence": [],
                },
            )

            if score > destination["score"]:
                destination["score"] = float(score)

            review = row["review"]

            if pd.isna(review):
                continue

            review = str(review).strip()

            if not review:
                continue

            doc_id = row.get("doc_id")

            destination["evidence"].append(
                {
                    "doc_id": str(doc_id) if not pd.isna(doc_id) else None,
                    "text": review,
                    "similarity": float(score),
                }
            )

        # Solo conservar destinos que tengan evidencias utilizables.
        ranked = [
            destination
            for destination in destinations.values()
            if destination["evidence"]
        ]

        ranked.sort(
            key=lambda item: item["score"],
            reverse=True,
        )

        results = []

        for destination in ranked:
            evidence = sorted(
                destination["evidence"],
                key=lambda item: item["similarity"],
                reverse=True,
            )

            unique_evidence = []
            seen_doc_ids = set()

            for item in evidence:
                doc_id = item["doc_id"]

                if doc_id is not None and doc_id in seen_doc_ids:
                    continue

                if doc_id is not None:
                    seen_doc_ids.add(doc_id)

                unique_evidence.append(item)

                if len(unique_evidence) >= evidence_per_destination:
                    break

            results.append(
                {
                    **destination,
                    "evidence": unique_evidence,
                }
            )

        # Mayor similitud primero.
        top_destinations = results[:top_k]

        # Menor similitud primero. Se excluyen los destinos del Top.
        bottom_destinations = results[-top_k:] if len(results) > top_k else []

        bottom_destinations = sorted(
            bottom_destinations,
            key=lambda item: item["score"],
        )

        return {
            "top": top_destinations,
            "bottom": bottom_destinations,
        }
