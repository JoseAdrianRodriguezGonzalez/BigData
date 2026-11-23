from __future__ import annotations

from typing import Any

import numpy as np

from backend.recommendation.engine import SemanticEvidenceProvider


class CLISemanticProvider(SemanticEvidenceProvider):
    """Adapter que usa los embeddings del CLI como fuente de evidencia semántica para el engine.

    Implementa el protocolo `SemanticEvidenceProvider` para el `RecommendationEngine`.
    Usa los mismos embeddings del CLI (ML02 + documentos) para buscar evidencia
    semántica dentro de un destino.
    """

    def __init__(self, model, docs, doc_embeddings, config):
        self.model = model
        self.docs = docs
        self.doc_embeddings = doc_embeddings
        self.config = config

    def retrieve(self, preference: dict[str, Any], destination_id: str) -> list[dict[str, Any]]:
        """Busca evidencia semántica dentro de un destino para una preferencia dada."""
        dest_num = int(destination_id.split("_")[1])
        town_idx = dest_num - 1

        mask = self.docs["town_id"] == town_idx
        town_embeddings = self.doc_embeddings[mask.values]
        town_docs = self.docs[mask]

        if len(town_docs) == 0:
            return []

        pref_emb = self.model.encode(
            preference["original_text"],
            normalize_embeddings=self.config.get("normalized", True)
        )

        similarities = town_embeddings @ pref_emb

        results = []
        for idx, sim in enumerate(similarities):
            doc = town_docs.iloc[idx]
            results.append({
                "similarity": float(sim),
                "doc_id": doc["doc_id"],
                "text": doc["review"],
                "assertion": "affirmed"
            })

        results.sort(key=lambda x: -x["similarity"])
        return results[:5]
