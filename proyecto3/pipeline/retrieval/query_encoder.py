"""Codificación de consultas usando el modelo seleccionado por ML-01."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from pipeline.embeddings.model_loader import (
    load_embedding_model,
    load_model_config,
)


class QueryEncoder:
    """Carga una sola vez el modelo y codifica consultas con query_prefix."""

    def __init__(
        self,
        model: Any | None = None,
        config: dict[str, Any] | None = None,
        device: str | None = None,
    ) -> None:
        self.config = config or load_model_config()
        self.model = model or load_embedding_model(self.config, device=device)

        self.device = str(
            getattr(
                self.model,
                "device",
                device or "no especificado"
            )
        )

        self.dimension = int(self.config["dimension"])
        self.prefix = str(self.config.get("query_prefix", ""))
        self.normalize = bool(self.config["normalized"])

        actual_dimension = self.model.get_embedding_dimension()
        if actual_dimension != self.dimension:
            raise ValueError(
                "La dimensión del codificador no coincide con ML-01: "
                f"esperada={self.dimension}, obtenida={actual_dimension}."
            )

    @staticmethod
    def _validate_text(query: str) -> str:
        if not isinstance(query, str):
            raise TypeError("La consulta debe ser una cadena de texto.")
        query = query.strip()
        if not query:
            raise ValueError("La consulta no puede estar vacía.")
        return query

    def encode(self, query: str) -> np.ndarray:
        """Devuelve un vector float32 1D para una consulta."""
        clean_query = self._validate_text(query)
        model_text = f"{self.prefix}{clean_query}"

        vectors = self.model.encode(
            [model_text],
            batch_size=1,
            convert_to_numpy=True,
            normalize_embeddings=self.normalize,
            show_progress_bar=False,
        )
        vectors = np.asarray(vectors, dtype=np.float32)

        expected_shape = (1, self.dimension)
        if vectors.shape != expected_shape:
            raise ValueError(
                f"Forma inesperada del embedding: {vectors.shape}; "
                f"se esperaba {expected_shape}."
            )
        if not np.isfinite(vectors).all():
            raise ValueError("El embedding de consulta contiene NaN o Inf.")

        vector = vectors[0]
        if self.normalize:
            norm = float(np.linalg.norm(vector))
            if not np.isclose(norm, 1.0, atol=1e-4):
                raise ValueError(
                    "El embedding de consulta no quedó normalizado: "
                    f"norma={norm:.8f}."
                )
        return vector

    def encode_many(self, queries: Sequence[str]) -> np.ndarray:
        """Codifica varias consultas y devuelve una matriz (n, dimensión)."""
        if isinstance(queries, (str, bytes)):
            raise TypeError("queries debe ser una secuencia de consultas, no un texto único.")
        clean_queries = [self._validate_text(q) for q in queries]
        if not clean_queries:
            return np.empty((0, self.dimension), dtype=np.float32)

        model_texts = [f"{self.prefix}{query}" for query in clean_queries]
        vectors = self.model.encode(
            model_texts,
            batch_size=min(32, len(model_texts)),
            convert_to_numpy=True,
            normalize_embeddings=self.normalize,
            show_progress_bar=False,
        )
        vectors = np.asarray(vectors, dtype=np.float32)

        expected_shape = (len(clean_queries), self.dimension)
        if vectors.shape != expected_shape:
            raise ValueError(
                f"Forma inesperada de embeddings: {vectors.shape}; "
                f"se esperaba {expected_shape}."
            )
        if not np.isfinite(vectors).all():
            raise ValueError("Los embeddings contienen NaN o Inf.")
        return vectors
