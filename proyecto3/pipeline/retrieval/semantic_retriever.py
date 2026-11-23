"""Recuperación semántica global y por destino para ML-03."""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from pipeline.indexing.backends.mongo_store import MongoVectorStore
from pipeline.retrieval.artifact_loader import (
    RetrievalArtifacts,
    load_retrieval_artifacts,
)
from pipeline.retrieval.filters import distribute_filters, normalize_filters
from pipeline.retrieval.query_encoder import QueryEncoder
from pipeline.retrieval.result_schema import build_response, item_from_hit


class SemanticRetriever:
    """Motor de recuperación para perfiles, características, evidencias y reseñas."""

    def __init__(
        self,
        encoder: QueryEncoder,
        artifacts: RetrievalArtifacts,
        mongo_store: MongoVectorStore | None = None,
    ) -> None:
        self.encoder = encoder
        self.artifacts = artifacts
        self.mongo_store = mongo_store

        if int(self.artifacts.model_config["dimension"]) != self.encoder.dimension:
            raise ValueError("El codificador y los índices tienen dimensiones diferentes.")
        if self.artifacts.model_config["model_name"] != self.encoder.config["model_name"]:
            raise ValueError("El codificador y los índices no utilizan el mismo modelo.")

    @classmethod
    def from_artifacts(
        cls,
        device: str | None = None,
        mongo_store: MongoVectorStore | None = None,
    ) -> "SemanticRetriever":
        artifacts = load_retrieval_artifacts()
        encoder = QueryEncoder(config=artifacts.model_config, device=device)
        return cls(encoder, artifacts, mongo_store=mongo_store)

    @staticmethod
    def _validate_k(name: str, value: int) -> int:
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} debe ser un entero positivo.")
        return value

    def _get_mongo_store(self) -> MongoVectorStore:
        if self.mongo_store is None:
            store = MongoVectorStore()
            store.dim = self.encoder.dimension
            store.metric = str(self.encoder.config["metric"])
            self.mongo_store = store
        return self.mongo_store

    @staticmethod
    def _query_store(store: Any, vector: np.ndarray, k: int, where: dict) -> list:
        return store.query(vector=vector, k=k, where=where or None)

    def _query_reviews(
        self,
        vector: np.ndarray,
        k: int,
        where: dict[str, Any],
    ) -> list[dict[str, Any]]:
        hits = self._get_mongo_store().query(
            query_vector=vector,
            k=k,
            where=where or None,
        )
        results = []
        for hit in hits:
            metadata = dict(hit.metadata or {})
            content = metadata.get("embedding_text") or metadata.get("review") or ""
            results.append({
                "id": str(hit.doc_id),
                "entity_type": "review",
                "score": round(float(hit.score), 6),
                "content": str(content),
                "metadata": metadata,
            })
        return results

    def search_global(
        self,
        query: str,
        k_features: int = 10,
        k_evidence: int = 10,
        k_destinations: int = 10,
        k_reviews: int = 10,
        filters: dict[str, Any] | None = None,
        include_reviews: bool = False,
    ) -> dict[str, Any]:
        """Busca los resultados más similares en todos los destinos."""
        start_total = time.perf_counter()
        for name, value in {
            "k_features": k_features,
            "k_evidence": k_evidence,
            "k_destinations": k_destinations,
            "k_reviews": k_reviews,
        }.items():
            self._validate_k(name, value)

        clean_filters = normalize_filters(filters)
        sources = ["destinations", "features", "evidence"]
        if include_reviews:
            sources.append("reviews")
        split = distribute_filters(clean_filters, sources)

        start = time.perf_counter()
        query_vector = self.encoder.encode(query)
        encoding_ms = (time.perf_counter() - start) * 1000

        results: dict[str, Any] = {}
        timings: dict[str, float] = {"encoding": encoding_ms}

        searches = [
            ("destinations", self.artifacts.destinations, k_destinations),
            ("features", self.artifacts.features, k_features),
            ("evidence", self.artifacts.evidence, k_evidence),
        ]
        for name, store, k in searches:
            search_start = time.perf_counter()
            hits = self._query_store(store, query_vector, k, split[name])
            results[name] = [item_from_hit(hit, name[:-1] if name.endswith("s") else name) for hit in hits]
            timings[name] = (time.perf_counter() - search_start) * 1000

        if include_reviews:
            search_start = time.perf_counter()
            results["reviews"] = self._query_reviews(
                query_vector, k_reviews, split["reviews"]
            )
            timings["reviews"] = (time.perf_counter() - search_start) * 1000

        timings["total"] = (time.perf_counter() - start_total) * 1000
        top_k = {
            "destinations": k_destinations,
            "features": k_features,
            "evidence": k_evidence,
        }
        if include_reviews:
            top_k["reviews"] = k_reviews

        return build_response(
            query=query,
            mode="global",
            model_name=self.encoder.config["model_name"],
            metric=self.encoder.config["metric"],
            filters=clean_filters,
            top_k=top_k,
            results=results,
            timing_ms=timings,
        )

    
    def search_per_destination(
        self,
        query: str,
        k_destinations: int | None = None,
        k_features: int = 5,
        k_evidence: int = 5,
        k_reviews: int = 5,
        filters: dict[str, Any] | None = None,
        include_reviews: bool = False,
    ) -> dict[str, Any]:
        """Recupera características y sus evidencias asociadas por destino."""
        start_total = time.perf_counter()

        self._validate_k("k_features", k_features)
        self._validate_k("k_evidence", k_evidence)
        self._validate_k("k_reviews", k_reviews)

        if k_destinations is not None:
            self._validate_k("k_destinations", k_destinations)

        clean_filters = normalize_filters(filters)
        sources = ["destinations", "features", "evidence"]

        if include_reviews:
            sources.append("reviews")

        split = distribute_filters(clean_filters, sources)

        # Codificar la consulta una sola vez.
        start = time.perf_counter()
        query_vector = self.encoder.encode(query)
        encoding_ms = (time.perf_counter() - start) * 1000

        # Recuperar los destinos que cumplen los filtros generales.
        start_dest = time.perf_counter()
        destination_count = self.artifacts.destinations.count()

        destination_limit = (
            k_destinations
            if k_destinations is not None
            else max(destination_count, 1)
        )

        destination_hits = self._query_store(
            self.artifacts.destinations,
            query_vector,
            destination_limit,
            split["destinations"],
        )

        destination_search_ms = (time.perf_counter() - start_dest) * 1000

        destination_results = []
        review_results = []

        loop_start = time.perf_counter()

        for destination_hit in destination_hits:
            destination = item_from_hit(
                destination_hit,
                "destination",
            )

            destination_id = destination_hit.metadata.get("destination_id")
            town_id = destination_hit.metadata.get("town_id")

            if not destination_id:
                continue

            # Recuperar las características del destino.
            feature_where = dict(split["features"])
            feature_where["destination_id"] = destination_id

            feature_hits = self._query_store(
                self.artifacts.features,
                query_vector,
                k_features,
                feature_where,
            )

            destination_features = []

            # Recuperar evidencias individualmente para cada característica.
            for feature_hit in feature_hits:
                feature = item_from_hit(
                    feature_hit,
                    "feature",
                )

                feature_id = feature["metadata"].get("feature_id")
                matching_evidence = []

                if feature_id:
                    evidence_where = dict(split["evidence"])
                    evidence_where["destination_id"] = destination_id
                    evidence_where["feature_id"] = feature_id

                    evidence_hits = self._query_store(
                        self.artifacts.evidence,
                        query_vector,
                        k_evidence,
                        evidence_where,
                    )

                    matching_evidence = [
                        item_from_hit(hit, "evidence")
                        for hit in evidence_hits
                    ]

                # Asociar las evidencias directamente con su característica.
                feature["evidence"] = matching_evidence

                destination_features.append(feature)

            # Conservar también la lista general de evidencias del destino.
            destination_results.append({
                "destination": destination,
                "features": destination_features,
            })

            # Recuperación opcional de reseñas desde MongoDB.
            if include_reviews:
                review_where = dict(split["reviews"])

                if town_id is not None:
                    review_where["town_id"] = town_id

                review_results.extend(
                    self._query_reviews(
                        query_vector,
                        k_reviews,
                        review_where,
                    )
                )

        per_destination_ms = (time.perf_counter() - loop_start) * 1000

        timings = {
            "encoding": encoding_ms,
            "destination_ranking": destination_search_ms,
            "per_destination_retrieval": per_destination_ms,
            "total": (time.perf_counter() - start_total) * 1000,
        }

        results = {
            "destinations": destination_results,
        }

        if include_reviews:
            results["reviews"] = review_results

        top_k = {
            "destinations": destination_limit,
            "features_per_destination": k_features,
            "evidence_per_feature": k_evidence,
        }

        if include_reviews:
            top_k["reviews_per_destination"] = k_reviews

        return build_response(
            query=query,
            mode="per_destination",
            model_name=self.encoder.config["model_name"],
            metric=self.encoder.config["metric"],
            filters=clean_filters,
            top_k=top_k,
            results=results,
            timing_ms=timings,
        )


    def search(
        self,
        query: str,
        mode: str = "global",
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Interfaz general para seleccionar el modo de recuperación."""
        if mode == "global":
            return self.search_global(query, **kwargs)
        if mode in {"per_destination", "per-destination"}:
            return self.search_per_destination(query, **kwargs)
        raise ValueError("mode debe ser 'global' o 'per_destination'.")
