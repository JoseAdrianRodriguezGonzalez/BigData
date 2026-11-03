# two_stage_retriever.py - DB-01.7 Orquestador del flujo de recuperación en dos etapas (vectorial + estructurada)
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd
from backend.infrastructure.profile_repository import ProfileRepository
from pipeline.indexing.schema import (
    DestinationHit,
    DestinationProfile,
    ProfileEvidence,
    ProfileFeature,
)
from pipeline.indexing.store_base import VectorStore


@dataclass
class DestinationRetrievalResult:
    # Resultado enriquecido que combina coincidencia vectorial y perfil estructurado
    destination: DestinationProfile
    hit: DestinationHit | None = None
    features: list[ProfileFeature] = field(default_factory=list)
    evidences: list[ProfileEvidence] = field(default_factory=list)
    full_reviews: list[dict[str, Any]] = field(default_factory=list)
    missing_doc_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "destination": self.destination.to_dict(),
            "hit": self.hit.to_dict() if self.hit else None,
            "features": [f.to_dict() for f in self.features],
            "evidences": [e.to_dict() for e in self.evidences],
            "full_reviews": self.full_reviews,
            "missing_doc_ids": self.missing_doc_ids,
        }


class TwoStageProfileRetriever:
    # Orquestador desacoplado: Búsqueda vectorial (Etapa 1) y Recuperación estructurada (Etapa 2)

    def __init__(
        self,
        profile_repo: ProfileRepository,
        destination_vector_store: VectorStore | None = None,
        docs_df_or_path: Any | None = None,
        sqlite_path: Path | str | None = None,
    ) -> None:
        self.profile_repo = profile_repo
        self.destination_vector_store = destination_vector_store
        self._docs_df: pd.DataFrame | None = None
        self._docs_path: Path | None = None
        self._sqlite_path: Path | None = Path(sqlite_path) if sqlite_path else None

        if docs_df_or_path is not None:
            if isinstance(docs_df_or_path, pd.DataFrame):
                self._docs_df = docs_df_or_path
            elif isinstance(docs_df_or_path, (str, Path)):
                p = Path(docs_df_or_path)
                if p.exists():
                    self._docs_path = p

    def get_full_reviews(
        self, doc_ids: list[str]
    ) -> tuple[list[dict[str, Any]], list[str]]:
        # Recupera reseñas completas preservando orden estricto y detectando identificadores inexistentes
        if not doc_ids:
            return [], []

        needed_cols = [
            "doc_id",
            "town_id",
            "town_name",
            "region",
            "type",
            "type_es",
            "polarity",
            "title",
            "review",
            "embedding_text",
            "lang_guess",
        ]

        rows_map: dict[str, dict[str, Any]] = {}

        if self._sqlite_path is not None and self._sqlite_path.exists():
            import sqlite3

            conn = sqlite3.connect(str(self._sqlite_path))
            conn.row_factory = sqlite3.Row
            cur = conn.cursor()
            unique_ids = list(set(doc_ids))
            placeholders = ",".join(["?"] * len(unique_ids))
            col_str = ", ".join(needed_cols)
            try:
                cur.execute(
                    f"SELECT {col_str} FROM reviews WHERE doc_id IN ({placeholders})",
                    unique_ids,
                )
                for row in cur.fetchall():
                    rows_map[str(row["doc_id"])] = dict(row)
            finally:
                conn.close()

        elif self._docs_path is not None:
            import pyarrow.parquet as pq

            try:
                table = pq.read_table(
                    self._docs_path,
                    filters=[("doc_id", "in", list(set(doc_ids)))],
                    columns=[c for c in needed_cols],
                )
                df_sub = table.to_pandas()
                for r in df_sub.to_dict(orient="records"):
                    rows_map[str(r["doc_id"])] = r
            except Exception:
                # Fallback seguro con lectura acotada si falla filtrado por row groups
                df_all = pd.read_parquet(self._docs_path, columns=needed_cols)
                df_sub = df_all[df_all["doc_id"].isin(set(doc_ids))]
                for r in df_sub.to_dict(orient="records"):
                    rows_map[str(r["doc_id"])] = r

        elif self._docs_df is not None:
            df_sub = self._docs_df[self._docs_df["doc_id"].isin(set(doc_ids))]
            for r in df_sub.to_dict(orient="records"):
                rows_map[str(r["doc_id"])] = r

        # Preservar orden exacto solicitado y detectar ausentes
        ordered: list[dict[str, Any]] = []
        missing: list[str] = []
        for did in doc_ids:
            if did in rows_map:
                ordered.append(rows_map[did])
            else:
                missing.append(did)

        return ordered, missing

    def retrieve_destinations(
        self,
        query_vector: np.ndarray,
        k: int = 5,
        where: dict[str, Any] | None = None,
    ) -> list[DestinationHit]:
        # Etapa 1: Recupera los k destinos más similares vectorialmente
        if k <= 0:
            raise ValueError(f"k debe ser un entero positivo, recibido {k}")
        if not np.isfinite(query_vector).all():
            raise ValueError("vector de consulta contiene valores NaN o infinitos")

        if self.destination_vector_store is None:
            raise RuntimeError(
                "Embeddings de destinos no disponibles (pendiente entrega oficial de Miembro 2). "
                "La consulta vectorial de destinos requiere inicializar destination_vector_store."
            )

        raw_hits = self.destination_vector_store.query(query_vector, k=k, where=where)
        dest_hits = []
        for h in raw_hits:
            dest_hits.append(
                DestinationHit(
                    destination_id=h.doc_id,
                    score=h.score,
                    metadata=h.metadata,
                )
            )
        return dest_hits

    def retrieve_structured_profile(
        self,
        destination_id: str,
        feature_category: str | None = None,
        include_evidences: bool = True,
        include_full_reviews: bool = False,
        max_evidences_per_feature: int = 5,
        raise_on_missing_reviews: bool = False,
    ) -> DestinationRetrievalResult:
        # Etapa 2: Recupera perfil, aspectos y evidencias representativas de forma desacoplada
        dest = self.profile_repo.get_destination(destination_id)
        if dest is None:
            raise KeyError(f"Destino no encontrado en el repositorio: {destination_id}")

        features = self.profile_repo.get_features(
            destination_id, category=feature_category
        )

        evidences: list[ProfileEvidence] = []
        if include_evidences:
            for feat in features:
                ev_list = self.profile_repo.get_evidences(
                    destination_id, feature_id=feat.feature_id
                )
                evidences.extend(ev_list[:max_evidences_per_feature])

        full_reviews: list[dict[str, Any]] = []
        missing_doc_ids: list[str] = []
        if include_full_reviews and evidences:
            target_doc_ids = [e.doc_id for e in evidences]
            reviews, missing = self.get_full_reviews(target_doc_ids)
            full_reviews = reviews
            missing_doc_ids = missing
            if raise_on_missing_reviews and missing_doc_ids:
                raise KeyError(
                    f"No se encontraron reseñas completas para los siguientes doc_ids: {missing_doc_ids}"
                )

        return DestinationRetrievalResult(
            destination=dest,
            hit=None,
            features=features,
            evidences=evidences,
            full_reviews=full_reviews,
            missing_doc_ids=missing_doc_ids,
        )

    def retrieve_two_stage(
        self,
        query_vector: np.ndarray,
        k: int = 5,
        feature_category: str | None = None,
        include_evidences: bool = True,
        include_full_reviews: bool = False,
        where: dict[str, Any] | None = None,
    ) -> list[DestinationRetrievalResult]:
        # Ejecuta el flujo integral de dos etapas respetando el desacoplamiento arquitectónico
        hits = self.retrieve_destinations(query_vector, k=k, where=where)
        results = []
        for h in hits:
            res = self.retrieve_structured_profile(
                destination_id=h.destination_id,
                feature_category=feature_category,
                include_evidences=include_evidences,
                include_full_reviews=include_full_reviews,
            )
            res.hit = h
            results.append(res)
        return results
