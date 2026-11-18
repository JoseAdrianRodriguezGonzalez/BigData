
# Almacén vectorial basado en FAISS (Exacto y HNSW)

from pathlib import Path
from typing import Any, Optional
import json

import numpy as np

try:
    import faiss
except ImportError:
    faiss = None

from pipeline.indexing.store_base import VectorStore
from pipeline.indexing.schema import Hit, matches_filter


class FaissVectorStore(VectorStore):
    """
    Almacén vectorial basado en FAISS.

    Soporta:
        - flat: búsqueda exacta.
        - hnsw: búsqueda aproximada.

    Métricas:
        - cosine: similitud coseno.
        - dot / ip: producto punto.
        - l2 / euclidean: distancia euclidiana negativa al cuadrado.

    Convención:
        Una puntuación mayor siempre representa un resultado mejor.
    """

    SUPPORTED_METRICS = {
        "cos": "cosine",
        "cosine": "cosine",
        "ip": "dot",
        "dot": "dot",
        "inner_product": "dot",
        "l2": "l2",
        "euclidean": "l2",
    }

    def __init__(
        self,
        index_type: str = "hnsw",
        m: int = 32,
        ef_construction: int = 200,
        ef_search: int = 64,
        fallback_threshold_ratio: float = 0.05,
    ) -> None:

        if faiss is None:
            raise ImportError(
                "El paquete 'faiss-cpu' no está instalado en el entorno."
            )

        self.index_type = str(index_type).lower()
        self.m = m
        self.ef_construction = ef_construction
        self.ef_search = ef_search
        self.fallback_threshold_ratio = fallback_threshold_ratio

        if self.index_type not in ("flat", "hnsw"):
            raise ValueError(
                f"Tipo de índice no soportado: '{self.index_type}'. "
                "Use 'flat' o 'hnsw'."
            )

        if not isinstance(m, int) or m <= 0:
            raise ValueError("m debe ser un entero positivo")

        if not isinstance(ef_construction, int) or ef_construction <= 0:
            raise ValueError("ef_construction debe ser un entero positivo")

        if not isinstance(ef_search, int) or ef_search <= 0:
            raise ValueError("ef_search debe ser un entero positivo")

        if not 0 < fallback_threshold_ratio <= 1:
            raise ValueError(
                "fallback_threshold_ratio debe estar entre 0 y 1"
            )

        self.dim: int = 0
        self.metric: str = "cosine"
        self.index: Optional[faiss.Index] = None

        self.ids: list[str] = []
        self.id_to_idx: dict[str, int] = {}
        self.metadatas: list[dict[str, Any]] = []

    # ---------------------------------------------------------
    # Validaciones y utilidades
    # ---------------------------------------------------------

    @classmethod
    def _normalize_metric(cls, metric: str) -> str:
        metric = str(metric).lower().strip()

        if metric not in cls.SUPPORTED_METRICS:
            raise ValueError(
                f"Métrica no soportada: '{metric}'. "
                f"Métricas disponibles: {list(cls.SUPPORTED_METRICS)}"
            )

        return cls.SUPPORTED_METRICS[metric]

    @staticmethod
    def _validate_vectors(vectors: np.ndarray) -> np.ndarray:
        vectors = np.asarray(vectors, dtype=np.float32)

        if vectors.ndim != 2:
            raise ValueError(
                f"vectors debe ser 2D, encontrado ndim={vectors.ndim}"
            )

        if vectors.shape[1] == 0:
            raise ValueError("Los vectores deben tener dimensión positiva")

        if not np.isfinite(vectors).all():
            raise ValueError(
                "vectors contiene valores NaN o infinitos"
            )

        return np.ascontiguousarray(vectors)

    @staticmethod
    def _normalize_cosine(vectors: np.ndarray) -> np.ndarray:
        vectors = vectors.copy()

        norms = np.linalg.norm(vectors, axis=1)

        if np.any(norms <= 0):
            raise ValueError(
                "No se permiten vectores de norma cero con la métrica cosine"
            )

        vectors /= norms[:, np.newaxis]

        return np.ascontiguousarray(vectors, dtype=np.float32)

    def _prepare_query(self, vector: np.ndarray) -> np.ndarray:
        q_vec = np.asarray(vector, dtype=np.float32)

        if q_vec.ndim != 1:
            raise ValueError(
                f"El vector de consulta debe ser 1D, "
                f"encontrado ndim={q_vec.ndim}"
            )

        if q_vec.size == 0:
            raise ValueError("El vector de consulta no puede estar vacío")

        if not np.isfinite(q_vec).all():
            raise ValueError(
                "El vector de consulta contiene valores NaN o infinitos"
            )

        if self.dim > 0 and q_vec.shape[0] != self.dim:
            raise ValueError(
                f"Dimensión de consulta incompatible: esperado {self.dim}, "
                f"encontrado {q_vec.shape[0]}"
            )

        if self.metric == "cosine":
            norm = np.linalg.norm(q_vec)

            if norm <= 0:
                raise ValueError(
                    "El vector de consulta no puede tener norma cero "
                    "con la métrica cosine"
                )

            q_vec = q_vec / norm

        return np.ascontiguousarray(q_vec.reshape(1, -1))

    def _calculate_scores(
        self,
        vectors: np.ndarray,
        query: np.ndarray,
    ) -> np.ndarray:
        """
        Calcula puntuaciones con la convención de mayor es mejor.
        """

        if self.metric in ("cosine", "dot"):
            return np.dot(vectors, query.flatten())

        if self.metric == "l2":
            distances = np.sum(
                (vectors - query) ** 2,
                axis=1,
            )
            return -distances

        raise ValueError(f"Métrica interna desconocida: {self.metric}")

    def _exact_filtered_search(
        self,
        candidate_indices: list[int],
        query: np.ndarray,
        k: int,
    ) -> list[Hit]:

        n_cand = len(candidate_indices)

        if n_cand == 0:
            return []

        vectors = np.zeros(
            (n_cand, self.dim),
            dtype=np.float32,
        )

        for i, idx in enumerate(candidate_indices):
            self.index.reconstruct(idx, vectors[i])

        scores = self._calculate_scores(vectors, query)

        n_results = min(k, n_cand)

        if n_results == n_cand:
            top_indices = np.argsort(-scores)
        else:
            top_indices = np.argpartition(
                -scores,
                n_results - 1,
            )[:n_results]

            top_indices = top_indices[
                np.argsort(-scores[top_indices])
            ]

        hits = []

        for local_idx in top_indices:
            original_idx = candidate_indices[local_idx]

            hits.append(
                Hit(
                    doc_id=self.ids[original_idx],
                    score=float(scores[local_idx]),
                    metadata=self.metadatas[original_idx],
                )
            )

        return hits

    # ---------------------------------------------------------
    # Creación del índice
    # ---------------------------------------------------------

    def create(self, dim: int, metric: str = "cosine") -> None:

        if not isinstance(dim, int) or dim <= 0:
            raise ValueError("dim debe ser un entero positivo")

        metric = self._normalize_metric(metric)

        self.dim = dim
        self.metric = metric

        self.ids = []
        self.id_to_idx = {}
        self.metadatas = []

        use_l2 = metric == "l2"

        if self.index_type == "flat":

            if use_l2:
                self.index = faiss.IndexFlatL2(dim)
            else:
                self.index = faiss.IndexFlatIP(dim)

        elif self.index_type == "hnsw":

            faiss_metric = (
                faiss.METRIC_L2
                if use_l2
                else faiss.METRIC_INNER_PRODUCT
            )

            self.index = faiss.IndexHNSWFlat(
                dim,
                self.m,
                faiss_metric,
            )

            self.index.hnsw.efConstruction = self.ef_construction
            self.index.hnsw.efSearch = self.ef_search

        else:
            raise ValueError(
                f"Tipo de índice no soportado: '{self.index_type}'"
            )

    # ---------------------------------------------------------
    # Inserción y actualización
    # ---------------------------------------------------------

    def upsert(
        self,
        ids: list[str],
        vectors: np.ndarray,
        metadatas: Optional[list[dict[str, Any]]] = None,
    ) -> None:

        vectors = self._validate_vectors(vectors)

        if len(ids) != vectors.shape[0]:
            raise ValueError(
                f"Discrepancia: {len(ids)} IDs y "
                f"{vectors.shape[0]} vectores"
            )

        if metadatas is not None and len(metadatas) != len(ids):
            raise ValueError(
                f"Discrepancia: {len(ids)} IDs y "
                f"{len(metadatas)} metadatas"
            )

        if any(
            not isinstance(doc_id, str) or not doc_id.strip()
            for doc_id in ids
        ):
            raise ValueError("Todos los IDs deben ser cadenas no vacías")

        if len(set(ids)) != len(ids):
            # Si existen IDs repetidos, prevalece la última aparición.
            seen = {}

            for idx, doc_id in enumerate(ids):
                seen[doc_id] = idx

            keep = sorted(seen.values())

            ids = [ids[i] for i in keep]
            vectors = vectors[keep]

            if metadatas is not None:
                metadatas = [metadatas[i] for i in keep]

        if metadatas is not None:
            if any(not isinstance(meta, dict) for meta in metadatas):
                raise ValueError("Cada metadata debe ser un diccionario")

            metas = [dict(meta) for meta in metadatas]
        else:
            metas = [{} for _ in ids]

        if len(ids) == 0:
            return

        if self.index is None:
            self.create(
                dim=vectors.shape[1],
                metric=self.metric,
            )

        if vectors.shape[1] != self.dim:
            raise ValueError(
                f"Dimensión incompatible: esperado {self.dim}, "
                f"encontrado {vectors.shape[1]}"
            )

        vecs = vectors.astype(np.float32, copy=True)

        if self.metric == "cosine":
            vecs = self._normalize_cosine(vecs)

        # Reemplazar IDs existentes.
        existing_to_remove = [
            doc_id
            for doc_id in ids
            if doc_id in self.id_to_idx
        ]

        if existing_to_remove:
            self.delete(existing_to_remove)

        start_idx = len(self.ids)

        for i, (doc_id, meta) in enumerate(zip(ids, metas)):
            self.ids.append(doc_id)
            self.id_to_idx[doc_id] = start_idx + i
            self.metadatas.append(meta)

        self.index.add(vecs)

    # ---------------------------------------------------------
    # Búsqueda
    # ---------------------------------------------------------

    def query(
        self,
        vector: np.ndarray,
        k: int = 10,
        where: Optional[dict[str, Any]] = None,
    ) -> list[Hit]:

        if not isinstance(k, (int, np.integer)) or k <= 0:
            raise ValueError(
                f"k debe ser un entero positivo, recibido {k}"
            )

        q_vec = self._prepare_query(vector)

        if self.index is None or len(self.ids) == 0:
            return []

        if self.index_type == "hnsw" and hasattr(self.index, "hnsw"):
            self.index.hnsw.efSearch = self.ef_search

        # -----------------------------------------------------
        # Búsqueda con filtros
        # -----------------------------------------------------

        if where:

            candidate_indices = [
                i
                for i, meta in enumerate(self.metadatas)
                if matches_filter(meta, where)
            ]

            n_cand = len(candidate_indices)

            if n_cand == 0:
                return []

            ratio = n_cand / len(self.ids)

            # Para subconjuntos pequeños o índices flat,
            # la búsqueda exacta evita perder resultados por filtros.
            if (
                self.index_type == "flat"
                or ratio <= self.fallback_threshold_ratio
                or n_cand <= k
            ):
                return self._exact_filtered_search(
                    candidate_indices,
                    q_vec,
                    k,
                )

            # Búsqueda aproximada con HNSW.
            search_k = min(
                len(self.ids),
                max(k * 20, 200),
            )

            scores, indices = self.index.search(
                q_vec,
                search_k,
            )

            scores = scores[0]
            indices = indices[0]

            hits = []

            for score, idx in zip(scores, indices):

                if idx == -1 or idx >= len(self.ids):
                    continue

                meta = self.metadatas[idx]

                if matches_filter(meta, where):

                    # FAISS L2 devuelve distancia positiva.
                    # La convertimos a puntuación negativa.
                    if self.metric == "l2":
                        score = -score

                    hits.append(
                        Hit(
                            doc_id=self.ids[idx],
                            score=float(score),
                            metadata=meta,
                        )
                    )

                    if len(hits) == k:
                        break

            # Si HNSW no encontró suficientes candidatos filtrados,
            # se ejecuta una búsqueda exacta sobre el subconjunto.
            if len(hits) < min(k, n_cand):
                return self._exact_filtered_search(
                    candidate_indices,
                    q_vec,
                    k,
                )

            return hits

        # -----------------------------------------------------
        # Búsqueda sin filtros
        # -----------------------------------------------------

        search_k = min(len(self.ids), int(k))

        scores, indices = self.index.search(
            q_vec,
            search_k,
        )

        scores = scores[0]
        indices = indices[0]

        hits = []

        for score, idx in zip(scores, indices):

            if idx == -1 or idx >= len(self.ids):
                continue

            if self.metric == "l2":
                score = -score

            hits.append(
                Hit(
                    doc_id=self.ids[idx],
                    score=float(score),
                    metadata=self.metadatas[idx],
                )
            )

        return hits

    # ---------------------------------------------------------
    # Recuperación de documentos
    # ---------------------------------------------------------

    def get(
        self,
        ids: list[str],
    ) -> list[Optional[dict[str, Any]]]:

        results = []

        for doc_id in ids:

            idx = self.id_to_idx.get(doc_id)

            if idx is None:
                results.append(None)
                continue

            try:
                vector = self.index.reconstruct(idx)
            except Exception:
                vector = None

            results.append(
                {
                    "doc_id": doc_id,
                    "vector": vector,
                    "metadata": self.metadatas[idx],
                }
            )

        return results

    # ---------------------------------------------------------
    # Eliminación
    # ---------------------------------------------------------

    def delete(self, ids: list[str]) -> None:

        if self.index is None or len(self.ids) == 0:
            return

        to_delete = set(ids)

        keep_indices = [
            i
            for i, doc_id in enumerate(self.ids)
            if doc_id not in to_delete
        ]

        if len(keep_indices) == len(self.ids):
            return

        if len(keep_indices) == 0:
            self.create(
                self.dim,
                metric=self.metric,
            )
            return

        # Recuperar los vectores que se conservarán.
        remaining_vectors = np.zeros(
            (len(keep_indices), self.dim),
            dtype=np.float32,
        )

        for new_idx, old_idx in enumerate(keep_indices):
            self.index.reconstruct(
                old_idx,
                remaining_vectors[new_idx],
            )

        saved_ids = [
            self.ids[i]
            for i in keep_indices
        ]

        saved_metadatas = [
            self.metadatas[i]
            for i in keep_indices
        ]

        # Reconstruir el índice.
        self.create(
            self.dim,
            metric=self.metric,
        )

        self.index.add(remaining_vectors)

        self.ids = saved_ids
        self.metadatas = saved_metadatas

        self.id_to_idx = {
            doc_id: i
            for i, doc_id in enumerate(self.ids)
        }

    # ---------------------------------------------------------
    # Información del índice
    # ---------------------------------------------------------

    def count(self) -> int:
        return self.index.ntotal if self.index is not None else 0

    # ---------------------------------------------------------
    # Guardado
    # ---------------------------------------------------------

    def save(self, path: Path | str) -> None:

        if self.index is None:
            raise ValueError("No existe un índice para guardar")

        if self.index.ntotal != len(self.ids):
            raise ValueError(
                "Inconsistencia entre el índice FAISS y los IDs"
            )

        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)

        faiss.write_index(
            self.index,
            str(path / "faiss.index"),
        )

        state = {
            "index_type": self.index_type,
            "dim": self.dim,
            "metric": self.metric,
            "m": self.m,
            "ef_construction": self.ef_construction,
            "ef_search": self.ef_search,
            "fallback_threshold_ratio": self.fallback_threshold_ratio,
            "ids": self.ids,
            "metadatas": self.metadatas,
        }

        with open(
            path / "state.json",
            "w",
            encoding="utf-8",
        ) as f:
            json.dump(
                state,
                f,
                ensure_ascii=False,
            )

    # ---------------------------------------------------------
    # Carga
    # ---------------------------------------------------------

    def load(self, path: Path | str) -> None:

        path = Path(path)

        index_path = path / "faiss.index"
        state_path = path / "state.json"

        if not index_path.exists() or not state_path.exists():
            raise FileNotFoundError(
                f"No se encontraron los archivos del índice en: {path}"
            )

        loaded_index = faiss.read_index(str(index_path))

        with open(
            state_path,
            "r",
            encoding="utf-8",
        ) as f:
            state = json.load(f)

        index_type = str(state["index_type"]).lower()
        metric = self._normalize_metric(state["metric"])

        dim = int(state["dim"])
        ids = state["ids"]
        metadatas = state["metadatas"]

        if index_type not in ("flat", "hnsw"):
            raise ValueError(
                f"Tipo de índice guardado no soportado: {index_type}"
            )

        if dim <= 0:
            raise ValueError("La dimensión guardada no es válida")

        if not isinstance(ids, list) or not isinstance(metadatas, list):
            raise ValueError("IDs y metadatas deben ser listas")

        if len(ids) != len(metadatas):
            raise ValueError(
                "El número de IDs no coincide con el número de metadatas"
            )

        if len(set(ids)) != len(ids):
            raise ValueError("El índice contiene IDs duplicados")

        if any(
            not isinstance(doc_id, str) or not doc_id.strip()
            for doc_id in ids
        ):
            raise ValueError("El índice contiene IDs inválidos")

        if any(not isinstance(meta, dict) for meta in metadatas):
            raise ValueError(
                "El índice contiene metadatas que no son diccionarios"
            )

        if loaded_index.d != dim:
            raise ValueError(
                f"Dimensión del índice incompatible: "
                f"state.json={dim}, FAISS={loaded_index.d}"
            )

        if loaded_index.ntotal != len(ids):
            raise ValueError(
                f"Cantidad de vectores incompatible: "
                f"IDs={len(ids)}, FAISS={loaded_index.ntotal}"
            )

        self.index_type = index_type
        self.dim = dim
        self.metric = metric

        self.m = state.get("m", 32)
        self.ef_construction = state.get("ef_construction", 200)
        self.ef_search = state.get("ef_search", 64)

        self.fallback_threshold_ratio = state.get(
            "fallback_threshold_ratio",
            0.05,
        )

        self.index = loaded_index
        self.ids = ids
        self.metadatas = metadatas

        self.id_to_idx = {
            doc_id: i
            for i, doc_id in enumerate(self.ids)
        }

        if self.index_type == "hnsw" and hasattr(self.index, "hnsw"):
            self.index.hnsw.efSearch = self.ef_search
