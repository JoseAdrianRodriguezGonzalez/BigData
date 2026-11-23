
# Almacén vectorial exacto basado en NumPy (Línea base sin dependencias)

from pathlib import Path
from typing import Any, Optional
import json

import numpy as np

from pipeline.indexing.store_base import VectorStore
from pipeline.indexing.schema import Hit, matches_filter


class NumpyVectorStore(VectorStore):
    # Implementación pura en NumPy para búsqueda exacta (Ground Truth de Recall)

    SUPPORTED_METRICS = {
        "cos": "cosine",
        "cosine": "cosine",
        "ip": "dot",
        "dot": "dot",
        "inner_product": "dot",
        "l2": "l2",
        "euclidean": "l2",
    }

    def __init__(self) -> None:
        self.dim: int = 0
        self.metric: str = "cosine"
        self.ids: list[str] = []
        self.id_to_idx: dict[str, int] = {}
        self.vectors: np.ndarray = np.empty((0, 0), dtype=np.float32)
        self.metadatas: list[dict[str, Any]] = []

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
            raise ValueError("Los vectores deben tener al menos una dimensión")

        if not np.isfinite(vectors).all():
            raise ValueError("vectors contiene valores NaN o infinitos")

        return vectors

    @staticmethod
    def _normalize_cosine(vectors: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(vectors, axis=-1, keepdims=True)

        if np.any(norms <= 0):
            raise ValueError(
                "No se permiten vectores de norma cero con la métrica cosine"
            )

        return vectors / norms

    def _calculate_scores(
        self,
        candidate_vectors: np.ndarray,
        query_vector: np.ndarray,
    ) -> np.ndarray:
        """
        Calcula puntuaciones siguiendo el contrato común de Hit.score.

        cosine: similitud coseno.
        dot: producto interno.
        l2: distancia euclidiana negativa al cuadrado.

        En todos los casos, una puntuación mayor es mejor.
        """

        if self.metric in ("cosine", "dot"):
            return np.dot(candidate_vectors, query_vector)

        if self.metric == "l2":
            differences = candidate_vectors - query_vector
            squared_distances = np.sum(differences ** 2, axis=1)
            return -squared_distances

        raise ValueError(f"Métrica no reconocida: {self.metric}")

    def create(self, dim: int, metric: str = "cosine") -> None:
        if not isinstance(dim, (int, np.integer)) or dim <= 0:
            raise ValueError(f"dim debe ser un entero positivo, recibido {dim}")

        self.dim = int(dim)
        self.metric = self._normalize_metric(metric)

        self.ids = []
        self.id_to_idx = {}
        self.vectors = np.empty((0, self.dim), dtype=np.float32)
        self.metadatas = []

    def upsert(
        self,
        ids: list[str],
        vectors: np.ndarray,
        metadatas: Optional[list[dict[str, Any]]] = None,
    ) -> None:
        vectors = self._validate_vectors(vectors)

        if len(ids) != vectors.shape[0]:
            raise ValueError(
                f"Discrepancia: {len(ids)} ids y {vectors.shape[0]} vectores"
            )

        if metadatas is not None and len(metadatas) != len(ids):
            raise ValueError(
                f"Discrepancia: {len(ids)} ids y {len(metadatas)} metadatas"
            )

        if any(not isinstance(doc_id, str) or not doc_id for doc_id in ids):
            raise ValueError("Todos los IDs deben ser cadenas no vacías")

        if self.dim == 0:
            self.dim = vectors.shape[1]
            self.vectors = np.empty((0, self.dim), dtype=np.float32)

        elif vectors.shape[1] != self.dim:
            raise ValueError(
                f"Dimensión incompatible: esperado {self.dim}, "
                f"encontrado {vectors.shape[1]}"
            )

        if len(ids) == 0:
            return

        # Política consistente: si hay IDs repetidos en el lote, prevalece el último.
        if len(set(ids)) < len(ids):
            seen: dict[str, int] = {}

            for idx, doc_id in enumerate(ids):
                seen[doc_id] = idx

            keep = sorted(seen.values())

            ids = [ids[i] for i in keep]
            vectors = vectors[keep]

            if metadatas is not None:
                metadatas = [metadatas[i] for i in keep]

        vecs = vectors.astype(np.float32, copy=True)

        if self.metric == "cosine":
            vecs = self._normalize_cosine(vecs)

        metas = (
            [dict(meta) for meta in metadatas]
            if metadatas is not None
            else [{} for _ in ids]
        )

        if any(not isinstance(meta, dict) for meta in metas):
            raise ValueError("Cada elemento de metadatas debe ser un diccionario")

        if len(self.ids) == 0:
            self.ids = list(ids)
            self.vectors = vecs
            self.metadatas = metas
            self.id_to_idx = {
                doc_id: i for i, doc_id in enumerate(self.ids)
            }
            return

        for doc_id, vec, meta in zip(ids, vecs, metas):
            if doc_id in self.id_to_idx:
                idx = self.id_to_idx[doc_id]
                self.vectors[idx] = vec
                self.metadatas[idx] = meta

            else:
                new_idx = len(self.ids)

                self.ids.append(doc_id)
                self.id_to_idx[doc_id] = new_idx
                self.vectors = np.vstack([self.vectors, vec])
                self.metadatas.append(meta)

    def query(
        self,
        vector: np.ndarray,
        k: int = 10,
        where: Optional[dict[str, Any]] = None,
    ) -> list[Hit]:

        if not isinstance(k, (int, np.integer)) or k <= 0:
            raise ValueError(f"k debe ser un entero positivo, recibido {k}")

        q_vec = np.asarray(vector, dtype=np.float32)

        if q_vec.ndim != 1:
            raise ValueError(
                f"El vector de consulta debe ser 1D, encontrado ndim={q_vec.ndim}"
            )

        if q_vec.size == 0:
            raise ValueError("El vector de consulta no puede estar vacío")

        if not np.isfinite(q_vec).all():
            raise ValueError("vector de consulta contiene NaN o Inf")

        if self.dim > 0 and q_vec.shape[0] != self.dim:
            raise ValueError(
                f"Dimensión de consulta incompatible: esperado {self.dim}, "
                f"encontrado {q_vec.shape[0]}"
            )

        if self.metric == "cosine":
            q_norm = np.linalg.norm(q_vec)

            if q_norm <= 0:
                raise ValueError(
                    "El vector de consulta no puede tener norma cero "
                    "con la métrica cosine"
                )

            q_vec = q_vec / q_norm

        if len(self.ids) == 0:
            return []

        if where:
            candidate_indices = [
                i
                for i, meta in enumerate(self.metadatas)
                if matches_filter(meta, where)
            ]

            if not candidate_indices:
                return []

            candidate_vecs = self.vectors[candidate_indices]

        else:
            candidate_indices = list(range(len(self.ids)))
            candidate_vecs = self.vectors

        scores = self._calculate_scores(candidate_vecs, q_vec)

        n_res = min(k, len(candidate_indices))

        if n_res == len(candidate_indices):
            top_k_local_sorted = np.argsort(-scores, kind="stable")

        else:
            top_k_local = np.argpartition(
                -scores, n_res - 1
            )[:n_res]

            top_k_local_sorted = top_k_local[
                np.argsort(-scores[top_k_local], kind="stable")
            ]

        hits = []

        for local_i in top_k_local_sorted:
            orig_idx = candidate_indices[local_i]

            hits.append(
                Hit(
                    doc_id=self.ids[orig_idx],
                    score=float(scores[local_i]),
                    metadata=self.metadatas[orig_idx],
                )
            )

        return hits

    def get(self, ids: list[str]) -> list[Optional[dict[str, Any]]]:
        results = []

        for doc_id in ids:
            idx = self.id_to_idx.get(doc_id)

            if idx is not None:
                results.append(
                    {
                        "doc_id": doc_id,
                        "vector": self.vectors[idx].copy(),
                        "metadata": self.metadatas[idx],
                    }
                )

            else:
                results.append(None)

        return results

    def delete(self, ids: list[str]) -> None:
        to_delete = set(ids)

        keep_indices = [
            i
            for i, doc_id in enumerate(self.ids)
            if doc_id not in to_delete
        ]

        if len(keep_indices) == len(self.ids):
            return

        if len(keep_indices) == 0:
            self.create(self.dim, metric=self.metric)
            return

        self.ids = [self.ids[i] for i in keep_indices]
        self.vectors = self.vectors[keep_indices]
        self.metadatas = [self.metadatas[i] for i in keep_indices]

        self.id_to_idx = {
            doc_id: i for i, doc_id in enumerate(self.ids)
        }

    def count(self) -> int:
        return len(self.ids)

    def save(self, path: Path | str) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)

        np.save(path / "vectors.npy", self.vectors)

        state = {
            "dim": self.dim,
            "metric": self.metric,
            "ids": self.ids,
            "metadatas": self.metadatas,
        }

        with open(path / "state.json", "w", encoding="utf-8") as f:
            json.dump(state, f, ensure_ascii=False)

    def load(self, path: Path | str) -> None:
        path = Path(path)

        vectors = np.load(path / "vectors.npy", allow_pickle=False)

        with open(path / "state.json", "r", encoding="utf-8") as f:
            state = json.load(f)

        dim = state.get("dim")
        metric = self._normalize_metric(state.get("metric", "cosine"))
        ids = state.get("ids")
        metadatas = state.get("metadatas")

        if not isinstance(dim, int) or dim < 0:
            raise ValueError(f"Dimensión inválida en state.json: {dim}")

        if not isinstance(ids, list):
            raise ValueError("El archivo state.json no contiene una lista válida de IDs")

        if not isinstance(metadatas, list):
            raise ValueError(
                "El archivo state.json no contiene una lista válida de metadatos"
            )

        if vectors.ndim != 2:
            raise ValueError(
                f"El archivo vectors.npy debe ser 2D, encontrado ndim={vectors.ndim}"
            )

        if vectors.shape[1] != dim:
            raise ValueError(
                f"Dimensión inconsistente: state.json indica {dim}, "
                f"vectors.npy contiene {vectors.shape[1]}"
            )

        if vectors.shape[0] != len(ids):
            raise ValueError(
                f"Número de vectores inconsistente: {vectors.shape[0]} "
                f"vectores y {len(ids)} IDs"
            )

        if len(ids) != len(metadatas):
            raise ValueError(
                f"Número de metadatos inconsistente: {len(metadatas)} "
                f"metadatos y {len(ids)} IDs"
            )

        if len(set(ids)) != len(ids):
            raise ValueError("El índice contiene IDs duplicados")

        if any(not isinstance(doc_id, str) or not doc_id for doc_id in ids):
            raise ValueError("El índice contiene IDs inválidos")

        if any(not isinstance(meta, dict) for meta in metadatas):
            raise ValueError("El índice contiene metadatos inválidos")

        vectors = np.asarray(vectors, dtype=np.float32)

        if not np.isfinite(vectors).all():
            raise ValueError("El índice contiene vectores NaN o infinitos")

        if len(ids) > 0 and dim <= 0:
            raise ValueError("Un índice con vectores debe tener dimensión positiva")

        if metric == "cosine" and len(ids) > 0:
            norms = np.linalg.norm(vectors, axis=1)

            if np.any(norms <= 0):
                raise ValueError(
                    "El índice contiene vectores de norma cero con métrica cosine"
                )

        self.dim = dim
        self.metric = metric
        self.ids = ids
        self.metadatas = metadatas
        self.vectors = vectors

        self.id_to_idx = {
            doc_id: i for i, doc_id in enumerate(self.ids)
        }
