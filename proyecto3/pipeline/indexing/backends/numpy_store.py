#Almacén vectorial exacto basado en NumPy (Línea base sin dependencias)
from pathlib import Path
from typing import Any, Optional
import json
import numpy as np

from pipeline.indexing.store_base import VectorStore
from pipeline.indexing.schema import Hit, matches_filter


class NumpyVectorStore(VectorStore):
    # Implementación pura en NumPy para búsqueda exacta (Ground Truth de Recall)

    def __init__(self) -> None:
        self.dim: int = 0
        self.metric: str = "cosine"
        self.ids: list[str] = []
        self.id_to_idx: dict[str, int] = {}
        self.vectors: np.ndarray = np.empty((0, 0), dtype=np.float32)
        self.metadatas: list[dict[str, Any]] = []

    def create(self, dim: int, metric: str = "cosine") -> None:
        self.dim = dim
        self.metric = metric
        self.ids = []
        self.id_to_idx = {}
        self.vectors = np.empty((0, dim), dtype=np.float32)
        self.metadatas = []

    def upsert(
        self,
        ids: list[str],
        vectors: np.ndarray,
        metadatas: Optional[list[dict[str, Any]]] = None,
    ) -> None:
        if vectors.ndim != 2:
            raise ValueError(f"vectors debe ser 2D, encontrado ndim={vectors.ndim}")
        if len(ids) != vectors.shape[0]:
            raise ValueError(
                f"Discrepancia: {len(ids)} ids y {vectors.shape[0]} vectores"
            )
        if metadatas is not None and len(metadatas) != len(ids):
            raise ValueError(
                f"Discrepancia: {len(ids)} ids y {len(metadatas)} metadatas"
            )
        if not np.isfinite(vectors).all():
            raise ValueError("vectors contiene valores NaN o infinitos")

        if self.dim == 0:
            self.dim = vectors.shape[1]
        elif vectors.shape[1] != self.dim:
            raise ValueError(
                f"Dimensión incompatible: esperado {self.dim}, encontrado {vectors.shape[1]}"
            )

        # Política consistente: si hay IDs repetidos en el lote, prevalece el último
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
            norms = np.linalg.norm(vecs, axis=1, keepdims=True)
            norms[norms == 0] = 1e-12
            vecs = vecs / norms

        metas = list(metadatas) if metadatas is not None else [{} for _ in ids]

        if len(self.ids) == 0:
            self.ids = list(ids)
            self.vectors = vecs
            self.metadatas = metas
            self.id_to_idx = {doc_id: i for i, doc_id in enumerate(self.ids)}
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
        self, vector: np.ndarray, k: int = 10, where: Optional[dict[str, Any]] = None
    ) -> list[Hit]:
        if k <= 0:
            raise ValueError(f"k debe ser un entero positivo, recibido {k}")
        if not np.isfinite(vector).all():
            raise ValueError("vector de consulta contiene NaN o Inf")

        q_vec = vector.astype(np.float32).flatten()
        if self.dim > 0 and q_vec.shape[0] != self.dim:
            raise ValueError(
                f"Dimensión de consulta incompatible: esperado {self.dim}, encontrado {q_vec.shape[0]}"
            )

        if len(self.ids) == 0:
            return []

        if self.metric == "cosine":
            q_norm = np.linalg.norm(q_vec)
            if q_norm > 0:
                q_vec = q_vec / q_norm

        if where:
            candidate_indices = [
                i
                for i, meta in enumerate(self.metadatas)
                if matches_filter(meta, where)
            ]
            if not candidate_indices:
                return []
            candidate_vecs = self.vectors[candidate_indices]
            scores = np.dot(candidate_vecs, q_vec)

            n_res = min(k, len(candidate_indices))
            if n_res == len(candidate_indices):
                top_k_local_sorted = np.argsort(-scores)
            else:
                top_k_local = np.argpartition(-scores, n_res - 1)[:n_res]
                top_k_local_sorted = top_k_local[np.argsort(-scores[top_k_local])]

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
        else:
            scores = np.dot(self.vectors, q_vec)
            n_res = min(k, len(self.ids))
            if n_res == len(self.ids):
                top_k_sorted = np.argsort(-scores)
            else:
                top_k_idx = np.argpartition(-scores, n_res - 1)[:n_res]
                top_k_sorted = top_k_idx[np.argsort(-scores[top_k_idx])]

            hits = []
            for idx in top_k_sorted:
                hits.append(
                    Hit(
                        doc_id=self.ids[idx],
                        score=float(scores[idx]),
                        metadata=self.metadatas[idx],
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
            i for i, doc_id in enumerate(self.ids) if doc_id not in to_delete
        ]
        if len(keep_indices) == len(self.ids):
            return

        if len(keep_indices) == 0:
            self.create(self.dim, metric=self.metric)
            return

        self.ids = [self.ids[i] for i in keep_indices]
        self.vectors = self.vectors[keep_indices]
        self.metadatas = [self.metadatas[i] for i in keep_indices]
        self.id_to_idx = {doc_id: i for i, doc_id in enumerate(self.ids)}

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
        self.vectors = np.load(path / "vectors.npy")
        with open(path / "state.json", "r", encoding="utf-8") as f:
            state = json.load(f)

        self.dim = state["dim"]
        self.metric = state["metric"]
        self.ids = state["ids"]
        self.metadatas = state["metadatas"]
        self.id_to_idx = {doc_id: i for i, doc_id in enumerate(self.ids)}
