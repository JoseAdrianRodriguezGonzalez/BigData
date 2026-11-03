#Almacén vectorial basado en Faiss (Exacto y HNSW)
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
    # Soporta IndexFlatIP (exacto) e IndexHNSWFlat (aproximado)

    def __init__(
        self,
        index_type: str = "hnsw",
        m: int = 32,
        ef_construction: int = 200,
        ef_search: int = 64,
        fallback_threshold_ratio: float = 0.05,
    ) -> None:
        if faiss is None:
            raise ImportError("El paquete 'faiss-cpu' no está instalado en el entorno.")

        self.index_type = index_type.lower()
        self.m = m
        self.ef_construction = ef_construction
        self.ef_search = ef_search
        self.fallback_threshold_ratio = fallback_threshold_ratio

        self.dim: int = 0
        self.metric: str = "cosine"
        self.index: Optional[faiss.Index] = None
        self.ids: list[str] = []
        self.id_to_idx: dict[str, int] = {}
        self.metadatas: list[dict[str, Any]] = []

    def create(self, dim: int, metric: str = "cosine") -> None:
        self.dim = dim
        self.metric = metric.lower()
        self.ids = []
        self.id_to_idx = {}
        self.metadatas = []

        use_l2 = self.metric in ("l2", "euclidean")
        if self.index_type == "flat":
            self.index = faiss.IndexFlatL2(dim) if use_l2 else faiss.IndexFlatIP(dim)
        elif self.index_type == "hnsw":
            faiss_metric = faiss.METRIC_L2 if use_l2 else faiss.METRIC_INNER_PRODUCT
            self.index = faiss.IndexHNSWFlat(dim, self.m, faiss_metric)
            self.index.hnsw.efConstruction = self.ef_construction
            self.index.hnsw.efSearch = self.ef_search
        else:
            raise ValueError(
                f"Tipo de índice no soportado: '{self.index_type}'. Use 'flat' o 'hnsw'."
            )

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

        if self.index is None:
            self.create(vectors.shape[1], metric=self.metric)
        elif self.dim > 0 and vectors.shape[1] != self.dim:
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
            faiss.normalize_L2(vecs)

        metas = list(metadatas) if metadatas is not None else [{} for _ in ids]

        # Si algún ID ya existe, eliminarlo previamente para reemplazarlo limpiamente
        existing_to_remove = [doc_id for doc_id in ids if doc_id in self.id_to_idx]
        if existing_to_remove:
            self.delete(existing_to_remove)

        start_idx = len(self.ids)
        for i, (doc_id, meta) in enumerate(zip(ids, metas)):
            self.ids.append(doc_id)
            self.id_to_idx[doc_id] = start_idx + i
            self.metadatas.append(meta)

        self.index.add(vecs)

    def query(
        self, vector: np.ndarray, k: int = 10, where: Optional[dict[str, Any]] = None
    ) -> list[Hit]:
        if k <= 0:
            raise ValueError(f"k debe ser un entero positivo, recibido {k}")
        if not np.isfinite(vector).all():
            raise ValueError("vector de consulta contiene NaN o Inf")

        q_vec = vector.astype(np.float32).reshape(1, -1)
        if self.dim > 0 and q_vec.shape[1] != self.dim:
            raise ValueError(
                f"Dimensión de consulta incompatible: esperado {self.dim}, encontrado {q_vec.shape[1]}"
            )

        if self.index is None or len(self.ids) == 0:
            return []

        if self.metric == "cosine":
            faiss.normalize_L2(q_vec)

        if self.index_type == "hnsw" and hasattr(self.index, "hnsw"):
            self.index.hnsw.efSearch = self.ef_search

        if where:
            candidate_indices = [
                i
                for i, meta in enumerate(self.metadatas)
                if matches_filter(meta, where)
            ]
            n_cand = len(candidate_indices)
            if n_cand == 0:
                return []

            # Si el subconjunto filtrado es pequeño o flat, fallback exacto directo
            ratio = n_cand / len(self.ids)
            if (
                self.index_type == "flat"
                or ratio <= self.fallback_threshold_ratio
                or n_cand <= k
            ):
                vecs = np.zeros((n_cand, self.dim), dtype=np.float32)
                for i, idx in enumerate(candidate_indices):
                    self.index.reconstruct(idx, vecs[i])

                scores_exact = np.dot(vecs, q_vec.flatten())
                n_res = min(k, n_cand)
                if n_res == n_cand:
                    top_local_sorted = np.argsort(-scores_exact)
                else:
                    top_local = np.argpartition(-scores_exact, n_res - 1)[:n_res]
                    top_local_sorted = top_local[np.argsort(-scores_exact[top_local])]

                hits_exact = []
                for local_i in top_local_sorted:
                    orig_idx = candidate_indices[local_i]
                    hits_exact.append(
                        Hit(
                            doc_id=self.ids[orig_idx],
                            score=float(scores_exact[local_i]),
                            metadata=self.metadatas[orig_idx],
                        )
                    )
                return hits_exact

            search_k = min(len(self.ids), max(k * 20, 200))
            scores, indices = self.index.search(q_vec, search_k)
            scores = scores[0]
            indices = indices[0]

            hits = []
            for sc, idx in zip(scores, indices):
                if idx == -1 or idx >= len(self.ids):
                    continue
                meta = self.metadatas[idx]
                if matches_filter(meta, where):
                    hits.append(
                        Hit(doc_id=self.ids[idx], score=float(sc), metadata=meta)
                    )
                    if len(hits) == k:
                        break

            # Respaldo exacto si la aproximación no satisfizo el número k requerido
            if len(hits) < min(k, n_cand):
                vecs = np.zeros((n_cand, self.dim), dtype=np.float32)
                for i, idx in enumerate(candidate_indices):
                    self.index.reconstruct(idx, vecs[i])

                scores_exact = np.dot(vecs, q_vec.flatten())
                n_res = min(k, n_cand)
                if n_res == n_cand:
                    top_local_sorted = np.argsort(-scores_exact)
                else:
                    top_local = np.argpartition(-scores_exact, n_res - 1)[:n_res]
                    top_local_sorted = top_local[np.argsort(-scores_exact[top_local])]

                hits_exact = []
                for local_i in top_local_sorted:
                    orig_idx = candidate_indices[local_i]
                    hits_exact.append(
                        Hit(
                            doc_id=self.ids[orig_idx],
                            score=float(scores_exact[local_i]),
                            metadata=self.metadatas[orig_idx],
                        )
                    )
                return hits_exact

            return hits
        else:
            search_k = min(len(self.ids), k)
            scores, indices = self.index.search(q_vec, search_k)
            scores = scores[0]
            indices = indices[0]

            hits = []
            for sc, idx in zip(scores, indices):
                if idx == -1 or idx >= len(self.ids):
                    continue
                hits.append(
                    Hit(
                        doc_id=self.ids[idx],
                        score=float(sc),
                        metadata=self.metadatas[idx],
                    )
                )
            return hits

    def get(self, ids: list[str]) -> list[Optional[dict[str, Any]]]:
        results = []
        for doc_id in ids:
            idx = self.id_to_idx.get(doc_id)
            if idx is not None:
                vec = np.zeros(self.dim, dtype=np.float32)
                try:
                    self.index.reconstruct(idx, vec)
                except Exception:
                    vec = None
                results.append(
                    {
                        "doc_id": doc_id,
                        "vector": vec,
                        "metadata": self.metadatas[idx],
                    }
                )
            else:
                results.append(None)
        return results

    def delete(self, ids: list[str]) -> None:
        if self.index is None or len(self.ids) == 0:
            return

        to_delete = set(ids)
        keep_indices = [
            i for i, doc_id in enumerate(self.ids) if doc_id not in to_delete
        ]

        if len(keep_indices) == len(self.ids):
            return

        if len(keep_indices) == 0:
            self.create(self.dim, metric=self.metric)
            return

        # Reconstruir vectores restantes y regenerar el índice garantizando consistencia total
        rem_vecs = np.zeros((len(keep_indices), self.dim), dtype=np.float32)
        for new_i, old_i in enumerate(keep_indices):
            self.index.reconstruct(old_i, rem_vecs[new_i])

        saved_ids = [self.ids[i] for i in keep_indices]
        saved_metas = [self.metadatas[i] for i in keep_indices]

        self.create(self.dim, metric=self.metric)
        self.index.add(rem_vecs)
        self.ids = saved_ids
        self.metadatas = saved_metas
        self.id_to_idx = {doc_id: i for i, doc_id in enumerate(self.ids)}

    def count(self) -> int:
        return self.index.ntotal if self.index is not None else 0

    def save(self, path: Path | str) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)

        faiss.write_index(self.index, str(path / "faiss.index"))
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
        with open(path / "state.json", "w", encoding="utf-8") as f:
            json.dump(state, f, ensure_ascii=False)

    def load(self, path: Path | str) -> None:
        path = Path(path)
        self.index = faiss.read_index(str(path / "faiss.index"))
        with open(path / "state.json", "r", encoding="utf-8") as f:
            state = json.load(f)

        self.index_type = state["index_type"]
        self.dim = state["dim"]
        self.metric = state["metric"]
        self.m = state.get("m", 32)
        self.ef_construction = state.get("ef_construction", 200)
        self.ef_search = state.get("ef_search", 64)
        self.fallback_threshold_ratio = state.get("fallback_threshold_ratio", 0.05)
        self.ids = state["ids"]
        self.metadatas = state["metadatas"]
        self.id_to_idx = {doc_id: i for i, doc_id in enumerate(self.ids)}
