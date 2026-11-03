#Almacén vectorial basado en ChromaDB persistente
import json
from pathlib import Path
from typing import Any

import numpy as np

try:
    import chromadb
except ImportError:
    chromadb = None

from pipeline.indexing.schema import Hit
from pipeline.indexing.store_base import VectorStore
from pipeline.paths import STORAGE_DIR


class ChromaVectorStore(VectorStore):
    # Implementación sobre ChromaDB persistente local con métrica coseno

    def __init__(
        self,
        storage_dir: Path | str | None = None,
        collection_name: str = "p3_reviews",
    ) -> None:
        if chromadb is None:
            raise ImportError("El paquete 'chromadb' no está instalado en el entorno.")

        self.storage_dir = Path(storage_dir) if storage_dir else None
        self.collection_name = collection_name
        self.dim: int = 0
        self.metric: str = "cosine"
        self.client: chromadb.PersistentClient | None = None
        self.collection: Any | None = None

    def create(self, dim: int, metric: str = "cosine") -> None:
        self.dim = dim
        self.metric = metric.lower()
        if not self.storage_dir:
            self.storage_dir = STORAGE_DIR / "chroma_default"

        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=str(self.storage_dir))

        space_map = {
            "cosine": "cosine",
            "cos": "cosine",
            "ip": "ip",
            "dot": "ip",
            "inner_product": "ip",
            "l2": "l2",
            "euclidean": "l2",
        }
        space = space_map.get(self.metric, "cosine")

        # Reiniciar o crear colección configurando el espacio métrico exacto
        try:
            self.client.delete_collection(self.collection_name)
        except Exception:
            pass

        self.collection = self.client.create_collection(
            name=self.collection_name, metadata={"hnsw:space": space}
        )

    def upsert(
        self,
        ids: list[str],
        vectors: np.ndarray,
        metadatas: list[dict[str, Any]] | None = None,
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

        if self.collection is None:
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

        if metadatas is None:
            metadatas = [{} for _ in ids]

        clean_metas = []
        for m in metadatas:
            cm = {}
            for k, v in m.items():
                if isinstance(v, (int, float, str, bool)):
                    cm[k] = v
                elif v is not None:
                    cm[k] = str(v)
            clean_metas.append(cm)

        batch_size = 5000
        n = len(ids)
        vec_list = vectors.tolist() if isinstance(vectors, np.ndarray) else vectors

        for i in range(0, n, batch_size):
            end = min(n, i + batch_size)
            self.collection.upsert(
                ids=ids[i:end], embeddings=vec_list[i:end], metadatas=clean_metas[i:end]
            )

    def query(
        self, vector: np.ndarray, k: int = 10, where: dict[str, Any] | None = None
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

        if self.collection is None or self.collection.count() == 0:
            return []

        q_vec_list = q_vec.tolist()

        chroma_where = None
        if where:
            conditions = []
            for k_field, v_val in where.items():
                if k_field == "polarity":
                    if isinstance(v_val, dict) and "$gte" in v_val:
                        conditions.append({"polarity": {"$gte": int(v_val["$gte"])}})
                    elif isinstance(v_val, (int, float)):
                        conditions.append({"polarity": {"$eq": int(v_val)}})
                elif isinstance(v_val, (list, set, tuple)):
                    conditions.append({k_field: {"$in": list(v_val)}})
                else:
                    conditions.append({k_field: {"$eq": v_val}})

            if len(conditions) == 1:
                chroma_where = conditions[0]
            elif len(conditions) > 1:
                chroma_where = {"$and": conditions}

        results = self.collection.query(
            query_embeddings=[q_vec_list],
            n_results=min(k, self.collection.count()),
            where=chroma_where,
        )

        hits = []
        if (
            results
            and "ids" in results
            and results["ids"]
            and len(results["ids"][0]) > 0
        ):
            res_ids = results["ids"][0]
            distances = (
                results["distances"][0]
                if "distances" in results
                else [0.0] * len(res_ids)
            )
            metas = (
                results["metadatas"][0]
                if "metadatas" in results
                else [{}] * len(res_ids)
            )

            for doc_id, dist, meta in zip(res_ids, distances, metas):
                # Conversión según espacio métrico conservando el intervalo completo
                if self.metric in ("l2", "euclidean"):
                    sim_score = -float(dist)
                else:
                    sim_score = 1.0 - float(dist)
                hits.append(
                    Hit(doc_id=doc_id, score=sim_score, metadata=meta if meta else {})
                )

        return hits

    def get(self, ids: list[str]) -> list[dict[str, Any] | None]:
        if self.collection is None:
            return [None] * len(ids)
        res = self.collection.get(ids=ids, include=["embeddings", "metadatas"])
        id_map = {}
        for i, doc_id in enumerate(res["ids"]):
            id_map[doc_id] = {
                "doc_id": doc_id,
                "vector": np.array(res["embeddings"][i], dtype=np.float32)
                if res.get("embeddings") is not None
                else None,
                "metadata": res["metadatas"][i]
                if res.get("metadatas") is not None
                else {},
            }
        return [id_map.get(i) for i in ids]

    def delete(self, ids: list[str]) -> None:
        if self.collection is not None:
            self.collection.delete(ids=ids)

    def count(self) -> int:
        return self.collection.count() if self.collection is not None else 0

    def save(self, path: Path | str) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        meta = {
            "backend": "chroma",
            "dim": self.dim,
            "metric": self.metric,
            "collection_name": self.collection_name,
            "storage_dir": str(self.storage_dir),
        }
        with open(path / "chroma_meta.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

    def load(self, path: Path | str) -> None:
        path = Path(path)
        meta = {}
        meta_file = path / "chroma_meta.json"
        if meta_file.exists():
            with open(meta_file, "r", encoding="utf-8") as f:
                meta = json.load(f)
            self.dim = meta.get("dim", 0)
            self.metric = meta.get("metric", "cosine")
            self.collection_name = meta.get("collection_name", self.collection_name)

        self.storage_dir = path
        self.client = chromadb.PersistentClient(path=str(self.storage_dir))
        self.collection = self.client.get_collection(name=self.collection_name)
        coll_meta = self.collection.metadata or {}
        space = coll_meta.get("hnsw:space", "cosine")
        rev_map = {"cosine": "cosine", "ip": "dot", "l2": "euclidean"}
        if "metric" not in meta:
            self.metric = rev_map.get(space, "cosine")
