#Almacén vectorial basado en MongoDB Atlas Local
import os
import time
from pathlib import Path
from typing import Any

import numpy as np

from pipeline.indexing.schema import Hit
from pipeline.indexing.store_base import VectorStore


class MongoVectorStore(VectorStore):
    # Implementación sobre MongoDB Atlas Local con soporte de búsqueda vectorial

    def __init__(
        self,
        uri: str | None = None,
        db_name: str = "proyecto3",
        collection_name: str = "reviews",
        index_name: str = "vector_index",
    ) -> None:
        self.uri = uri or os.environ.get(
            "MONGODB_URI", "mongodb://127.0.0.1:27017/?directConnection=true"
        )
        self.db_name = db_name
        self.collection_name = collection_name
        self.index_name = index_name
        self.dim: int = 0
        self.metric: str = "cosine"
        self._client: Any = None
        self._db: Any = None
        self._col: Any = None

    def _get_collection(self) -> Any:
        if self._col is None:
            try:
                import pymongo
            except ImportError as e:
                raise ImportError(
                    "El backend 'mongo' requiere 'pymongo'. Instalar con: uv sync --group db"
                ) from e
            self._client = pymongo.MongoClient(self.uri, serverSelectionTimeoutMS=3000)
            self._db = self._client[self.db_name]
            self._col = self._db[self.collection_name]
        return self._col

    def create(self, dim: int, metric: str = "cosine", timeout: int = 15) -> None:
        self.dim = dim
        self.metric = metric.lower()
        col = self._get_collection()

        similarity_map = {
            "cosine": "cosine",
            "dot": "dotProduct",
            "euclidean": "euclidean",
        }
        mongo_metric = similarity_map.get(self.metric, "cosine")

        index_model = {
            "name": self.index_name,
            "type": "vectorSearch",
            "definition": {
                "fields": [
                    {
                        "type": "vector",
                        "path": "embedding",
                        "numDimensions": dim,
                        "similarity": mongo_metric,
                    },
                    {"type": "filter", "path": "town_id"},
                    {"type": "filter", "path": "type"},
                    {"type": "filter", "path": "polarity"},
                ]
            },
        }

        # Detectar índice existente y validar compatibilidad de configuración
        existing_idx = None
        try:
            for idx in col.list_search_indexes():
                if isinstance(idx, dict) and idx.get("name") == self.index_name:
                    existing_idx = idx
                    break
        except Exception as e:
            raise RuntimeError(
                f"Error al listar índices de búsqueda en MongoDB: {e}"
            ) from e

        if existing_idx:
            defn = existing_idx.get(
                "latestDefinition", existing_idx.get("definition", {})
            )
            fields = defn.get("fields", [])
            vec_field = next(
                (
                    f
                    for f in fields
                    if f.get("type") == "vector" or f.get("path") == "embedding"
                ),
                None,
            )
            if vec_field:
                exist_dim = vec_field.get("numDimensions")
                exist_sim = vec_field.get("similarity")
                if exist_dim is not None and exist_dim != dim:
                    raise ValueError(
                        f"Índice '{self.index_name}' incompatible: numDimensions={exist_dim} != {dim}"
                    )
                if exist_sim is not None and exist_sim != mongo_metric:
                    raise ValueError(
                        f"Índice '{self.index_name}' incompatible: similarity='{exist_sim}' != '{mongo_metric}'"
                    )
        else:
            try:
                col.create_search_index(model=index_model)
            except Exception as e:
                raise RuntimeError(
                    f"No se pudo crear el índice vectorial en MongoDB Atlas: {e}"
                ) from e

            # Esperar a que el índice esté disponible para consultas o fallar explícitamente
            timeout = 15
            t_start = time.time()
            ready = False
            while time.time() - t_start < timeout:
                try:
                    indexes = list(col.list_search_indexes(self.index_name))
                    if indexes and indexes[0].get("queryable"):
                        ready = True
                        break
                except Exception:
                    pass
                time.sleep(1)

            if not ready:
                raise TimeoutError(
                    f"El índice vectorial '{self.index_name}' no estuvo disponible tras {timeout}s"
                )

    def upsert(
        self,
        ids: list[str],
        vectors: np.ndarray,
        metadatas: list[dict[str, Any]] | None = None,
        batch_size: int = 1000,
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

        col = self._get_collection()
        import pymongo

        total = len(ids)
        for start in range(0, total, batch_size):
            end = min(start + batch_size, total)
            operations = []
            for i in range(start, end):
                doc_id = ids[i]
                vec_list = vectors[i].tolist()
                doc = {"_id": doc_id, "embedding": vec_list}
                if metadatas and i < len(metadatas):
                    # Proteger _id y embedding contra sobrescritura accidental por metadatos
                    m_clean = {
                        k: v
                        for k, v in metadatas[i].items()
                        if k not in ("_id", "embedding")
                    }
                    doc.update(m_clean)
                operations.append(pymongo.ReplaceOne({"_id": doc_id}, doc, upsert=True))
            if operations:
                col.bulk_write(operations, ordered=False)

    def query(
        self,
        query_vector: np.ndarray,
        k: int = 10,
        where: dict[str, Any] | None = None,
        exact: bool = False,
    ) -> list[Hit]:
        if k <= 0:
            raise ValueError(f"k debe ser un entero positivo, recibido {k}")
        if not np.isfinite(query_vector).all():
            raise ValueError("vector de consulta contiene NaN o Inf")

        q_vec = query_vector.astype(np.float32).flatten()
        if self.dim > 0 and q_vec.shape[0] != self.dim:
            raise ValueError(
                f"Dimensión de consulta incompatible: esperado {self.dim}, encontrado {q_vec.shape[0]}"
            )

        col = self._get_collection()
        if col.count_documents({}) == 0:
            return []

        vec_list = q_vec.tolist()

        # Traducir filtros a sintaxis estándar de MongoDB Atlas
        clauses = []
        if where:
            for field, cond in where.items():
                if field == "polarity":
                    if isinstance(cond, dict) and "$gte" in cond:
                        clauses.append({"polarity": {"$gte": int(cond["$gte"])}})
                    elif isinstance(cond, (int, float)):
                        clauses.append({"polarity": {"$eq": int(cond)}})
                    else:
                        clauses.append({"polarity": cond})
                elif isinstance(cond, (list, set, tuple)):
                    clauses.append({field: {"$in": list(cond)}})
                elif isinstance(cond, dict):
                    clauses.append({field: cond})
                else:
                    clauses.append({field: {"$eq": cond}})

        filter_doc: dict[str, Any] = {}
        if len(clauses) == 1:
            filter_doc = clauses[0]
        elif len(clauses) > 1:
            filter_doc = {"$and": clauses}

        vector_search_stage: dict[str, Any] = {
            "index": self.index_name,
            "path": "embedding",
            "queryVector": vec_list,
            "limit": k,
        }
        if exact:
            vector_search_stage["exact"] = True
        else:
            vector_search_stage["numCandidates"] = max(k * 15, 100)

        if filter_doc:
            vector_search_stage["filter"] = filter_doc

        pipeline = [
            {"$vectorSearch": vector_search_stage},
            {"$addFields": {"score": {"$meta": "vectorSearchScore"}}},
            {"$project": {"embedding": 0}},
        ]

        cursor = col.aggregate(pipeline)
        hits = []
        for doc in cursor:
            doc_id = str(doc.pop("_id"))
            score = float(doc.pop("score", 0.0))
            doc.pop("embedding", None)
            hits.append(Hit(doc_id=doc_id, score=score, metadata=doc))
        return hits

    def get(self, ids: list[str]) -> list[dict[str, Any] | None]:
        col = self._get_collection()
        cursor = col.find({"_id": {"$in": ids}})
        id_map: dict[str, dict[str, Any]] = {}
        for doc in cursor:
            doc_id = str(doc.pop("_id"))
            vec = doc.pop("embedding", None)
            id_map[doc_id] = {
                "doc_id": doc_id,
                "vector": np.array(vec, dtype=np.float32) if vec is not None else None,
                "metadata": doc,
            }
        return [id_map.get(i) for i in ids]

    def delete(self, ids: list[str]) -> None:
        col = self._get_collection()
        col.delete_many({"_id": {"$in": ids}})

    def count(self) -> int:
        col = self._get_collection()
        return col.count_documents({})

    def save(self, path: Path | str) -> None:
        # Guarda la configuración de conexión y metadatos del índice (no vuelca la base completa)
        p = Path(path)
        p.mkdir(parents=True, exist_ok=True)
        import json

        info = {
            "backend": "mongo",
            "uri": self.uri,
            "db_name": self.db_name,
            "collection_name": self.collection_name,
            "dim": self.dim,
            "metric": self.metric,
        }
        with open(p / "mongo_meta.json", "w", encoding="utf-8") as f:
            json.dump(info, f, indent=2)

    def load(self, path: Path | str) -> None:
        # Carga la configuración de conexión y reinicia los clientes para reconexión limpia
        p = Path(path)
        import json

        with open(p / "mongo_meta.json", "r", encoding="utf-8") as f:
            info = json.load(f)
        self.uri = info.get("uri", self.uri)
        self.db_name = info.get("db_name", self.db_name)
        self.collection_name = info.get("collection_name", self.collection_name)
        self.dim = info.get("dim", self.dim)
        self.metric = info.get("metric", self.metric)
        self._client = None
        self._db = None
        self._col = None
