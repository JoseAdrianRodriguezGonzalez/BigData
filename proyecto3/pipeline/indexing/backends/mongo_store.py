# Almacén vectorial basado en MongoDB Atlas Local
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np

from pipeline.indexing.schema import Hit
from pipeline.indexing.store_base import VectorStore


class MongoVectorStore(VectorStore):
    """Implementación de VectorStore sobre MongoDB Atlas con búsqueda vectorial."""

    METRIC_ALIASES = {
        "cos": "cosine",
        "cosine": "cosine",
        "ip": "dot",
        "dot": "dot",
        "inner_product": "dot",
        "l2": "euclidean",
        "euclidean": "euclidean",
    }

    MONGO_METRICS = {
        "cosine": "cosine",
        "dot": "dotProduct",
        "euclidean": "euclidean",
    }

    def __init__(
        self,
        uri: str | None = None,
        db_name: str = "proyecto3",
        collection_name: str = "reviews",
        index_name: str = "vector_index",
    ) -> None:
        self.uri = uri or os.environ.get(
            "MONGODB_URI",
            "mongodb://127.0.0.1:27017/?directConnection=true",
        )
        print(collection_name)
        self.db_name = db_name
        self.collection_name = collection_name
        self.index_name = index_name

        self.dim: int = 0
        self.metric: str = "cosine"

        self._client: Any = None
        self._db: Any = None
        self._col: Any = None

    # ---------------------------------------------------------
    # Validaciones internas
    # ---------------------------------------------------------

    @classmethod
    def _normalize_metric(cls, metric: str) -> str:
        if not isinstance(metric, str):
            raise TypeError("metric debe ser una cadena.")

        key = metric.strip().lower()

        if key not in cls.METRIC_ALIASES:
            raise ValueError(
                f"Métrica no soportada: {metric!r}. "
                f"Métricas disponibles: {list(cls.METRIC_ALIASES)}"
            )

        return cls.METRIC_ALIASES[key]

    @staticmethod
    def _validate_dim(dim: int) -> int:
        if isinstance(dim, bool) or not isinstance(dim, (int, np.integer)):
            raise TypeError("dim debe ser un entero positivo.")

        if dim <= 0:
            raise ValueError("dim debe ser un entero positivo.")

        return int(dim)

    @staticmethod
    def _validate_vectors(vectors: np.ndarray) -> np.ndarray:
        try:
            vectors = np.asarray(vectors, dtype=np.float32)
        except (TypeError, ValueError) as exc:
            raise ValueError("vectors debe contener valores numéricos.") from exc

        if vectors.ndim != 2:
            raise ValueError(
                f"vectors debe ser 2D, encontrado ndim={vectors.ndim}"
            )

        if vectors.shape[1] == 0:
            raise ValueError("vectors debe tener al menos una dimensión.")

        if not np.isfinite(vectors).all():
            raise ValueError("vectors contiene valores NaN o infinitos.")

        return vectors

    @staticmethod
    def _validate_ids(ids: list[str]) -> list[str]:
        if not isinstance(ids, (list, tuple)):
            raise TypeError("ids debe ser una lista o tupla.")

        clean_ids = list(ids)

        for doc_id in clean_ids:
            if not isinstance(doc_id, str) or not doc_id.strip():
                raise ValueError("Todos los IDs deben ser cadenas no vacías.")

        return clean_ids

    def _validate_cosine_vectors(self, vectors: np.ndarray) -> None:
        if self.metric == "cosine" and len(vectors):
            norms = np.linalg.norm(vectors, axis=1)

            if np.any(norms == 0):
                raise ValueError(
                    "No se permiten vectores de norma cero "
                    "con la métrica cosine."
                )

    def _get_collection(self) -> Any:
        if self._col is None:
            try:
                import pymongo
            except ImportError as exc:
                raise ImportError(
                    "El backend 'mongo' requiere 'pymongo'. "
                    "Instalar con: uv sync --group db"
                ) from exc

            self._client = pymongo.MongoClient(
                self.uri,
                serverSelectionTimeoutMS=3000,
            )
        self._db = self._client[self.db_name]
        self._col = self._db[self.collection_name]

        return self._col

    # ---------------------------------------------------------
    # Índice vectorial
    # ---------------------------------------------------------

    def _wait_for_index(self, col: Any, timeout: int) -> None:
        start = time.monotonic()

        while time.monotonic() - start < timeout:
            try:
                indexes = list(col.list_search_indexes(self.index_name))

                if indexes and indexes[0].get("queryable", False):
                    return

                if indexes and indexes[0].get("status") == "FAILED":
                    raise RuntimeError(
                        f"MongoDB reportó un fallo al crear "
                        f"el índice '{self.index_name}'."
                    )

            except RuntimeError:
                raise
            except Exception:
                pass

            time.sleep(1)

        raise TimeoutError(
            f"El índice vectorial '{self.index_name}' "
            f"no estuvo disponible tras {timeout} segundos."
        )

    def create(
        self,
        dim: int,
        metric: str = "cosine",
        timeout: int = 15,
    ) -> None:
        dim = self._validate_dim(dim)
        metric = self._normalize_metric(metric)

        if isinstance(timeout, bool) or not isinstance(timeout, int) or timeout <= 0:
            raise ValueError("timeout debe ser un entero positivo.")

        self.dim = dim
        self.metric = metric
        col = self._get_collection()
        if self.collection_name not in self._db.list_collection_names():
            try:
                self._db.create_collection(self.collection_name)
            except Exception:
            # Puede haber sido creada concurrentemente.
                if self.collection_name not in self._db.list_collection_names():
                    raise
        mongo_metric = self.MONGO_METRICS[metric]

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

        # Comprobar si ya existe el índice.
        try:
            existing_indexes = list(col.list_search_indexes())
        except Exception as exc:
            raise RuntimeError(
                f"Error al listar índices de búsqueda en MongoDB: {exc}"
            ) from exc

        existing_idx = next(
            (
                idx
                for idx in existing_indexes
                if idx.get("name") == self.index_name
            ),
            None,
        )

        if existing_idx:
            definition = existing_idx.get(
                "latestDefinition",
                existing_idx.get("definition", {}),
            )

            fields = definition.get("fields", [])

            vector_field = next(
                (
                    field
                    for field in fields
                    if field.get("type") == "vector"
                    and field.get("path") == "embedding"
                ),
                None,
            )

            if vector_field:
                existing_dim = vector_field.get("numDimensions")
                existing_metric = vector_field.get("similarity")

                if existing_dim is not None and existing_dim != dim:
                    raise ValueError(
                        f"Índice '{self.index_name}' incompatible: "
                        f"numDimensions={existing_dim} != {dim}."
                    )

                if (
                    existing_metric is not None
                    and existing_metric != mongo_metric
                ):
                    raise ValueError(
                        f"Índice '{self.index_name}' incompatible: "
                        f"similarity='{existing_metric}' != '{mongo_metric}'."
                    )

        else:
            try:
                col.create_search_index(model=index_model)
            except Exception as exc:
                raise RuntimeError(
                    f"No se pudo crear el índice vectorial en MongoDB Atlas: {exc}"
                ) from exc

        # Esperar tanto para índices nuevos como para índices existentes.
        self._wait_for_index(col, timeout)

    # ---------------------------------------------------------
    # Inserción y actualización
    # ---------------------------------------------------------

    def upsert(
        self,
        ids: list[str],
        vectors: np.ndarray,
        metadatas: list[dict[str, Any]] | None = None,
        batch_size: int = 1000,
    ) -> None:
        ids = self._validate_ids(ids)
        vectors = self._validate_vectors(vectors)

        if isinstance(batch_size, bool) or not isinstance(batch_size, int):
            raise TypeError("batch_size debe ser un entero positivo.")

        if batch_size <= 0:
            raise ValueError("batch_size debe ser un entero positivo.")

        if len(ids) != vectors.shape[0]:
            raise ValueError(
                f"Discrepancia: {len(ids)} IDs y "
                f"{vectors.shape[0]} vectores."
            )

        if metadatas is not None:
            if not isinstance(metadatas, (list, tuple)):
                raise TypeError("metadatas debe ser una lista o tupla.")

            if len(metadatas) != len(ids):
                raise ValueError(
                    f"Discrepancia: {len(ids)} IDs y "
                    f"{len(metadatas)} metadatas."
                )

            for metadata in metadatas:
                if not isinstance(metadata, dict):
                    raise TypeError("Cada metadata debe ser un diccionario.")

        if self.dim == 0 and vectors.shape[0] > 0:
            self.dim = vectors.shape[1]

        elif vectors.shape[1] != self.dim:
            raise ValueError(
                f"Dimensión incompatible: esperado {self.dim}, "
                f"encontrado {vectors.shape[1]}."
            )

        self._validate_cosine_vectors(vectors)

        if not ids:
            return

        # Si hay IDs repetidos, prevalece la última aparición.
        if len(set(ids)) < len(ids):
            last_positions: dict[str, int] = {}

            for index, doc_id in enumerate(ids):
                last_positions[doc_id] = index

            keep = sorted(last_positions.values())

            ids = [ids[i] for i in keep]
            vectors = vectors[keep]

            if metadatas is not None:
                metadatas = [metadatas[i] for i in keep]

        col = self._get_collection()

        try:
            import pymongo
        except ImportError as exc:
            raise ImportError(
                "El backend 'mongo' requiere 'pymongo'."
            ) from exc

        for start in range(0, len(ids), batch_size):
            end = min(start + batch_size, len(ids))
            operations = []

            for i in range(start, end):
                doc_id = ids[i]

                document = {
                    "_id": doc_id,
                    "embedding": vectors[i].tolist(),
                }

                if metadatas is not None:
                    clean_metadata = {
                        key: value
                        for key, value in metadatas[i].items()
                        if key not in ("_id", "embedding")
                    }
                    document.update(clean_metadata)

                operations.append(
                    pymongo.ReplaceOne(
                        {"_id": doc_id},
                        document,
                        upsert=True,
                    )
                )

            if operations:
                col.bulk_write(operations, ordered=False)

    # ---------------------------------------------------------
    # Búsqueda vectorial
    # ---------------------------------------------------------

    def query(
        self,
        query_vector: np.ndarray,
        k: int = 10,
        where: dict[str, Any] | None = None,
        exact: bool = False,
    ) -> list[Hit]:

        if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or k <= 0:
            raise ValueError("k debe ser un entero positivo.")

        try:
            query_vector = np.asarray(query_vector, dtype=np.float32)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "El vector de consulta debe contener valores numéricos."
            ) from exc

        if query_vector.ndim != 1:
            raise ValueError(
                f"El vector de consulta debe ser 1D, "
                f"encontrado ndim={query_vector.ndim}."
            )

        if query_vector.size == 0:
            raise ValueError("El vector de consulta no puede estar vacío.")

        if not np.isfinite(query_vector).all():
            raise ValueError(
                "El vector de consulta contiene valores NaN o Inf."
            )

        if self.dim > 0 and query_vector.shape[0] != self.dim:
            raise ValueError(
                f"Dimensión de consulta incompatible: esperado {self.dim}, "
                f"encontrado {query_vector.shape[0]}."
            )

        if self.metric == "cosine" and np.linalg.norm(query_vector) == 0:
            raise ValueError(
                "El vector de consulta no puede tener norma cero "
                "con la métrica cosine."
            )

        if where is not None and not isinstance(where, dict):
            raise TypeError("where debe ser un diccionario o None.")

        col = self._get_collection()

        # Traducir filtros a sintaxis de MongoDB Atlas.
        clauses = []

        if where:
            for field, condition in where.items():

                if field == "polarity":
                    if isinstance(condition, dict) and "$gte" in condition:
                        clauses.append({
                            "polarity": {
                                "$gte": condition["$gte"]
                            }
                        })

                    elif isinstance(condition, (int, float)) and not isinstance(
                        condition, bool
                    ):
                        clauses.append({
                            "polarity": {"$eq": condition}
                        })

                    else:
                        clauses.append({"polarity": condition})

                elif isinstance(condition, (list, set, tuple)):
                    clauses.append({
                        field: {"$in": list(condition)}
                    })

                elif isinstance(condition, dict):
                    clauses.append({field: condition})

                else:
                    clauses.append({
                        field: {"$eq": condition}
                    })

        filter_doc: dict[str, Any] = {}

        if len(clauses) == 1:
            filter_doc = clauses[0]

        elif len(clauses) > 1:
            filter_doc = {"$and": clauses}

        vector_search_stage: dict[str, Any] = {
            "index": self.index_name,
            "path": "embedding",
            "queryVector": query_vector.tolist(),
            "limit": int(k),
        }

        if exact:
            vector_search_stage["exact"] = True
        else:
            vector_search_stage["numCandidates"] = max(int(k) * 15, 100)

        if filter_doc:
            vector_search_stage["filter"] = filter_doc

        pipeline = [
            {"$vectorSearch": vector_search_stage},
            {"$addFields": {"score": {"$meta": "vectorSearchScore"}}},
            {"$project": {"embedding": 0}},
        ]

        cursor = col.aggregate(pipeline)

        hits = []

        for document in cursor:
            doc_id = str(document.pop("_id"))
            score = float(document.pop("score", 0.0))
            document.pop("embedding", None)

            hits.append(
                Hit(
                    doc_id=doc_id,
                    score=score,
                    metadata=document,
                )
            )

        return hits

    # ---------------------------------------------------------
    # Recuperación, eliminación y conteo
    # ---------------------------------------------------------

    def get(self, ids: list[str]) -> list[dict[str, Any] | None]:
        ids = self._validate_ids(ids)

        if not ids:
            return []

        col = self._get_collection()
        cursor = col.find({"_id": {"$in": ids}})

        id_map: dict[str, dict[str, Any]] = {}

        for document in cursor:
            doc_id = str(document.pop("_id"))
            vector = document.pop("embedding", None)

            id_map[doc_id] = {
                "doc_id": doc_id,
                "vector": (
                    np.array(vector, dtype=np.float32)
                    if vector is not None
                    else None
                ),
                "metadata": document,
            }

        return [id_map.get(doc_id) for doc_id in ids]

    def delete(self, ids: list[str]) -> None:
        ids = self._validate_ids(ids)

        if not ids:
            return

        col = self._get_collection()
        col.delete_many({"_id": {"$in": ids}})

    def count(self) -> int:
        col = self._get_collection()
        return col.count_documents({})

    # ---------------------------------------------------------
    # Persistencia de configuración
    # ---------------------------------------------------------

    def save(self, path: Path | str) -> None:
        # Guarda configuración y conexión, no vuelca la base de datos.
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)

        info = {
            "backend": "mongo",
            "uri": self.uri,
            "db_name": self.db_name,
            "collection_name": self.collection_name,
            "index_name": self.index_name,
            "dim": self.dim,
            "metric": self.metric,
        }

        with open(
            path / "mongo_meta.json",
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(info, file, indent=2)

    def load(self, path: Path | str) -> None:
        # Recupera configuración y reinicia los clientes.
        path = Path(path)

        with open(
            path / "mongo_meta.json",
            "r",
            encoding="utf-8",
        ) as file:
            info = json.load(file)

        if not isinstance(info, dict):
            raise ValueError("El archivo mongo_meta.json no contiene un objeto válido.")

        if info.get("backend") != "mongo":
            raise ValueError("El archivo no corresponde al backend MongoDB.")

        dim = info.get("dim", 0)

        if dim != 0:
            dim = self._validate_dim(dim)

        metric = self._normalize_metric(
            info.get("metric", "cosine")
        )

        self.uri = info.get("uri", self.uri)
        self.db_name = info.get("db_name", self.db_name)
        self.collection_name = info.get(
            "collection_name",
            self.collection_name,
        )
        self.index_name = info.get("index_name", self.index_name)

        self.dim = dim
        self.metric = metric

        self._client = None
        self._db = None
        self._col = None
