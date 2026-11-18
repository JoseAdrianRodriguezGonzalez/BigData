
# Almacén vectorial basado en ChromaDB persistente.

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
    """
    Implementación de VectorStore sobre ChromaDB persistente.

    Convención de puntuaciones:
        - cosine: similitud coseno.
        - dot: producto punto.
        - l2: distancia euclidiana negativa.

    Una puntuación mayor siempre representa un resultado mejor.
    """

    METRIC_ALIASES = {
        "cos": "cosine",
        "cosine": "cosine",
        "ip": "dot",
        "dot": "dot",
        "inner_product": "dot",
        "l2": "l2",
        "euclidean": "l2",
    }

    CHROMA_SPACES = {
        "cosine": "cosine",
        "dot": "ip",
        "l2": "l2",
    }

    def __init__(
        self,
        storage_dir: Path | str | None = None,
        collection_name: str = "p3_reviews",
    ) -> None:
        if chromadb is None:
            raise ImportError(
                "El paquete 'chromadb' no está instalado en el entorno."
            )

        if not isinstance(collection_name, str) or not collection_name.strip():
            raise ValueError("collection_name debe ser una cadena no vacía.")

        self.storage_dir = Path(storage_dir) if storage_dir else None
        self.collection_name = collection_name
        self.dim: int = 0
        self.metric: str = "cosine"

        self.client: Any | None = None
        self.collection: Any | None = None

    # ---------------------------------------------------------
    # Validaciones internas
    # ---------------------------------------------------------

    @classmethod
    def _normalize_metric(cls, metric: str) -> str:
        if not isinstance(metric, str):
            raise ValueError("La métrica debe ser una cadena.")

        normalized = metric.strip().lower()

        if normalized not in cls.METRIC_ALIASES:
            raise ValueError(
                f"Métrica no soportada: '{metric}'. "
                f"Métricas disponibles: {list(cls.METRIC_ALIASES)}"
            )

        return cls.METRIC_ALIASES[normalized]

    @staticmethod
    def _validate_vectors(vectors: np.ndarray) -> np.ndarray:
        try:
            vectors = np.asarray(vectors, dtype=np.float32)
        except (TypeError, ValueError) as exc:
            raise ValueError("No fue posible convertir vectors a float32.") from exc

        if vectors.ndim != 2:
            raise ValueError(
                f"vectors debe ser 2D, encontrado ndim={vectors.ndim}"
            )

        if vectors.shape[1] == 0:
            raise ValueError("Los vectores deben tener al menos una dimensión.")

        if not np.isfinite(vectors).all():
            raise ValueError("vectors contiene valores NaN o infinitos.")

        return vectors

    @staticmethod
    def _validate_query(vector: np.ndarray) -> np.ndarray:
        try:
            vector = np.asarray(vector, dtype=np.float32)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "No fue posible convertir el vector de consulta a float32."
            ) from exc

        if vector.ndim != 1:
            raise ValueError(
                f"El vector de consulta debe ser 1D, encontrado ndim={vector.ndim}"
            )

        if vector.size == 0:
            raise ValueError("El vector de consulta no puede estar vacío.")

        if not np.isfinite(vector).all():
            raise ValueError("El vector de consulta contiene valores NaN o Inf.")

        return vector

    @staticmethod
    def _validate_ids(ids: list[str]) -> None:
        if not isinstance(ids, list):
            raise ValueError("ids debe ser una lista.")

        if any(not isinstance(doc_id, str) or not doc_id.strip() for doc_id in ids):
            raise ValueError("Todos los IDs deben ser cadenas no vacías.")

    @staticmethod
    def _validate_metadatas(
        metadatas: list[dict[str, Any]] | None,
        n: int,
    ) -> list[dict[str, Any]]:
        if metadatas is None:
            return [{} for _ in range(n)]

        if len(metadatas) != n:
            raise ValueError(
                f"Discrepancia: {n} IDs y {len(metadatas)} metadatas."
            )

        clean_metas = []

        for metadata in metadatas:
            if not isinstance(metadata, dict):
                raise ValueError("Cada metadata debe ser un diccionario.")

            clean = {}

            for key, value in metadata.items():
                if not isinstance(key, str) or not key:
                    raise ValueError("Las claves de metadata deben ser cadenas.")

                if value is None:
                    continue

                if isinstance(value, np.generic):
                    value = value.item()

                if isinstance(value, bool):
                    clean[key] = value
                elif isinstance(value, int):
                    clean[key] = value
                elif isinstance(value, float):
                    if not np.isfinite(value):
                        raise ValueError(
                            f"Metadata '{key}' contiene un valor no finito."
                        )
                    clean[key] = value
                elif isinstance(value, str):
                    clean[key] = value
                else:
                    clean[key] = str(value)

            clean_metas.append(clean)

        return clean_metas

    def _validate_cosine_vectors(self, vectors: np.ndarray) -> None:
        if self.metric != "cosine":
            return

        norms = np.linalg.norm(vectors, axis=1)

        if np.any(norms <= 1e-12):
            raise ValueError(
                "No se permiten vectores de norma cero con la métrica cosine."
            )

    def _validate_cosine_query(self, vector: np.ndarray) -> None:
        if self.metric == "cosine":
            if np.linalg.norm(vector) <= 1e-12:
                raise ValueError(
                    "El vector de consulta no puede tener norma cero "
                    "con la métrica cosine."
                )

    def _ensure_client(self) -> None:
        if self.storage_dir is None:
            self.storage_dir = STORAGE_DIR / "chroma_default"

        self.storage_dir.mkdir(parents=True, exist_ok=True)

        if self.client is None:
            self.client = chromadb.PersistentClient(
                path=str(self.storage_dir)
            )

    def _convert_distance(self, distance: float) -> float:
        distance = float(distance)

        if not np.isfinite(distance):
            raise ValueError("ChromaDB devolvió una distancia no finita.")

        if self.metric in ("cosine", "dot"):
            return 1.0 - distance

        if self.metric == "l2":
            return -distance

        raise ValueError(f"Métrica interna desconocida: {self.metric}")

    # ---------------------------------------------------------
    # Creación
    # ---------------------------------------------------------

    def create(self, dim: int, metric: str = "cosine") -> None:
        if isinstance(dim, bool) or not isinstance(dim, int) or dim <= 0:
            raise ValueError("dim debe ser un entero positivo.")

        self.metric = self._normalize_metric(metric)
        self.dim = dim

        self._ensure_client()

        space = self.CHROMA_SPACES[self.metric]

        # Eliminar la colección anterior si ya existe.
        try:
            self.client.delete_collection(name=self.collection_name)
        except chromadb.errors.NotFoundError:
            pass

        self.collection = self.client.create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": space},
        )

    # ---------------------------------------------------------
    # Inserción y actualización
    # ---------------------------------------------------------

    def upsert(
        self,
        ids: list[str],
        vectors: np.ndarray,
        metadatas: list[dict[str, Any]] | None = None,
    ) -> None:
        self._validate_ids(ids)
        vectors = self._validate_vectors(vectors)

        if len(ids) != vectors.shape[0]:
            raise ValueError(
                f"Discrepancia: {len(ids)} IDs y {vectors.shape[0]} vectores."
            )

        clean_metas = self._validate_metadatas(metadatas, len(ids))

        if len(ids) == 0:
            return

        if self.collection is None:
            self.create(vectors.shape[1], metric=self.metric)

        if vectors.shape[1] != self.dim:
            raise ValueError(
                f"Dimensión incompatible: esperado {self.dim}, "
                f"encontrado {vectors.shape[1]}."
            )

        self._validate_cosine_vectors(vectors)

        # Si un ID aparece varias veces, prevalece su última aparición.
        if len(set(ids)) != len(ids):
            last_positions = {}

            for i, doc_id in enumerate(ids):
                last_positions[doc_id] = i

            keep = sorted(last_positions.values())

            ids = [ids[i] for i in keep]
            vectors = vectors[keep]
            clean_metas = [clean_metas[i] for i in keep]

        batch_size = 5000

        for start in range(0, len(ids), batch_size):
            end = min(start + batch_size, len(ids))

            batch_ids = ids[start:end]
            batch_vectors = vectors[start:end].tolist()
            batch_metas = clean_metas[start:end]

            # ChromaDB no acepta diccionarios de metadatos vacíos.
            # Separamos los registros que tienen metadatos de los que no.
            with_metadata = [
                (doc_id, vector, metadata)
                for doc_id, vector, metadata in zip(
                    batch_ids, batch_vectors, batch_metas
                )
                if metadata
            ]

            without_metadata = [
                (doc_id, vector)
                for doc_id, vector, metadata in zip(
                    batch_ids, batch_vectors, batch_metas
                )
                if not metadata
            ]

            # Insertar registros con metadatos.
            if with_metadata:
                self.collection.upsert(
                    ids=[item[0] for item in with_metadata],
                    embeddings=[item[1] for item in with_metadata],
                    metadatas=[item[2] for item in with_metadata],
                )

            # Insertar registros sin metadatos.
            if without_metadata:
                self.collection.upsert(
                    ids=[item[0] for item in without_metadata],
                    embeddings=[item[1] for item in without_metadata],
                )

    # ---------------------------------------------------------
    # Consulta
    # ---------------------------------------------------------

    def query(
        self,
        vector: np.ndarray,
        k: int = 10,
        where: dict[str, Any] | None = None,
    ) -> list[Hit]:

        if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
            raise ValueError("k debe ser un entero positivo.")

        q_vec = self._validate_query(vector)

        if self.dim > 0 and q_vec.shape[0] != self.dim:
            raise ValueError(
                f"Dimensión de consulta incompatible: esperado {self.dim}, "
                f"encontrado {q_vec.shape[0]}."
            )

        self._validate_cosine_query(q_vec)

        if self.collection is None or self.collection.count() == 0:
            return []

        if where is not None and not isinstance(where, dict):
            raise ValueError("where debe ser un diccionario.")

        n_results = min(k, self.collection.count())

        results = self.collection.query(
            query_embeddings=[q_vec.tolist()],
            n_results=n_results,
            where=where,
            include=["distances", "metadatas"],
        )

        hits = []

        if not results or not results.get("ids"):
            return hits

        result_ids = results["ids"][0]
        distances = results["distances"][0]
        metadatas = results["metadatas"][0]

        for doc_id, distance, metadata in zip(
            result_ids, distances, metadatas
        ):
            hits.append(
                Hit(
                    doc_id=doc_id,
                    score=self._convert_distance(distance),
                    metadata=metadata if metadata else {},
                )
            )

        return hits

    # ---------------------------------------------------------
    # Recuperación
    # ---------------------------------------------------------

    def get(self, ids: list[str]) -> list[dict[str, Any] | None]:
        self._validate_ids(ids)

        if self.collection is None:
            return [None] * len(ids)

        if not ids:
            return []

        result = self.collection.get(
            ids=ids,
            include=["embeddings", "metadatas"],
        )

        id_map = {}

        for i, doc_id in enumerate(result["ids"]):
            embeddings = result.get("embeddings")
            metadatas = result.get("metadatas")

            id_map[doc_id] = {
                "doc_id": doc_id,
                "vector": (
                    np.asarray(embeddings[i], dtype=np.float32)
                    if embeddings is not None
                    else None
                ),
                "metadata": (
                    metadatas[i] if metadatas is not None else {}
                ),
            }

        return [id_map.get(doc_id) for doc_id in ids]

    # ---------------------------------------------------------
    # Eliminación
    # ---------------------------------------------------------

    def delete(self, ids: list[str]) -> None:
        self._validate_ids(ids)

        if self.collection is not None and ids:
            self.collection.delete(ids=ids)

    # ---------------------------------------------------------
    # Conteo
    # ---------------------------------------------------------

    def count(self) -> int:
        return self.collection.count() if self.collection is not None else 0

    # ---------------------------------------------------------
    # Guardado
    # ---------------------------------------------------------

    def save(self, path: Path | str) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)

        meta = {
            "backend": "chroma",
            "dim": self.dim,
            "metric": self.metric,
            "collection_name": self.collection_name,
            "storage_dir": (
                str(self.storage_dir.resolve())
                if self.storage_dir is not None
                else None
            ),
            "n_vectors": self.count(),
        }

        with open(path / "chroma_meta.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)

    # ---------------------------------------------------------
    # Carga
    # ---------------------------------------------------------

    def load(self, path: Path | str) -> None:
        path = Path(path)

        meta_file = path / "chroma_meta.json"

        if not meta_file.exists():
            raise FileNotFoundError(
                f"No se encontró el archivo de metadatos: {meta_file}"
            )

        with open(meta_file, "r", encoding="utf-8") as f:
            meta = json.load(f)

        if meta.get("backend") != "chroma":
            raise ValueError("El archivo no corresponde a un índice ChromaDB.")

        dim = meta.get("dim")
        if isinstance(dim, bool) or not isinstance(dim, int) or dim <= 0:
            raise ValueError("Dimensión inválida en chroma_meta.json.")

        self.dim = dim
        self.metric = self._normalize_metric(meta.get("metric", "cosine"))
        self.collection_name = meta.get(
            "collection_name",
            self.collection_name,
        )

        saved_storage = meta.get("storage_dir")

        if saved_storage:
            self.storage_dir = Path(saved_storage)
        else:
            self.storage_dir = path

        self.client = None
        self.collection = None

        self._ensure_client()

        try:
            self.collection = self.client.get_collection(
                name=self.collection_name
            )
        except Exception as exc:
            raise RuntimeError(
                f"No fue posible cargar la colección '{self.collection_name}' "
                f"desde '{self.storage_dir}'."
            ) from exc

        collection_metadata = self.collection.metadata or {}
        chroma_space = collection_metadata.get("hnsw:space", "cosine")

        expected_space = self.CHROMA_SPACES[self.metric]

        if chroma_space != expected_space:
            raise ValueError(
                f"La métrica de la colección ({chroma_space}) no coincide "
                f"con los metadatos del índice ({expected_space})."
            )

        actual_count = self.collection.count()
        expected_count = meta.get("n_vectors")

        if expected_count is not None and actual_count != expected_count:
            raise ValueError(
                f"Cantidad de vectores incompatible: metadatos={expected_count}, "
                f"colección={actual_count}."
            )

        # Comprobar la dimensión real de la colección, si contiene datos.
        if actual_count > 0:
            sample = self.collection.get(
                limit=1,
                include=["embeddings"],
            )

            embeddings = sample.get("embeddings")

            if embeddings is None or len(embeddings) == 0:
                raise ValueError(
                    "No fue posible comprobar la dimensión de la colección."
                )

            actual_dim = len(embeddings[0])

            if actual_dim != self.dim:
                raise ValueError(
                    f"Dimensión de colección incompatible: esperada {self.dim}, "
                    f"encontrada {actual_dim}."
                )
