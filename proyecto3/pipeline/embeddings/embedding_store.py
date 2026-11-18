
"""Almacenamiento incremental de embeddings para ML-02."""

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from pipeline.paths import ARTIFACTS_DIR
from pipeline.preprocessing.documents.config import (
    OUTPUT_DOCS_PATH,
    OUTPUT_DESTINATIONS_PATH,
)
from pipeline.destination_profiles.profile_builder import (
    compute_destinations_hash,
)


EMBEDDINGS_DIR = ARTIFACTS_DIR / "embeddings"


# ============================================================
# FUNCIONES AUXILIARES
# ============================================================

def _atomic_write_json(path, data):
    """Escribe JSON mediante un archivo temporal y os.replace()."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    temporary_path = path.with_name(path.name + ".tmp")

    try:
        with temporary_path.open("w", encoding="utf-8") as file:
            json.dump(
                data,
                file,
                ensure_ascii=False,
                indent=4,
            )
            file.flush()
            os.fsync(file.fileno())

        os.replace(temporary_path, path)

    finally:
        temporary_path.unlink(missing_ok=True)


def _calculate_input_hash(data):
    """
    Calcula una huella SHA-256 de IDs, textos y orden.

    Se utilizan los textos originales, sin prefijos del modelo.
    """

    digest = hashlib.sha256()

    for identifier, text in zip(data.ids, data.texts):
        digest.update(str(identifier).encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(text).encode("utf-8"))
        digest.update(b"\0")

    return digest.hexdigest()


def _calculate_document_hashes(docs_path=OUTPUT_DOCS_PATH):
    """
    Calcula los hashes oficiales utilizando el Parquet original.

    No agrega prefijos ni modifica los textos.
    """

    documents = pd.read_parquet(docs_path)

    docs_hash = hashlib.sha1(
        "".join(documents["doc_id"].tolist()).encode("utf-8")
    ).hexdigest()

    texts_hash = hashlib.sha1(
        "".join(documents["embedding_text"].tolist()).encode("utf-8")
    ).hexdigest()

    return docs_hash, texts_hash


def _calculate_destination_info(
    destinations_path=OUTPUT_DESTINATIONS_PATH,
):
    """Calcula el hash y conserva el orden de los destinos."""

    destinations = pd.read_parquet(destinations_path)

    destinations_hash = compute_destinations_hash(destinations)

    destination_ids = destinations["destination_id"].tolist()

    return destinations_hash, destination_ids


# ============================================================
# ALMACENAMIENTO INCREMENTAL
# ============================================================

class EmbeddingStore:
    """
    Guarda embeddings por lotes mediante memoria mapeada.

    Los vectores se escriben en un archivo temporal hasta
    completar el conjunto. Después se publican la matriz
    y sus metadatos.
    """

    def __init__(
        self,
        dataset_name,
        data,
        config,
        output_dir=None,
        batch_size=32,
        vector_filename=None,
        extra_meta=None,
    ):

        if batch_size <= 0:
            raise ValueError("batch_size debe ser mayor que cero.")

        if not (
            len(data.ids)
            == len(data.texts)
            == len(data.metadata)
        ):
            raise ValueError(
                "IDs, textos y metadatos tienen longitudes diferentes."
            )

        if not data.ids:
            raise ValueError(
                "No se puede almacenar un conjunto vacío."
            )

        self.dataset_name = dataset_name
        self.data = data
        self.config = config
        self.batch_size = batch_size

        self.output_dir = Path(
            output_dir
            if output_dir is not None
            else EMBEDDINGS_DIR / dataset_name
        )

        self.output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        if vector_filename is None:
            vector_filename = (
                "town_vectors.npy"
                if dataset_name == "destinations"
                else "vectors.npy"
            )

        self.vector_filename = vector_filename

        self.final_vectors_path = (
            self.output_dir / self.vector_filename
        )

        self.partial_vectors_path = (
            self.output_dir / (
                "." + self.vector_filename + ".partial.npy"
            )
        )

        self.progress_path = self.output_dir / "progress.json"
        self.meta_path = self.output_dir / "meta.json"

        self.metadata_staging_path = (
            self.output_dir / "meta.json.publishing"
        )

        self.n_vectors = len(data.ids)
        self.dimension = int(config["dimension"])

        self.input_hash = _calculate_input_hash(data)

        self.extra_meta = extra_meta or {}

        self.progress = None
        self.vectors = None

        self._validate_configuration()

    def _validate_configuration(self):
        """Valida la configuración del modelo."""

        if not isinstance(self.config.get("model_name"), str):
            raise ValueError("Falta model_name en la configuración.")

        if not isinstance(self.config.get("model_id"), str):
            raise ValueError("Falta model_id en la configuración.")

        if self.dimension <= 0:
            raise ValueError("La dimensión debe ser positiva.")

        if not isinstance(self.config.get("normalized"), bool):
            raise ValueError("normalized debe ser booleano.")

        if self.config.get("metric") not in {
            "cosine",
            "dot",
            "euclidean",
        }:
            raise ValueError("Métrica no admitida.")

    def _build_progress(self):
        """Construye el contenido de progress.json."""

        return {
            "dataset_name": self.dataset_name,
            "model_name": self.config["model_name"],
            "model_id": self.config["model_id"],
            "dimension": self.dimension,
            "normalized": self.config["normalized"],
            "metric": self.config["metric"],
            "n_vectors": self.n_vectors,
            "input_hash": self.input_hash,
            "batch_size": self.batch_size,
            "next_index": 0,
            "updated_at": datetime.now(
                timezone.utc
            ).isoformat(),
        }

    def _validate_existing_progress(self, progress):
        """Comprueba que el progreso anterior sea compatible."""

        expected = self._build_progress()

        fields = [
            "dataset_name",
            "model_name",
            "model_id",
            "dimension",
            "normalized",
            "metric",
            "n_vectors",
            "input_hash",
        ]

        for field in fields:
            if progress.get(field) != expected[field]:
                raise ValueError(
                    "No se puede reanudar el procesamiento: "
                    f"el campo '{field}' cambió."
                )

        next_index = progress.get("next_index")

        if type(next_index) is not int:
            raise ValueError(
                "next_index inválido en progress.json."
            )

        if not 0 <= next_index <= self.n_vectors:
            raise ValueError(
                "El progreso almacenado es inválido."
            )

        return next_index

    def open(self, resume=True):
        """Abre el almacenamiento o recupera una ejecución anterior."""

        if self.final_vectors_path.exists():
            raise FileExistsError(
                "Ya existe un archivo final de embeddings:\n"
                f"{self.final_vectors_path}\n"
                "No se sobrescribirá automáticamente."
            )

        if self.meta_path.exists():
            raise FileExistsError(
                "Existe meta.json sin una matriz final. "
                "Revisa los archivos antes de continuar."
            )

        if self.metadata_staging_path.exists():
            raise FileExistsError(
                "Existe un archivo de metadatos en publicación. "
                "Revisa los archivos antes de continuar."
            )

        if self.progress_path.exists():

            if not resume:
                raise FileExistsError(
                    "Ya existe un progreso anterior. "
                    "Usa resume=True o elimina manualmente "
                    "los archivos temporales."
                )

            with self.progress_path.open(
                "r",
                encoding="utf-8",
            ) as file:
                progress = json.load(file)

            next_index = self._validate_existing_progress(
                progress
            )

            if not self.partial_vectors_path.exists():
                raise FileNotFoundError(
                    "Existe progress.json, pero falta la matriz "
                    "temporal de vectores."
                )

            self.vectors = np.lib.format.open_memmap(
                self.partial_vectors_path,
                mode="r+",
            )

            expected_shape = (
                self.n_vectors,
                self.dimension,
            )

            if self.vectors.shape != expected_shape:
                raise ValueError(
                    "La matriz temporal tiene una forma incorrecta."
                )

            if self.vectors.dtype != np.float32:
                raise ValueError(
                    "La matriz temporal debe ser float32."
                )

            self.progress = progress

            print(
                f"Reanudando {self.dataset_name}: "
                f"{next_index:,}/{self.n_vectors:,}"
            )

            return next_index

        if self.partial_vectors_path.exists():
            raise FileExistsError(
                "Existe una matriz temporal sin progress.json. "
                "Revisa los archivos antes de continuar."
            )

        self.vectors = np.lib.format.open_memmap(
            self.partial_vectors_path,
            mode="w+",
            dtype=np.float32,
            shape=(
                self.n_vectors,
                self.dimension,
            ),
        )

        self.progress = self._build_progress()

        _atomic_write_json(
            self.progress_path,
            self.progress,
        )

        print(
            f"Nuevo almacenamiento: {self.dataset_name}"
        )

        return 0

    def write_batch(self, start, batch):
        """Valida y escribe un lote; después actualiza el progreso."""

        if self.vectors is None:
            raise RuntimeError(
                "Primero debes abrir el almacenamiento."
            )

        if self.progress is None:
            raise RuntimeError(
                "No existe información de progreso."
            )

        if start != self.progress["next_index"]:
            raise ValueError(
                "El lote no coincide con la posición esperada."
            )

        end = start + len(batch.ids)

        if end > self.n_vectors:
            raise ValueError(
                "El lote excede el tamaño del conjunto."
            )

        expected_ids = self.data.ids[start:end]

        if batch.ids != expected_ids:
            raise ValueError(
                "Los IDs del lote no coinciden con el orden original."
            )

        if len(batch.texts) != len(batch.ids):
            raise ValueError(
                "Cantidad de textos incorrecta."
            )

        if len(batch.metadata) != len(batch.ids):
            raise ValueError(
                "Cantidad de metadatos incorrecta."
            )

        # Los textos del lote pueden incluir el prefijo
        # "passage: " aplicado por el generador E5.
        # Por eso no se comparan directamente con los originales.

        expected_metadata = self.data.metadata[start:end]

        if batch.metadata != expected_metadata:
            raise ValueError(
                "Los metadatos del lote no coinciden "
                "con los registros originales."
            )

        vectors = np.asarray(
            batch.vectors,
            dtype=np.float32,
        )

        expected_shape = (
            len(batch.ids),
            self.dimension,
        )

        if vectors.shape != expected_shape:
            raise ValueError(
                f"Forma incorrecta: {vectors.shape}; "
                f"esperada: {expected_shape}"
            )

        if not np.isfinite(vectors).all():
            raise ValueError(
                "El lote contiene valores NaN o Inf."
            )

        # Primero se escriben y confirman los vectores.
        self.vectors[start:end] = vectors
        self.vectors.flush()

        # Después se actualiza el progreso.
        self.progress["next_index"] = end
        self.progress["updated_at"] = datetime.now(
            timezone.utc
        ).isoformat()

        _atomic_write_json(
            self.progress_path,
            self.progress,
        )

    def finalize(self, metadata):
        """
        Publica la matriz y los metadatos definitivos.

        Si falla la publicación de meta.json después de mover
        la matriz, intenta devolver la matriz a su ubicación
        temporal para permitir la recuperación.
        """

        if self.vectors is None:
            raise RuntimeError(
                "No hay almacenamiento abierto."
            )

        if self.progress is None:
            raise RuntimeError(
                "No existe información de progreso."
            )

        if self.progress["next_index"] != self.n_vectors:
            raise RuntimeError(
                "No se puede finalizar: el conjunto está incompleto."
            )

        if not isinstance(metadata, dict):
            raise TypeError(
                "Los metadatos deben proporcionarse como diccionario."
            )

        # Preparar los metadatos antes de publicar la matriz.
        _atomic_write_json(
            self.metadata_staging_path,
            metadata,
        )

        # Comprobar que el JSON temporal pueda leerse.
        with self.metadata_staging_path.open(
            "r",
            encoding="utf-8",
        ) as file:
            json.load(file)

        # Confirmar la escritura de todos los vectores.
        self.vectors.flush()

        del self.vectors
        self.vectors = None

        vectors_published = False

        try:
            # Publicar primero la matriz.
            os.replace(
                self.partial_vectors_path,
                self.final_vectors_path,
            )

            vectors_published = True

            # Publicar después los metadatos.
            os.replace(
                self.metadata_staging_path,
                self.meta_path,
            )

        except Exception:
            # Si los metadatos no pudieron publicarse,
            # devolver la matriz a su ubicación temporal.
            if (
                vectors_published
                and self.final_vectors_path.exists()
                and not self.meta_path.exists()
            ):
                os.replace(
                    self.final_vectors_path,
                    self.partial_vectors_path,
                )

            raise

        # Eliminar el progreso únicamente después de publicar
        # correctamente ambos archivos.
        self.progress_path.unlink(missing_ok=True)

        print(
            f"Embeddings finalizados: {self.final_vectors_path}"
        )


# ============================================================
# METADATOS OFICIALES
# ============================================================

def build_document_metadata(config, data):
    """Construye meta.json compatible con check_embeddings."""

    docs_hash, texts_hash = _calculate_document_hashes()

    if len(data.ids) != 207834:
        raise ValueError(
            "La cantidad de documentos preparados no coincide "
            "con el volumen oficial de 207834."
        )

    if docs_hash != (
        "b3da599c3de2b08fd4685638ba7352431b3cb987"
    ):
        raise ValueError(
            "docs_hash no coincide con el hash oficial."
        )

    if texts_hash != (
        "6589c2d83b4135fef5a59a00e059fc3c918b526f"
    ):
        raise ValueError(
            "texts_hash no coincide con el hash oficial."
        )

    return {
        "model_name": config["model_name"],
        "dim": int(config["dimension"]),
        "normalized": config["normalized"],
        "metric": config["metric"],
        "text_field": "embedding_text",
        "docs_hash": docs_hash,
        "texts_hash": texts_hash,
        "n_vectors": len(data.ids),
        "created_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "standin": False,
        "notes": (
            "Embeddings generados por ML-02 con el modelo "
            "seleccionado por ML-01."
        ),
    }


def build_destination_metadata(config, data):
    """Construye meta.json compatible con el contrato de destinos."""

    destinations_hash, destination_ids = (
        _calculate_destination_info()
    )

    if len(data.ids) != 40:
        raise ValueError(
            "La cantidad de destinos debe ser exactamente 40."
        )

    if data.ids != destination_ids:
        raise ValueError(
            "El orden de destinos preparados no coincide "
            "con destinations.parquet."
        )

    return {
        "model_name": config["model_name"],
        "dim": int(config["dimension"]),
        "normalized": config["normalized"],
        "metric": config["metric"],
        "destinations_hash": destinations_hash,
        "n_vectors": len(data.ids),
        "created_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "standin": False,
        "notes": (
            "Embeddings de perfiles de destinos generados por ML-02."
        ),
        "destination_ids": destination_ids,
    }
