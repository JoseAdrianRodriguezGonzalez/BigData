"""Carga, valida y prepara los índices NumPy de ML-03."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from pipeline.embeddings.embedding_store import _calculate_input_hash
from pipeline.embeddings.load_artifacts import load_artifacts
from pipeline.embeddings.model_loader import load_model_config
from pipeline.embeddings.text_builder import (
    build_destination_inputs,
    build_evidence_inputs,
    build_feature_inputs,
)
from pipeline.indexing.backends.numpy_store import NumpyVectorStore
from pipeline.paths import ARTIFACTS_DIR


EMBEDDINGS_DIR = ARTIFACTS_DIR / "embeddings"


@dataclass
class RetrievalArtifacts:
    destinations: NumpyVectorStore
    features: NumpyVectorStore
    evidence: NumpyVectorStore
    model_config: dict[str, Any]
    metadata: dict[str, dict[str, Any]]


def _to_int(value: Any, field: str) -> int:
    if pd.isna(value):
        raise ValueError(f"El campo obligatorio '{field}' contiene un valor nulo.")
    return int(value)


def _safe_float(value: Any) -> float | None:
    if value is None or pd.isna(value):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _read_meta(path: Path) -> dict[str, Any]:
    import json

    if not path.is_file():
        raise FileNotFoundError(f"No se encontró el metadato de embeddings: {path}")
    with path.open("r", encoding="utf-8") as file:
        meta = json.load(file)
    if not isinstance(meta, dict):
        raise ValueError(f"El archivo de metadatos no contiene un objeto JSON: {path}")
    return meta


def _validate_meta(
    name: str,
    meta: dict[str, Any],
    model_config: dict[str, Any],
    expected_count: int,
) -> None:
    expected_dim = int(model_config["dimension"])
    checks = {
        "model_name": model_config["model_name"],
        "dim": expected_dim,
        "normalized": model_config["normalized"],
        "metric": model_config["metric"],
        "n_vectors": expected_count,
    }
    for field, expected in checks.items():
        actual = meta.get(field)
        if actual != expected:
            raise ValueError(
                f"Metadatos incompatibles para {name}: '{field}' "
                f"esperado={expected!r}, encontrado={actual!r}."
            )

    model_id = meta.get("model_id")
    if model_id is not None and model_id != model_config["model_id"]:
        raise ValueError(
            f"El model_id de {name} no coincide con la selección de ML-01."
        )
    if meta.get("standin", False) is not False:
        raise ValueError(f"Los embeddings de {name} están marcados como standin.")
    if meta.get("test_run", False) is not False:
        raise ValueError(f"Los embeddings de {name} están marcados como ejecución de prueba.")


def _load_vectors(
    name: str,
    vector_path: Path,
    meta: dict[str, Any],
    count: int,
    dimension: int,
) -> np.ndarray:
    if not vector_path.is_file():
        raise FileNotFoundError(f"No se encontró la matriz de {name}: {vector_path}")

    vectors = np.load(vector_path, mmap_mode="r", allow_pickle=False)
    expected_shape = (count, dimension)
    if vectors.shape != expected_shape:
        raise ValueError(
            f"Forma incompatible para {name}: {vectors.shape}; se esperaba {expected_shape}."
        )
    if vectors.dtype != np.float32:
        raise ValueError(
            f"Los embeddings de {name} deben ser float32; se encontró {vectors.dtype}."
        )

    for start in range(0, count, 1000):
        batch = np.asarray(vectors[start:start + 1000])
        if not np.isfinite(batch).all():
            raise ValueError(f"La matriz de {name} contiene NaN o Inf.")
        if meta["normalized"] and len(batch):
            norms = np.linalg.norm(batch, axis=1)
            if np.any(np.abs(norms - 1.0) > 1e-4):
                raise ValueError(f"La matriz de {name} contiene vectores no normalizados.")
    return vectors


def _enrich_metadata(raw: Any) -> tuple[list[dict], list[dict], list[dict]]:
    """Añade contenido y atributos de destino/característica a cada fuente."""
    destination_rows = (
        raw.destinations.drop_duplicates("destination_id")
        .set_index("destination_id")
        .to_dict("index")
    )
    feature_rows = (
        raw.features.drop_duplicates(["destination_id", "feature_id"])
        .set_index(["destination_id", "feature_id"])
        .to_dict("index")
    )

    # Los metadatos base se generan con las mismas funciones y el mismo orden
    # que se utilizaron durante ML-02.
    destinations_input, _ = build_destination_inputs(raw.destinations)
    features_input, _ = build_feature_inputs(raw.features)
    evidence_input, _ = build_evidence_inputs(raw.evidence)

    destination_metadata: list[dict] = []
    for i, original in enumerate(destinations_input.metadata):
        meta = dict(original)
        meta["region"] = meta.get("region_name", "")
        meta["content"] = destinations_input.texts[i]
        destination_metadata.append(meta)

    feature_metadata: list[dict] = []
    for i, original in enumerate(features_input.metadata):
        meta = dict(original)
        destination = destination_rows.get(meta["destination_id"], {})
        source_feature = feature_rows.get(
            (meta["destination_id"], meta["feature_id"]), {}
        )
        meta["town_name"] = str(destination.get("town_name", ""))
        meta["region"] = str(destination.get("region_name", ""))
        meta["region_name"] = meta["region"]
        meta["extraction_method"] = str(
            source_feature.get("extraction_method", "")
        )
        meta["adjusted_score"] = _safe_float(meta.get("adjusted_score"))
        meta["content"] = features_input.texts[i]
        feature_metadata.append(meta)

    evidence_metadata: list[dict] = []
    for i, original in enumerate(evidence_input.metadata):
        meta = dict(original)
        destination = destination_rows.get(meta["destination_id"], {})
        feature = feature_rows.get(
            (meta["destination_id"], meta["feature_id"]), {}
        )
        meta["town_name"] = str(destination.get("town_name", ""))
        meta["region"] = str(destination.get("region_name", ""))
        meta["region_name"] = meta["region"]
        meta["feature_category"] = str(feature.get("feature_category", ""))
        meta["feature_value"] = str(feature.get("feature_value", ""))
        meta["support_status"] = str(feature.get("support_status", ""))
        meta["polarity"] = _to_int(meta.get("polarity"), "polarity")
        meta["content"] = evidence_input.texts[i]
        evidence_metadata.append(meta)

    return destination_metadata, feature_metadata, evidence_metadata


def _build_store(
    name: str,
    ids: list[str],
    vectors: np.ndarray,
    metadatas: list[dict],
    dimension: int,
    metric: str,
) -> NumpyVectorStore:
    if len(ids) != len(metadatas) or len(ids) != vectors.shape[0]:
        raise ValueError(f"IDs, metadatos y vectores no coinciden para {name}.")
    if len(set(ids)) != len(ids):
        raise ValueError(f"Se encontraron IDs duplicados en {name}.")

    store = NumpyVectorStore()
    store.create(dim=dimension, metric=metric)
    store.upsert(ids=ids, vectors=vectors, metadatas=metadatas)
    return store


def load_retrieval_artifacts() -> RetrievalArtifacts:
    """Carga y valida los índices de destinos, características y evidencias."""
    model_config = load_model_config()
    raw = load_artifacts()

    destinations_input, _ = build_destination_inputs(raw.destinations)
    features_input, _ = build_feature_inputs(raw.features)
    evidence_input, _ = build_evidence_inputs(raw.evidence)

    specs = {
        "destinations": (
            destinations_input,
            EMBEDDINGS_DIR / "destinations" / "town_vectors.npy",
            EMBEDDINGS_DIR / "destinations" / "meta.json",
        ),
        "features": (
            features_input,
            EMBEDDINGS_DIR / "features" / "vectors.npy",
            EMBEDDINGS_DIR / "features" / "meta.json",
        ),
        "evidence": (
            evidence_input,
            EMBEDDINGS_DIR / "evidence" / "vectors.npy",
            EMBEDDINGS_DIR / "evidence" / "meta.json",
        ),
    }

    loaded_vectors: dict[str, np.ndarray] = {}
    loaded_meta: dict[str, dict[str, Any]] = {}
    dimension = int(model_config["dimension"])

    for name, (data, vector_path, meta_path) in specs.items():
        meta = _read_meta(meta_path)
        _validate_meta(name, meta, model_config, len(data.ids))

        if name in {"features", "evidence"}:
            actual_hash = _calculate_input_hash(data)
            expected_hash = meta.get("input_hash")
            if actual_hash != expected_hash:
                raise ValueError(
                    f"El input_hash de {name} no coincide con los datos reconstruidos."
                )
        else:
            expected_ids = meta.get("destination_ids")
            if data.ids != expected_ids:
                raise ValueError(
                    "El orden de destination_ids no coincide con los embeddings guardados."
                )

        loaded_vectors[name] = _load_vectors(
            name,
            vector_path,
            meta,
            len(data.ids),
            dimension,
        )
        loaded_meta[name] = meta

    destination_metadata, feature_metadata, evidence_metadata = _enrich_metadata(raw)

    stores = {
        "destinations": _build_store(
            "destinations", destinations_input.ids,
            loaded_vectors["destinations"], destination_metadata,
            dimension, model_config["metric"],
        ),
        "features": _build_store(
            "features", features_input.ids,
            loaded_vectors["features"], feature_metadata,
            dimension, model_config["metric"],
        ),
        "evidence": _build_store(
            "evidence", evidence_input.ids,
            loaded_vectors["evidence"], evidence_metadata,
            dimension, model_config["metric"],
        ),
    }

    print("\n" + "=" * 65)
    print("ARTEFACTOS CARGADOS PARA ML-03")
    print("=" * 65)
    for name, store in stores.items():
        print(f"{name.capitalize():14s}: {store.count():,} registros")
    print(f"Modelo: {model_config['model_name']}")
    print(f"Dimensión: {dimension}")

    return RetrievalArtifacts(
        destinations=stores["destinations"],
        features=stores["features"],
        evidence=stores["evidence"],
        model_config=model_config,
        metadata=loaded_meta,
    )
