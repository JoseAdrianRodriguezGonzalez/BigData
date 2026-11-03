#Cargador de documentos y verificación de alineación vectorial
import json
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd

from pipeline.preprocessing.documents.validate import validate_docs

OFFICIAL_DOCS_COUNT = 207834
OFFICIAL_DOCS_HASH = "b3da599c3de2b08fd4685638ba7352431b3cb987"
OFFICIAL_TEXTS_HASH = "6589c2d83b4135fef5a59a00e059fc3c918b526f"

REQUIRED_META_KEYS = [
    "model_name",
    "dim",
    "normalized",
    "metric",
    "text_field",
    "docs_hash",
    "texts_hash",
    "n_vectors",
    "created_at",
    "standin",
    "notes",
]


def load_docs_and_vectors(
    docs_path: Path | str,
    embeddings_dir: Path | str,
    expected_count: int = OFFICIAL_DOCS_COUNT,
    allow_standin: bool = False,
) -> tuple[pd.DataFrame, np.ndarray, dict]:
    # Carga documentos y vectores garantizando alineación estricta y cumplimiento de contratos
    docs_path = Path(docs_path)
    embeddings_dir = Path(embeddings_dir)

    if not docs_path.exists():
        raise FileNotFoundError(f"Archivo de documentos no encontrado: {docs_path}")
    if not embeddings_dir.exists():
        raise FileNotFoundError(
            f"Carpeta de embeddings no encontrada: {embeddings_dir}"
        )

    vectors_file = embeddings_dir / "vectors.npy"
    meta_file = embeddings_dir / "meta.json"

    if not vectors_file.exists():
        raise FileNotFoundError(f"Matriz de vectores no encontrada: {vectors_file}")
    if not meta_file.exists():
        raise FileNotFoundError(f"Metadatos de embeddings no encontrados: {meta_file}")

    # 1. Cargar y verificar claves del contrato en meta.json
    with open(meta_file, "r", encoding="utf-8") as f:
        meta = json.load(f)

    missing_keys = [k for k in REQUIRED_META_KEYS if k not in meta]
    if missing_keys:
        raise ValueError(f"Faltan claves obligatorias en meta.json: {missing_keys}")

    expected_dim = meta["dim"]
    expected_n = meta["n_vectors"]
    text_col = meta.get("text_field", "embedding_text")

    if expected_n != expected_count:
        raise ValueError(
            f"Discrepancia en volumen esperado: meta.json indica {expected_n} vectores, se requerían {expected_count}"
        )

    if meta.get("standin") and not allow_standin:
        raise ValueError(
            f"Los embeddings en {embeddings_dir} están marcados con standin=True y allow_standin=False. Ingestión en producción rechazada."
        )

    # 2. Cargar y validar documentos
    df_docs = pd.read_parquet(docs_path)
    validate_docs(df_docs, expected_count=expected_count)

    # 3. Validar correspondencia exacta de vector_row y hashes criptográficos
    actual_docs_hash = hashlib.sha1(
        "".join(df_docs["doc_id"].tolist()).encode("utf-8")
    ).hexdigest()
    if actual_docs_hash != meta["docs_hash"]:
        raise ValueError(
            f"Desalineación crítica: docs_hash de meta.json ({meta['docs_hash']}) "
            f"no coincide con el hash real de los documentos ({actual_docs_hash})."
        )

    if text_col not in df_docs.columns:
        raise ValueError(f"Columna text_field='{text_col}' no existe en {docs_path}")

    actual_texts_hash = hashlib.sha1(
        "".join(df_docs[text_col].tolist()).encode("utf-8")
    ).hexdigest()
    if actual_texts_hash != meta["texts_hash"]:
        raise ValueError(
            f"Desalineación textual: texts_hash de meta.json ({meta['texts_hash']}) "
            f"no coincide con el hash real de {text_col} ({actual_texts_hash})."
        )

    # En modo producción oficial, exigir coincidencia con los hashes oficiales inmutables
    if expected_count == OFFICIAL_DOCS_COUNT:
        if actual_docs_hash != OFFICIAL_DOCS_HASH:
            raise ValueError(
                f"docs_hash ({actual_docs_hash}) no coincide con el valor oficial de producción ({OFFICIAL_DOCS_HASH})"
            )
        if actual_texts_hash != OFFICIAL_TEXTS_HASH:
            raise ValueError(
                f"texts_hash ({actual_texts_hash}) no coincide con el valor oficial de producción ({OFFICIAL_TEXTS_HASH})"
            )

    # 4. Cargar matriz de vectores con verificación estricta de tipo float32
    vectors = np.load(vectors_file)
    if vectors.dtype != np.float32:
        raise TypeError(
            f"El tipo de dato de vectors.npy debe ser estrictamente float32, encontrado {vectors.dtype}. Conversión silenciosa no permitida."
        )

    if vectors.ndim != 2:
        raise ValueError(
            f"Forma de vectores incompatible: debe ser 2D, encontrado ndim={vectors.ndim}"
        )

    if vectors.shape[0] != expected_count:
        raise ValueError(
            f"Cantidad de vectores incorrecta: se esperaban {expected_count}, encontrados {vectors.shape[0]}"
        )

    if vectors.shape[1] != expected_dim:
        raise ValueError(
            f"Dimensión incompatible con meta.json: se esperaba dim={expected_dim}, encontrada {vectors.shape[1]}"
        )

    # 5. Validar ausencia de NaN e Inf
    if np.isnan(vectors).any() or np.isinf(vectors).any():
        raise ValueError("La matriz de vectores contiene valores NaN o infinitos")

    return df_docs, vectors, meta
