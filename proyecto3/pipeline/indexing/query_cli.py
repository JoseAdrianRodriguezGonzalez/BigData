
# Interfaz CLI interactiva de consulta sobre índices vectoriales

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

from pipeline.indexing.backends.numpy_store import NumpyVectorStore
from pipeline.paths import ARTIFACTS_DIR


def load_embedding_model(index_meta: dict) -> tuple[SentenceTransformer, dict]:
    """
    Carga el modelo seleccionado por ML-01 y valida su compatibilidad
    con el índice construido por DB-02.
    """

    model_config_path = ARTIFACTS_DIR / "embedding_model.json"

    if not model_config_path.exists():
        raise FileNotFoundError(
            f"No se encontró la configuración del modelo: {model_config_path}"
        )

    with open(model_config_path, "r", encoding="utf-8") as f:
        model_config = json.load(f)

    model_id = model_config["model_id"]
    expected_dim = int(model_config["dimension"])
    model_name = model_config["model_name"]

    index_model = index_meta.get("model_name")
    index_dim = int(index_meta.get("dim", 0))

    if index_model and index_model != model_name:
        raise ValueError(
            f"El modelo del índice ({index_model}) no coincide "
            f"con el modelo seleccionado ({model_name})."
        )

    if index_dim != expected_dim:
        raise ValueError(
            f"Dimensión incompatible: el índice tiene {index_dim}, "
            f"pero el modelo genera {expected_dim}."
        )

    print(f"Cargando modelo: {model_id}")

    model = SentenceTransformer(model_id)

    actual_dim = model.get_embedding_dimension()

    if actual_dim != expected_dim:
        raise ValueError(
            f"Dimensión inesperada del modelo: {actual_dim}. "
            f"Se esperaba {expected_dim}."
        )

    return model, model_config


def encode_query(
    model: SentenceTransformer,
    model_config: dict,
    query_text: str,
) -> np.ndarray:
    """
    Genera el embedding de consulta utilizando el mismo modelo,
    prefijo y normalización definidos por ML-01.
    """

    query_prefix = model_config.get("query_prefix", "")
    normalized = bool(model_config.get("normalized", False))

    prefixed_query = f"{query_prefix}{query_text}"

    vector = model.encode(
        prefixed_query,
        normalize_embeddings=normalized,
        convert_to_numpy=True,
        show_progress_bar=False,
    )

    vector = np.asarray(vector, dtype=np.float32)

    if vector.ndim != 1:
        raise ValueError(
            f"El embedding de consulta debe ser un vector 1D. "
            f"Dimensiones encontradas: {vector.shape}"
        )

    if not np.isfinite(vector).all():
        raise ValueError("El embedding de consulta contiene NaN o infinitos.")

    expected_dim = int(model_config["dimension"])

    if vector.shape[0] != expected_dim:
        raise ValueError(
            f"Dimensión incorrecta: {vector.shape[0]}. "
            f"Se esperaba {expected_dim}."
        )

    if normalized:
        norm = np.linalg.norm(vector)

        if not np.isclose(norm, 1.0, atol=1e-4):
            raise ValueError(
                f"El embedding no está normalizado. Norma encontrada: {norm}"
            )

    return vector


def load_vector_store(index_dir: Path, backend_name: str):
    """Carga el motor vectorial correspondiente al índice."""

    if backend_name == "numpy":
        store = NumpyVectorStore()
        store.load(index_dir)

    elif backend_name in ("faiss_flat", "faiss_hnsw"):
        try:
            from pipeline.indexing.backends.faiss_store import FaissVectorStore
        except ImportError:
            raise ImportError(
                "El backend requiere faiss-cpu. "
                "Instalar con: uv sync --group db"
            )

        index_type = "flat" if backend_name == "faiss_flat" else "hnsw"

        store = FaissVectorStore(index_type=index_type)
        store.load(index_dir)

    elif backend_name == "chroma":
        try:
            from pipeline.indexing.backends.chroma_store import ChromaVectorStore
        except ImportError:
            raise ImportError(
                "El backend requiere chromadb. "
                "Instalar con: uv sync --group db"
            )

        store = ChromaVectorStore(storage_dir=index_dir)
        store.load(index_dir)

    elif backend_name == "mongo":
        try:
            from pipeline.indexing.backends.mongo_store import MongoVectorStore
        except ImportError:
            raise ImportError(
                "El backend requiere pymongo. "
                "Instalar con: uv sync --group db"
            )

        store = MongoVectorStore()
        store.load(index_dir)

    else:
        raise ValueError(f"Backend desconocido: {backend_name}")

    return store


def query_index(
    index_dir: Path | str,
    query_text: str,
    k: int = 5,
    town: str | None = None,
    doc_type: str | None = None,
    min_polarity: int | None = None,
) -> None:

    index_dir = Path(index_dir)

    if not index_dir.exists():
        print(f"Error: no existe el índice en {index_dir}")
        sys.exit(1)

    if not query_text.strip():
        print("Error: la consulta no puede estar vacía.")
        sys.exit(1)

    if k <= 0:
        print("Error: k debe ser un entero positivo.")
        sys.exit(1)

    meta_path = index_dir / "index_meta.json"

    if not meta_path.exists():
        print(f"Error: falta index_meta.json en el índice {index_dir}")
        sys.exit(1)

    try:
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)

        backend_name = meta["backend"]

        # 1. Cargar modelo seleccionado por ML-01
        model, model_config = load_embedding_model(meta)

        # 2. Generar embedding de consulta con ML-02
        t_encode = time.time()

        q_vec = encode_query(
            model=model,
            model_config=model_config,
            query_text=query_text,
        )

        encode_ms = (time.time() - t_encode) * 1000

        # 3. Cargar motor vectorial
        store = load_vector_store(index_dir, backend_name)

        # Validar dimensión del motor cargado
        store_dim = getattr(store, "dim", 0)

        if store_dim and store_dim != q_vec.shape[0]:
            raise ValueError(
                f"Dimensión incompatible con el backend: "
                f"{store_dim} != {q_vec.shape[0]}"
            )

        # 4. Construir filtros
        where = {}

        if town:
            where["town_id"] = town

        if doc_type:
            where["type"] = doc_type

        if min_polarity is not None:
            where["polarity"] = {"$gte": int(min_polarity)}

        if not where:
            where = None

        # 5. Consultar
        t_query = time.time()

        hits = store.query(q_vec, k=k, where=where)

        query_ms = (time.time() - t_query) * 1000

        # 6. Mostrar resultados
        print(f"\nConsulta: '{query_text}'")

        print(
            f"Modelo: {model_config['model_name']} "
            f"| Dimensión: {q_vec.shape[0]}"
        )

        print(
            f"Backend: {backend_name} "
            f"| Índice: {index_dir.name} "
            f"| Total docs: {store.count()}"
        )

        if where:
            print(f"Filtros: {where}")

        print(
            f"Tiempo de embedding: {encode_ms:.2f} ms "
            f"| Tiempo de búsqueda: {query_ms:.2f} ms "
            f"| Resultados: {len(hits)}"
        )

        for rank, hit in enumerate(hits, 1):
            m = hit.metadata

            pueblo = m.get("town_name", m.get("town_id", "Desconocido"))
            tipo = m.get("type_es", m.get("type", ""))
            pol = m.get("polarity", "")
            titulo = m.get("title", "")
            review = m.get("review", "")

            print(
                f"\n#{rank} Similitud {hit.score:.4f} "
                f"| {pueblo} ({tipo}) "
                f"| Polaridad {pol}"
            )

            if titulo:
                print(f"    Título: {titulo}")

            print(f"    Reseña: {review[:120]}")

    except (FileNotFoundError, ValueError, KeyError, ImportError) as e:
        print(f"\nError: {e}")
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser(
        description="CLI de consulta vectorial interactiva"
    )

    parser.add_argument(
        "--index",
        required=True,
        help="Directorio del índice a consultar",
    )

    parser.add_argument(
        "--text",
        required=True,
        help="Texto de búsqueda en lenguaje natural",
    )

    parser.add_argument(
        "--k",
        type=int,
        default=5,
        help="Número de resultados a retornar",
    )

    parser.add_argument(
        "--town",
        help="Filtrar por town_id (ej. Tulum, Valladolid)",
    )

    parser.add_argument(
        "--type",
        choices=["Hotel", "Restaurant", "Attractive"],
        help="Filtrar por tipo",
    )

    parser.add_argument(
        "--min-polarity",
        type=int,
        choices=[1, 2, 3, 4, 5],
        help="Polaridad mínima",
    )

    args = parser.parse_args()

    query_index(
        args.index,
        args.text,
        args.k,
        args.town,
        args.type,
        args.min_polarity,
    )


if __name__ == "__main__":
    main()
