#CLI para construcción e indexación de almacenes vectoriales
import argparse
import time
from pathlib import Path

import psutil

from pipeline.preprocessing.documents.config import (
    OUTPUT_DESTINATIONS_PATH,
    OUTPUT_DOCS_PATH,
)
from pipeline.indexing.docs_loader import OFFICIAL_DOCS_COUNT, load_docs_and_vectors
from pipeline.indexing.backends.numpy_store import NumpyVectorStore


def build_index(
    backend_name: str,
    embeddings_dir: Path | str,
    out_dir: Path | str,
    docs_path: Path | str = OUTPUT_DOCS_PATH,
    expected_count: int = OFFICIAL_DOCS_COUNT,
    allow_standin: bool = False,
) -> None:
    embeddings_dir = Path(embeddings_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    proc = psutil.Process()

    print(f"INDEX: backend {backend_name}")

    # 1. Cargar documentos y vectores
    df_docs, vectors, meta = load_docs_and_vectors(docs_path, embeddings_dir, expected_count=expected_count, allow_standin=allow_standin)
    n_docs, dim = vectors.shape
    print(f"INDEX: cargados {n_docs} vectores dim {dim}")

    # Metadatos para filtrado
    metadatas = []
    for _, r in df_docs.iterrows():
        metadatas.append(
            {
                "vector_row": int(r["vector_row"]),
                "doc_id": str(r["doc_id"]),
                "town_id": str(r["town_id"]),
                "town_name": str(r["town_name"]),
                "region": str(r["region"]),
                "type": str(r["type"]),
                "type_es": str(r["type_es"]),
                "polarity": int(r["polarity"]),
                "title": str(r["title"]),
                "review": str(r["review"]),
            }
        )

    # 2. Instanciar e inicializar backend leyendo la métrica directamente de meta.json
    backend_name = backend_name.lower()
    if "metric" not in meta or not meta["metric"]:
        raise ValueError("El campo 'metric' es obligatorio en meta.json y no está presente.")
    metric = str(meta["metric"]).lower()
    allowed_metrics = {"cosine", "dot", "ip", "inner_product", "l2", "euclidean"}
    if metric not in allowed_metrics:
        raise ValueError(f"Métrica '{metric}' no admitida en contrato de indexación. Permitidas: {allowed_metrics}")
    if backend_name == "numpy":
        store = NumpyVectorStore()
        store.create(dim, metric=metric)
    elif backend_name in ("faiss_flat", "faiss_hnsw"):
        try:
            from pipeline.indexing.backends.faiss_store import FaissVectorStore
        except ImportError as e:
            raise ImportError(
                f"El backend '{backend_name}' requiere 'faiss-cpu'. Instalar con: uv sync --group db"
            ) from e
        if backend_name == "faiss_flat":
            store = FaissVectorStore(index_type="flat")
        else:
            store = FaissVectorStore(
                index_type="hnsw", m=32, ef_construction=200, ef_search=64
            )
        store.create(dim, metric=metric)
    elif backend_name == "chroma":
        try:
            from pipeline.indexing.backends.chroma_store import ChromaVectorStore
        except ImportError as e:
            raise ImportError(
                "El backend 'chroma' requiere 'chromadb'. Instalar con: uv sync --group db"
            ) from e
        store = ChromaVectorStore(storage_dir=out_dir)
        store.create(dim, metric=metric)
    elif backend_name == "mongo":
        try:
            from pipeline.indexing.backends.mongo_store import MongoVectorStore
        except ImportError as e:
            raise ImportError(
                "El backend 'mongo' requiere 'pymongo'. Instalar con: uv sync --group db"
            ) from e
        store = MongoVectorStore()
        store.create(dim, metric=metric)
    else:
        raise ValueError(
            f"Backend desconocido: '{backend_name}'. Opciones: numpy, faiss_flat, faiss_hnsw, chroma, mongo"
        )

    # 3. Insertar vectores y metadatos
    t_upsert = time.time()
    store.upsert(ids=df_docs["doc_id"].tolist(), vectors=vectors, metadatas=metadatas)
    upsert_sec = time.time() - t_upsert
    rate = round(n_docs / upsert_sec) if upsert_sec > 0 else 0
    print(f"INDEX: insercion completada en {upsert_sec:.2f} s ({rate} docs/s)")

    # 4. Guardar índice
    t_save = time.time()
    store.save(out_dir)
    save_sec = time.time() - t_save
    print(f"INDEX: guardado en {save_sec:.2f} s")

    # Si existe el vectorizador del modelo de prueba, copiarlo para inferencia
    vec_joblib = embeddings_dir / "vectorizer.joblib"
    if vec_joblib.exists():
        import shutil

        shutil.copy2(vec_joblib, out_dir / "vectorizer.joblib")

    # Guardar metadatos del índice
    import json

    index_meta = {
        "backend": backend_name,
        "dim": dim,
        "n_vectors": n_docs,
        "embeddings_source": str(embeddings_dir),
        "build_time_sec": round(time.time() - t0, 2),
        "peak_ram_mb": round(proc.memory_info().rss / (1024**2), 2),
    }
    with open(out_dir / "index_meta.json", "w", encoding="utf-8") as f:
        json.dump(index_meta, f, indent=2)

    total_sec = time.time() - t0
    mem_final = proc.memory_info().rss / (1024**2)
    print(
        f"INDEX: completado {backend_name} en {total_sec:.2f} s (RAM: {mem_final:.1f} MB)"
    )


def build_destination_index(
    backend_name: str,
    embeddings_dir: Path | str,
    out_dir: Path | str,
    destinations_path: Path | str = OUTPUT_DESTINATIONS_PATH,
    allow_standin: bool = False,
) -> None:
    # Construye e indexa el almacén vectorial específico para perfiles de Pueblos Mágicos
    import json

    import numpy as np
    import pandas as pd

    from pipeline.embeddings.check_embeddings import (
        check_destination_embeddings_contract,
    )

    embeddings_dir = Path(embeddings_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    proc = psutil.Process()

    print(f"INDEX (DESTINATIONS): backend {backend_name}")

    # 1. Cargar y verificar embeddings de destinos
    if not check_destination_embeddings_contract(
        embeddings_dir, destinations_path=destinations_path, allow_standin=allow_standin
    ):
        raise ValueError(
            f"El directorio de embeddings {embeddings_dir} no cumple el contrato de destinos"
        )

    town_vec_file = embeddings_dir / "town_vectors.npy"
    meta_file = embeddings_dir / "meta.json"
    vectors = np.load(town_vec_file)
    with open(meta_file, "r", encoding="utf-8") as f:
        meta = json.load(f)

    df_dest = pd.read_parquet(destinations_path)
    n_dests, dim = vectors.shape
    print(f"INDEX (DESTINATIONS): cargados {n_dests} vectores de destino dim {dim}")

    metadatas = []
    for _, r in df_dest.iterrows():
        metadatas.append(
            {
                "destination_id": str(r["destination_id"]),
                "town_id": str(r["town_id"]),
                "town_name": str(r["town_name"]),
                "region": str(r["region"]),
                "contract_version": str(r.get("contract_version", "1.2.0")),
            }
        )

    # 2. Instanciar e inicializar backend para destinos
    backend_name = backend_name.lower()
    if "metric" not in meta or not meta["metric"]:
        raise ValueError("El campo 'metric' es obligatorio en meta.json y no está presente.")
    metric = str(meta["metric"]).lower()
    allowed_metrics = {"cosine", "dot", "ip", "inner_product", "l2", "euclidean"}
    if metric not in allowed_metrics:
        raise ValueError(f"Métrica '{metric}' no admitida en contrato de indexación. Permitidas: {allowed_metrics}")
    if backend_name == "numpy":
        store = NumpyVectorStore()
        store.create(dim, metric=metric)
    elif backend_name in ("faiss_flat", "faiss_hnsw"):
        try:
            from pipeline.indexing.backends.faiss_store import FaissVectorStore
        except ImportError as e:
            raise ImportError(
                f"El backend '{backend_name}' requiere 'faiss-cpu'. Instalar con: uv sync --group db"
            ) from e
        if backend_name == "faiss_flat":
            store = FaissVectorStore(index_type="flat")
        else:
            store = FaissVectorStore(
                index_type="hnsw", m=32, ef_construction=200, ef_search=64
            )
        store.create(dim, metric=metric)
    elif backend_name == "chroma":
        try:
            from pipeline.indexing.backends.chroma_store import ChromaVectorStore
        except ImportError as e:
            raise ImportError(
                "El backend 'chroma' requiere 'chromadb'. Instalar con: uv sync --group db"
            ) from e
        store = ChromaVectorStore(
            storage_dir=out_dir, collection_name="p3_destinations"
        )
        store.create(dim, metric=metric)
    elif backend_name == "mongo":
        try:
            from pipeline.indexing.backends.mongo_store import MongoVectorStore
        except ImportError as e:
            raise ImportError(
                "El backend 'mongo' requiere 'pymongo'. Instalar con: uv sync --group db"
            ) from e
        store = MongoVectorStore(
            collection_name="destinations", index_name="destinations_vector_index"
        )
        store.create(dim, metric=metric)
    else:
        raise ValueError(
            f"Backend desconocido: '{backend_name}'. Opciones: numpy, faiss_flat, faiss_hnsw, chroma, mongo"
        )

    # 3. Insertar vectores y metadatos
    store.upsert(
        ids=df_dest["destination_id"].tolist(), vectors=vectors, metadatas=metadatas
    )

    # 4. Guardar índice
    store.save(out_dir)

    index_meta = {
        "target": "destinations",
        "backend": backend_name,
        "dim": dim,
        "n_vectors": n_dests,
        "embeddings_source": str(embeddings_dir),
        "build_time_sec": round(time.time() - t0, 2),
        "peak_ram_mb": round(proc.memory_info().rss / (1024**2), 2),
    }
    with open(out_dir / "index_meta.json", "w", encoding="utf-8") as f:
        json.dump(index_meta, f, indent=2)

    total_sec = time.time() - t0
    print(f"INDEX (DESTINATIONS): completado {backend_name} en {total_sec:.2f} s")


def main():
    parser = argparse.ArgumentParser(
        description="Construcción e indexación de almacenes vectoriales (DB-02)"
    )
    parser.add_argument(
        "--target",
        choices=["reviews", "destinations"],
        default="reviews",
        help="Tipo de entidad a indexar (reviews o destinations)",
    )
    parser.add_argument(
        "--backend",
        required=True,
        choices=["numpy", "faiss_flat", "faiss_hnsw", "chroma", "mongo"],
    )
    parser.add_argument(
        "--embeddings",
        required=True,
        help="Ruta a la carpeta de embeddings con vectors.npy/town_vectors.npy y meta.json",
    )
    parser.add_argument(
        "--out",
        required=True,
        help="Ruta del directorio de salida donde se guardará el índice",
    )
    parser.add_argument(
        "--docs", default=str(OUTPUT_DOCS_PATH), help="Ruta a data03_docs.parquet"
    )
    parser.add_argument(
        "--destinations",
        default=str(OUTPUT_DESTINATIONS_PATH),
        help="Ruta a data03_destinations.parquet",
    )

    args = parser.parse_args()
    if args.target == "destinations":
        build_destination_index(
            args.backend, args.embeddings, args.out, args.destinations
        )
    else:
        build_index(args.backend, args.embeddings, args.out, args.docs)


if __name__ == "__main__":
    main()
