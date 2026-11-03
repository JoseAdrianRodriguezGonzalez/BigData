#Interfaz CLI interactiva de consulta sobre índices vectoriales
import argparse
import json
import sys
import time
from pathlib import Path
import joblib
import numpy as np
from sklearn.preprocessing import normalize

from pipeline.indexing.backends.numpy_store import NumpyVectorStore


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
        print(f"Error: no existe el indice en {index_dir}")
        sys.exit(1)

    meta_path = index_dir / "index_meta.json"
    if not meta_path.exists():
        print(f"Error: falta index_meta.json en el indice {index_dir}")
        sys.exit(1)

    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    backend_name = meta["backend"]

    # 1. Cargar vectorizador si existe
    vec_path = index_dir / "vectorizer.joblib"
    if not vec_path.exists():
        # Buscar en la fuente de embeddings original
        src_path = Path(meta.get("embeddings_source", "")) / "vectorizer.joblib"
        if src_path.exists():
            vec_path = src_path

    if not vec_path.exists():
        print(f"Error: vectorizador no encontrado en {index_dir}")
        sys.exit(1)

    pipeline = joblib.load(vec_path)
    tfidf = pipeline["tfidf"]
    svd = pipeline["svd"]

    # Vectorizar consulta
    q_sparse = tfidf.transform([query_text])
    q_svd = svd.transform(q_sparse)
    q_vec = normalize(q_svd, norm="l2")[0].astype(np.float32)

    # 2. Cargar motor vectorial con importacion perezosa
    if backend_name == "numpy":
        store = NumpyVectorStore()
        store.load(index_dir)
    elif backend_name in ("faiss_flat", "faiss_hnsw"):
        try:
            from pipeline.indexing.backends.faiss_store import FaissVectorStore
        except ImportError:
            print(
                "Error: el backend requiere faiss-cpu. Instalar con: uv sync --group db"
            )
            sys.exit(1)
        index_type = "flat" if backend_name == "faiss_flat" else "hnsw"
        store = FaissVectorStore(index_type=index_type)
        store.load(index_dir)
    elif backend_name == "chroma":
        try:
            from pipeline.indexing.backends.chroma_store import ChromaVectorStore
        except ImportError:
            print(
                "Error: el backend requiere chromadb. Instalar con: uv sync --group db"
            )
            sys.exit(1)
        store = ChromaVectorStore(storage_dir=index_dir)
        store.load(index_dir)
    elif backend_name == "mongo":
        try:
            from pipeline.indexing.backends.mongo_store import MongoVectorStore
        except ImportError:
            print(
                "Error: el backend requiere pymongo. Instalar con: uv sync --group db"
            )
            sys.exit(1)
        store = MongoVectorStore()
        store.load(index_dir)
    else:
        print(f"Error: backend desconocido: {backend_name}")
        sys.exit(1)

    # 3. Construir filtros
    where = {}
    if town:
        where["town_id"] = town
    if doc_type:
        where["type"] = doc_type
    if min_polarity:
        where["polarity"] = {"$gte": int(min_polarity)}
    if not where:
        where = None

    # 4. Consultar
    t_query = time.time()
    hits = store.query(q_vec, k=k, where=where)
    query_ms = (time.time() - t_query) * 1000

    # 5. Mostrar resultados
    print(f"Consulta: '{query_text}'")
    print(
        f"Backend: {backend_name} | Indice: {index_dir.name} | Total docs: {store.count()}"
    )
    if where:
        print(f"Filtros: {where}")
    print(f"Tiempo: {query_ms:.2f} ms | Resultados: {len(hits)}")

    for rank, hit in enumerate(hits, 1):
        m = hit.metadata
        pueblo = m.get("town_name", m.get("town_id", "Desconocido"))
        tipo = m.get("type_es", m.get("type", ""))
        pol = m.get("polarity", "")
        titulo = m.get("title", "")
        review = m.get("review", "")
        print(
            f"#{rank} Similitud {hit.score:.4f} | {pueblo} ({tipo}) | Polaridad {pol}"
        )
        if titulo:
            print(f"    Titulo: {titulo}")
        print(f"    Resena: {review[:120]}")


def main():
    parser = argparse.ArgumentParser(
        description="CLI de consulta vectorial interactiva"
    )
    parser.add_argument(
        "--index", required=True, help="Directorio del índice a consultar"
    )
    parser.add_argument(
        "--text", required=True, help="Texto de búsqueda en lenguaje natural"
    )
    parser.add_argument(
        "--k", type=int, default=5, help="Número de resultados a retornar"
    )
    parser.add_argument("--town", help="Filtrar por town_id (ej. Tulum, Valladolid)")
    parser.add_argument(
        "--type", choices=["Hotel", "Restaurant", "Attractive"], help="Filtrar por tipo"
    )
    parser.add_argument(
        "--min-polarity", type=int, choices=[1, 2, 3, 4, 5], help="Polaridad mínima"
    )

    args = parser.parse_args()
    query_index(args.index, args.text, args.k, args.town, args.type, args.min_polarity)


if __name__ == "__main__":
    main()
