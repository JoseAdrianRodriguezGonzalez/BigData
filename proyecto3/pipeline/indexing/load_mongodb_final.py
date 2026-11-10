"""
Carga final de DB-02 en MongoDB.

Ejecutar desde la raíz de proyecto3:
    python -m pipeline.indexing.load_mongodb_final

Carga los documentos y embeddings oficiales de ML-02 en:
    proyecto3.reviews

No modifica reviews_test ni regenera embeddings.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
from pymongo import MongoClient

from pipeline.indexing.docs_loader import load_docs_and_vectors
from pipeline.indexing.backends.mongo_store import MongoVectorStore


# ---------------------------------------------------------------------
# CONFIGURACIÓN
# ---------------------------------------------------------------------

MONGO_URI = "mongodb://127.0.0.1:27017/?directConnection=true"
DB_NAME = "proyecto3"
COLLECTION_NAME = "reviews"
INDEX_NAME = "vector_index"

DOCS_PATH = Path("artifacts/data03_docs.parquet")
EMBEDDINGS_DIR = Path("artifacts/embeddings/documents")

EXPECTED_COUNT = 207_834
EXPECTED_DIM = 384
BATCH_SIZE = 1_000

INDEX_WAIT_SECONDS = 300
QUERY_WAIT_SECONDS = 180


def print_section(title: str) -> None:
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


def check_mongodb_ready() -> None:
    """Comprueba colección vacía e índice vectorial listo."""
    client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=5_000)

    try:
        client.admin.command("ping")
        db = client[DB_NAME]

        if COLLECTION_NAME not in db.list_collection_names():
            raise RuntimeError(
                f"No existe la colección {DB_NAME}.{COLLECTION_NAME}. "
                "Créala antes de ejecutar este archivo."
            )

        collection = db[COLLECTION_NAME]
        current_count = collection.count_documents({})

        if current_count != 0:
            raise RuntimeError(
                f"La colección {COLLECTION_NAME} contiene "
                f"{current_count:,} documentos. Se cancela la carga "
                "para evitar sobrescribir o mezclar datos."
            )

        indexes = list(collection.list_search_indexes())
        index = next(
            (item for item in indexes if item.get("name") == INDEX_NAME),
            None,
        )

        if index is None:
            raise RuntimeError(f"No existe el índice vectorial {INDEX_NAME}.")

        definition = index.get("latestDefinition", {})
        fields = definition.get("fields", [])
        vector_field = next(
            (field for field in fields
             if field.get("type") == "vector"
             and field.get("path") == "embedding"),
            None,
        )

        if not vector_field:
            raise RuntimeError("El índice no contiene el campo vectorial embedding.")

        if vector_field.get("numDimensions") != EXPECTED_DIM:
            raise RuntimeError(
                f"El índice tiene dimensión {vector_field.get('numDimensions')}; "
                f"se esperaba {EXPECTED_DIM}."
            )

        if vector_field.get("similarity") != "cosine":
            raise RuntimeError("El índice no está configurado con similitud cosine.")

        filter_paths = {
            field.get("path")
            for field in fields
            if field.get("type") == "filter"
        }
        required_filters = {"town_id", "type", "polarity"}

        if not required_filters.issubset(filter_paths):
            raise RuntimeError(
                f"Faltan campos de filtro en el índice: "
                f"{sorted(required_filters - filter_paths)}"
            )

        if index.get("status") != "READY" or not index.get("queryable"):
            raise RuntimeError(
                f"El índice no está listo: status={index.get('status')}, "
                f"queryable={index.get('queryable')}."
            )

    finally:
        client.close()


def wait_for_index_documents(expected_count: int) -> dict:
    """Espera a que el índice vectorial refleje todos los documentos."""
    client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=5_000)
    deadline = time.monotonic() + INDEX_WAIT_SECONDS
    last_index = None

    try:
        collection = client[DB_NAME][COLLECTION_NAME]

        while time.monotonic() < deadline:
            indexes = list(collection.list_search_indexes())
            last_index = next(
                (item for item in indexes if item.get("name") == INDEX_NAME),
                None,
            )

            if last_index:
                indexed_docs = last_index.get("numDocs", 0)
                if (
                    last_index.get("status") == "READY"
                    and last_index.get("queryable")
                    and indexed_docs >= expected_count
                ):
                    return last_index

            time.sleep(5)

        raise TimeoutError(
            "MongoDB no terminó de indexar todos los documentos dentro del "
            f"límite de {INDEX_WAIT_SECONDS} segundos. Último estado: "
            f"{last_index}"
        )

    finally:
        client.close()


def main() -> int:
    start_total = time.perf_counter()

    print_section("CARGA FINAL DE DB-02 EN MONGODB")

    # 1. Verificar estado de MongoDB e índice.
    print("[1/5] Verificando MongoDB, colección e índice...")
    check_mongodb_ready()
    print("      MongoDB disponible; colección vacía e índice correcto.")

    # 2. Cargar datos oficiales.
    print("\n[2/5] Cargando documentos y embeddings oficiales...")
    df, vectors, meta = load_docs_and_vectors(
        docs_path=str(DOCS_PATH),
        embeddings_dir=str(EMBEDDINGS_DIR),
    )

    if len(df) != EXPECTED_COUNT:
        raise RuntimeError(
            f"Se esperaban {EXPECTED_COUNT:,} documentos; se encontraron {len(df):,}."
        )

    if vectors.shape != (EXPECTED_COUNT, EXPECTED_DIM):
        raise RuntimeError(
            f"Forma de embeddings inesperada: {vectors.shape}; "
            f"se esperaba ({EXPECTED_COUNT}, {EXPECTED_DIM})."
        )

    if not np.isfinite(vectors).all():
        raise RuntimeError("Los embeddings contienen NaN o Inf.")

    expected_rows = np.arange(len(df), dtype=np.int64)
    if not np.array_equal(df["vector_row"].to_numpy(), expected_rows):
        raise RuntimeError("vector_row no coincide con el orden de los embeddings.")

    if not df["doc_id"].is_unique:
        raise RuntimeError("Se encontraron doc_id duplicados.")

    for column in ("town_id", "type", "polarity"):
        if df[column].isna().any():
            raise RuntimeError(f"El campo {column} contiene valores nulos.")

    print(f"      Documentos: {len(df):,}")
    print(f"      Embeddings: {vectors.shape}")
    print(f"      Modelo: {meta['model_name']}")
    print(f"      Métrica: {meta['metric']}")

    # 3. Insertar los documentos.
    print("\n[3/5] Insertando documentos por lotes...")
    store = MongoVectorStore(
        uri=MONGO_URI,
        db_name=DB_NAME,
        collection_name=COLLECTION_NAME,
        index_name=INDEX_NAME,
    )
    store.create(dim=EXPECTED_DIM, metric="cosine", timeout=120)

    insertion_start = time.perf_counter()
    total = len(df)

    for start in range(0, total, BATCH_SIZE):
        end = min(start + BATCH_SIZE, total)
        batch_df = df.iloc[start:end]

        ids = batch_df["doc_id"].tolist()
        batch_vectors = vectors[start:end]

        # Se conserva el contenido documental como metadatos.
        # vector_row no se necesita dentro del documento MongoDB.
        metadatas = batch_df.drop(
            columns=["vector_row"]
        ).to_dict(orient="records")

        store.upsert(
            ids=ids,
            vectors=batch_vectors,
            metadatas=metadatas,
            batch_size=BATCH_SIZE,
        )

        if end % 10_000 == 0 or end == total:
            elapsed = time.perf_counter() - insertion_start
            print(
                f"      {end:>7,}/{total:,} documentos "
                f"({end / total * 100:5.1f}%) | {elapsed:,.1f} s"
            )

    insertion_seconds = time.perf_counter() - insertion_start

    # 4. Confirmar cantidad e indexación.
    print("\n[4/5] Verificando carga e indexación vectorial...")
    client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=5_000)

    try:
        collection = client[DB_NAME][COLLECTION_NAME]
        stored_count = collection.count_documents({})
    finally:
        client.close()

    if stored_count != EXPECTED_COUNT:
        raise RuntimeError(
            f"Carga incompleta: MongoDB contiene {stored_count:,} "
            f"de {EXPECTED_COUNT:,} documentos."
        )

    index_info = wait_for_index_documents(EXPECTED_COUNT)
    print(f"      Documentos almacenados: {stored_count:,}")
    print(f"      Documentos en índice: {index_info.get('numDocs', 0):,}")
    print(f"      Estado del índice: {index_info.get('status')}")

    # 5. Prueba final de búsqueda y filtros con un documento real.
    print("\n[5/5] Ejecutando búsqueda vectorial y filtros...")
    sample = df.iloc[0]
    sample_vector = vectors[0]

    query_start = time.perf_counter()
    hits = store.query(sample_vector, k=5)
    query_seconds = time.perf_counter() - query_start

    if not hits:
        raise RuntimeError("La búsqueda vectorial no devolvió resultados.")

    first_hit = hits[0]
    if str(first_hit.doc_id) != str(sample["doc_id"]):
        raise RuntimeError(
            "La búsqueda de control no recuperó primero el documento "
            "usado como consulta."
        )

    filter_query = {
        "town_id": sample["town_id"],
        "type": sample["type"],
        "polarity": int(sample["polarity"]),
    }

    filtered_hits = store.query(
        sample_vector,
        k=5,
        where=filter_query,
    )

    if not filtered_hits:
        raise RuntimeError("La búsqueda con filtros no devolvió resultados.")

    for hit in filtered_hits:
        metadata = hit.metadata or {}
        if (
            metadata.get("town_id") != filter_query["town_id"]
            or metadata.get("type") != filter_query["type"]
            or int(metadata.get("polarity")) != filter_query["polarity"]
        ):
            raise RuntimeError("La búsqueda devolvió un resultado que no cumple los filtros.")

    total_seconds = time.perf_counter() - start_total

    print_section("RESULTADO FINAL")
    print("Carga de documentos: CORRECTA")
    print("Cantidad almacenada:", f"{stored_count:,}")
    print("Índice vectorial:", index_info.get("status"))
    print("Índice consultable:", index_info.get("queryable"))
    print("Búsqueda vectorial: CORRECTA")
    print("Documento de control recuperado:", first_hit.doc_id)
    print("Búsqueda con filtros: CORRECTA")
    print("Resultados sin filtro:", len(hits))
    print("Resultados con filtros:", len(filtered_hits))
    print(f"Tiempo de inserción: {insertion_seconds:,.2f} s")
    print(f"Tiempo de búsqueda: {query_seconds:,.3f} s")
    print(f"Tiempo total: {total_seconds:,.2f} s")
    print("\nDB-02: CARGA E INTEGRACIÓN CON MONGODB COMPLETADAS.")

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nProceso interrumpido por el usuario.", file=sys.stderr)
        raise SystemExit(130)
    except Exception as exc:
        print(f"\nERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise SystemExit(1)
