import hashlib
import json
import tempfile
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from pipeline.embeddings.check_embeddings import check_embeddings_contract
from pipeline.indexing.docs_loader import load_docs_and_vectors
from pipeline.indexing.backends.numpy_store import NumpyVectorStore

# Import condicional de backends
try:
    import faiss  # noqa: F401

    from pipeline.indexing.backends.faiss_store import FaissVectorStore

    HAS_FAISS = True
except Exception:
    HAS_FAISS = False

try:
    import chromadb  # noqa: F401

    from pipeline.indexing.backends.chroma_store import ChromaVectorStore

    HAS_CHROMA = True
except Exception:
    HAS_CHROMA = False

try:
    import pymongo

    client = pymongo.MongoClient(
        "mongodb://127.0.0.1:27017/?directConnection=true", serverSelectionTimeoutMS=500
    )
    client.admin.command("ping")
    HAS_MONGO = True
except Exception:
    HAS_MONGO = False


@pytest.fixture
def synthetic_data():
    # 500 documentos sintéticos con dimensión 16 y metadatos controlados
    np.random.seed(42)
    n = 500
    dim = 16
    vecs = np.random.randn(n, dim).astype(np.float32)
    vecs = vecs / np.linalg.norm(vecs, axis=1, keepdims=True)

    ids = [f"doc_{i:04d}" for i in range(n)]
    metadatas = [
        {
            "doc_id": ids[i],
            "town_id": "Tulum" if i % 2 == 0 else "Valladolid",
            "type": "Hotel" if i % 3 == 0 else "Restaurant",
            "polarity": int((i % 5) + 1),
        }
        for i in range(n)
    ]
    return ids, vecs, metadatas, dim


def test_backend_instantiation_all():
    # Verifica que todos los backends puedan instanciarse e implementen la interfaz abstracta completa
    stores = [NumpyVectorStore()]
    if HAS_FAISS:
        stores.extend(
            [FaissVectorStore(index_type="flat"), FaissVectorStore(index_type="hnsw")]
        )
    if HAS_CHROMA:
        stores.append(ChromaVectorStore())

    try:
        from pipeline.indexing.backends.mongo_store import MongoVectorStore

        mongo_st = MongoVectorStore()
        stores.append(mongo_st)
    except Exception:
        pass

    for s in stores:
        for method_name in [
            "create",
            "upsert",
            "query",
            "get",
            "delete",
            "count",
            "save",
            "load",
        ]:
            assert hasattr(s, method_name), (
                f"El backend {s.__class__.__name__} carece de {method_name}"
            )
            assert callable(getattr(s, method_name))


def test_numpy_store_full(synthetic_data):
    ids, vecs, metas, dim = synthetic_data
    store = NumpyVectorStore()
    store.create(dim, metric="cosine")

    # 1. Upsert y Count
    store.upsert(ids, vecs, metas)
    assert store.count() == len(ids)

    # 2. Coseno contra cálculo manual
    q = vecs[0].copy()
    hits = store.query(q, k=5)
    assert len(hits) == 5
    assert hits[0].doc_id == "doc_0000"
    manual_dot = np.dot(vecs[0], q / np.linalg.norm(q))
    assert pytest.approx(hits[0].score, abs=1e-4) == manual_dot

    # 3. Filtros (town_id, type, polarity >= n)
    h_town = store.query(q, k=10, where={"town_id": "Valladolid"})
    assert len(h_town) > 0
    assert all(h.metadata["town_id"] == "Valladolid" for h in h_town)

    h_type = store.query(q, k=10, where={"type": "Hotel"})
    assert len(h_type) > 0
    assert all(h.metadata["type"] == "Hotel" for h in h_type)

    h_pol = store.query(q, k=10, where={"polarity": {"$gte": 4}})
    assert len(h_pol) > 0
    assert all(h.metadata["polarity"] >= 4 for h in h_pol)

    # 4. Actualización de identificador existente
    new_v = np.zeros((1, dim), dtype=np.float32)
    new_v[0, 0] = 1.0
    new_meta = {
        "doc_id": "doc_0000",
        "town_id": "PuebloNuevo",
        "type": "Hotel",
        "polarity": 5,
    }
    store.upsert(["doc_0000"], new_v, [new_meta])
    assert store.count() == len(ids)
    rec = store.get(["doc_0000"])[0]
    assert rec is not None
    assert rec["metadata"]["town_id"] == "PuebloNuevo"

    # 5. Save and load recarga idéntica
    with tempfile.TemporaryDirectory() as tmpdir:
        save_path = Path(tmpdir) / "np_store"
        store.save(save_path)

        reloaded = NumpyVectorStore()
        reloaded.load(save_path)
        assert reloaded.count() == len(ids)

        hits_orig = store.query(q, k=10)
        hits_rel = reloaded.query(q, k=10)
        assert [h.doc_id for h in hits_orig] == [h.doc_id for h in hits_rel]

    # 6. Delete y Count
    store.delete(["doc_0000", "doc_0001"])
    assert store.count() == len(ids) - 2
    assert store.get(["doc_0000"])[0] is None

    # 7. Validaciones de entrada
    with pytest.raises(ValueError):
        store.upsert(["bad_id"], np.ones((1, dim + 2), dtype=np.float32))


@pytest.mark.skipif(not HAS_FAISS, reason="faiss-cpu no disponible")
def test_faiss_flat_store_full(synthetic_data):
    ids, vecs, metas, dim = synthetic_data
    store_flat = FaissVectorStore(index_type="flat")
    store_flat.create(dim, metric="cosine")

    # 1. Upsert y Count
    store_flat.upsert(ids, vecs, metas)
    assert store_flat.count() == len(ids)

    # 2. Coseno contra cálculo manual
    q = vecs[10].copy()
    hits = store_flat.query(q, k=5)
    assert len(hits) == 5
    assert hits[0].doc_id == "doc_0010"
    manual_dot = float(np.dot(vecs[10], q / np.linalg.norm(q)))
    assert pytest.approx(hits[0].score, abs=1e-4) == manual_dot

    # 3. Filtros
    h_town = store_flat.query(q, k=10, where={"town_id": "Tulum"})
    assert len(h_town) > 0
    assert all(h.metadata["town_id"] == "Tulum" for h in h_town)

    # 4. Actualización de identificador existente
    new_v = np.zeros((1, dim), dtype=np.float32)
    new_v[0, 0] = 1.0
    new_meta = {
        "doc_id": "doc_0010",
        "town_id": "TulumActualizado",
        "type": "Hotel",
        "polarity": 5,
    }
    store_flat.upsert(["doc_0010"], new_v, [new_meta])
    assert store_flat.count() == len(ids)
    rec = store_flat.get(["doc_0010"])[0]
    assert rec is not None
    assert rec["metadata"]["town_id"] == "TulumActualizado"

    # 5. Delete real consistente
    store_flat.delete(["doc_0010"])
    assert store_flat.count() == len(ids) - 1
    assert store_flat.get(["doc_0010"])[0] is None

    # 6. Save and load
    with tempfile.TemporaryDirectory() as tmpdir:
        save_p = Path(tmpdir) / "faiss_flat_idx"
        store_flat.save(save_p)

        rel = FaissVectorStore(index_type="flat")
        rel.load(save_p)
        assert rel.count() == len(ids) - 1


@pytest.mark.skipif(not HAS_FAISS, reason="faiss-cpu no disponible")
def test_faiss_hnsw_store_full(synthetic_data):
    ids, vecs, metas, dim = synthetic_data
    store_hnsw = FaissVectorStore(
        index_type="hnsw", m=16, ef_construction=100, ef_search=64
    )
    store_hnsw.create(dim, metric="cosine")

    # 1. Upsert y Count
    store_hnsw.upsert(ids, vecs, metas)
    assert store_hnsw.count() == len(ids)

    # 2. Coseno y Query
    q = vecs[10].copy()
    hits_hnsw = store_hnsw.query(q, k=5)
    assert len(hits_hnsw) == 5
    assert hits_hnsw[0].doc_id == "doc_0010"
    assert pytest.approx(hits_hnsw[0].score, abs=1e-2) == 1.0

    # 3. Actualización de registro existente
    new_v = np.zeros((1, dim), dtype=np.float32)
    new_v[0, 1] = 1.0
    new_meta = {
        "doc_id": "doc_0010",
        "town_id": "HNSWUpdated",
        "type": "Hotel",
        "polarity": 5,
    }
    store_hnsw.upsert(["doc_0010"], new_v, [new_meta])
    assert store_hnsw.count() == len(ids)
    rec = store_hnsw.get(["doc_0010"])[0]
    assert rec is not None
    assert rec["metadata"]["town_id"] == "HNSWUpdated"

    # 4. Eliminación real consistente
    store_hnsw.delete(["doc_0010"])
    assert store_hnsw.count() == len(ids) - 1
    assert store_hnsw.get(["doc_0010"])[0] is None

    # 5. Save and load
    with tempfile.TemporaryDirectory() as tmpdir:
        save_p = Path(tmpdir) / "faiss_hnsw_idx"
        store_hnsw.save(save_p)

        rel = FaissVectorStore(index_type="hnsw")
        rel.load(save_p)
        assert rel.count() == len(ids) - 1


@pytest.mark.skipif(not HAS_FAISS, reason="faiss-cpu no disponible")
def test_faiss_hnsw_fallback_on_filtered_subset():
    dim = 16
    np.random.seed(42)
    n_total = 300
    vecs = np.random.randn(n_total, dim).astype(np.float32)
    vecs = vecs / np.linalg.norm(vecs, axis=1, keepdims=True)

    ids = [f"doc_{i:04d}" for i in range(n_total)]
    metas = []
    for i in range(n_total):
        if i in [10, 25, 40, 75, 120, 180, 250]:
            town = "PuebloPequeno"
        else:
            town = "PuebloGrande"
        metas.append({"town_id": town, "type": "Hotel", "polarity": 5})

    store = FaissVectorStore(
        index_type="hnsw",
        m=16,
        ef_construction=100,
        ef_search=32,
        fallback_threshold_ratio=0.10,
    )
    store.create(dim, metric="cosine")
    store.upsert(ids, vecs, metas)

    q = vecs[10].copy()

    # Consulta con k=10 sobre pueblo de 7 documentos (debe devolver exactamente 7)
    hits_k10 = store.query(q, k=10, where={"town_id": "PuebloPequeno"})
    assert len(hits_k10) == 7
    assert all(h.metadata["town_id"] == "PuebloPequeno" for h in hits_k10)
    scores_k10 = [h.score for h in hits_k10]
    assert all(scores_k10[i] >= scores_k10[i + 1] for i in range(len(scores_k10) - 1))
    assert hits_k10[0].doc_id == "doc_0010"
    assert pytest.approx(hits_k10[0].score, abs=1e-3) == 1.0


@pytest.mark.skipif(not HAS_CHROMA, reason="chromadb no disponible")
def test_chroma_store_full(synthetic_data):
    ids, vecs, metas, dim = synthetic_data
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
        p = Path(tmpdir) / "chroma"
        store = ChromaVectorStore(storage_dir=p)
        store.create(dim, metric="cosine")

        store.upsert(ids[:50], vecs[:50], metas[:50])
        assert store.count() == 50

        # Query normal
        q = vecs[0].copy()
        hits = store.query(q, k=3)
        assert len(hits) == 3
        assert hits[0].doc_id == "doc_0000"
        assert pytest.approx(hits[0].score, abs=1e-3) == 1.0

        # Vector opuesto para comprobar preservación de similitud negativa (sin truncamiento artificial a 0)
        v_opp = -vecs[0:1].copy()
        store.upsert(
            ["doc_opp"], v_opp, [{"town_id": "Tulum", "type": "Hotel", "polarity": 1}]
        )
        hits_opp = store.query(vecs[0], k=51)
        hit_opp_doc = [h for h in hits_opp if h.doc_id == "doc_opp"]
        assert len(hit_opp_doc) > 0
        assert pytest.approx(hit_opp_doc[0].score, abs=1e-3) == -1.0

        # Delete y Count
        store.delete(["doc_0000", "doc_opp"])
        assert store.count() == 49


def test_check_embeddings_contract_full():
    from pipeline.preprocessing.documents.town_map import OFFICIAL_TOWN_NAMES, OFFICIAL_TOWN_REGIONS, REGION_MAP_ES

    with tempfile.TemporaryDirectory() as tmpdir:
        t_dir = Path(tmpdir)
        towns = list(OFFICIAL_TOWN_NAMES.keys())
        n = len(towns)  # 40
        dim = 16
        vecs = np.ones((n, dim), dtype=np.float32)
        vecs = vecs / np.linalg.norm(vecs, axis=1, keepdims=True)
        np.save(t_dir / "vectors.npy", vecs)

        text = "buen hotel colonial"
        df_docs = pd.DataFrame(
            {
                "vector_row": np.arange(n, dtype=np.int64),
                "doc_id": [f"{i:016x}" for i in range(n)],
                "embedding_text": [text] * n,
                "raw_row": np.arange(n, dtype=np.int64),
                "town_id": towns,
                "town_name": [OFFICIAL_TOWN_NAMES[t] for t in towns],
                "region": [OFFICIAL_TOWN_REGIONS[t] for t in towns],
                "region_name": [REGION_MAP_ES[OFFICIAL_TOWN_REGIONS[t]] for t in towns],
                "type": ["Hotel"] * n,
                "type_es": ["Hotel"] * n,
                "polarity": np.array([5] * n, dtype=np.int8),
                "title": [""] * n,
                "title_orig": [""] * n,
                "review": [text] * n,
                "review_orig": [text] * n,
                "translated": np.array([False] * n, dtype=bool),
                "n_chars": [len(text)] * n,
                "n_words": [len(text.split())] * n,
                "title_missing": [True] * n,
                "review_short": [False] * n,
                "label_conflict": [False] * n,
                "lang_guess": ["es"] * n,
            }
        )
        docs_file = t_dir / "test_docs.parquet"
        df_docs.to_parquet(docs_file)

        docs_h = hashlib.sha1(
            "".join(df_docs["doc_id"].tolist()).encode("utf-8")
        ).hexdigest()
        texts_h = hashlib.sha1(
            "".join(df_docs["embedding_text"].tolist()).encode("utf-8")
        ).hexdigest()

        meta = {
            "model_name": "test_model",
            "dim": dim,
            "normalized": True,
            "metric": "cosine",
            "text_field": "embedding_text",
            "docs_hash": docs_h,
            "texts_hash": texts_h,
            "n_vectors": n,
            "created_at": "2026-11-01T12:00:00",
            "standin": True,
            "notes": "Test notes",
        }
        with open(t_dir / "meta.json", "w", encoding="utf-8") as f:
            json.dump(meta, f)

        # 1. En modo producción por defecto (207,834), debe fallar en datos sintéticos
        assert check_embeddings_contract(t_dir, docs_path=docs_file) is False

        # 2a. Con standin=True y allow_standin=False (por defecto), debe fallar
        assert (
            check_embeddings_contract(t_dir, docs_path=docs_file, expected_count=n, allow_standin=False)
            is False
        )

        # 2b. Con expected_count explícito y allow_standin=True para pruebas, debe aprobar
        assert (
            check_embeddings_contract(t_dir, docs_path=docs_file, expected_count=n, allow_standin=True)
            is True
        )

        # 3. Debe rechazar si falta el archivo de documentos de referencia
        assert (
            check_embeddings_contract(
                t_dir, docs_path=Path(t_dir / "inexistente.parquet"), expected_count=n
            )
            is False
        )

        # 4. Debe rechazar si falta alguna clave obligatoria
        meta_bad_keys = meta.copy()
        del meta_bad_keys["notes"]
        with open(t_dir / "meta.json", "w", encoding="utf-8") as f:
            json.dump(meta_bad_keys, f)
        assert (
            check_embeddings_contract(t_dir, docs_path=docs_file, expected_count=n, allow_standin=True)
            is False
        )

        # 5. Debe rechazar model_name vacío o no cadena
        meta_bad = meta.copy()
        meta_bad["model_name"] = "  "
        with open(t_dir / "meta.json", "w", encoding="utf-8") as f:
            json.dump(meta_bad, f)
        assert (
            check_embeddings_contract(t_dir, docs_path=docs_file, expected_count=n, allow_standin=True)
            is False
        )

        # 6. Debe rechazar dim inválido (cero o negativo o no entero)
        meta_bad = meta.copy()
        meta_bad["dim"] = 0
        with open(t_dir / "meta.json", "w", encoding="utf-8") as f:
            json.dump(meta_bad, f)
        assert (
            check_embeddings_contract(t_dir, docs_path=docs_file, expected_count=n, allow_standin=True)
            is False
        )

        # 7. Debe rechazar métrica no permitida
        meta_bad = meta.copy()
        meta_bad["metric"] = "manhattan"
        with open(t_dir / "meta.json", "w", encoding="utf-8") as f:
            json.dump(meta_bad, f)
        assert (
            check_embeddings_contract(t_dir, docs_path=docs_file, expected_count=n, allow_standin=True)
            is False
        )

        # 8. Debe rechazar normalized no booleano
        meta_bad = meta.copy()
        meta_bad["normalized"] = 1
        with open(t_dir / "meta.json", "w", encoding="utf-8") as f:
            json.dump(meta_bad, f)
        assert (
            check_embeddings_contract(t_dir, docs_path=docs_file, expected_count=n, allow_standin=True)
            is False
        )

        # 9. Debe rechazar created_at inválido
        meta_bad = meta.copy()
        meta_bad["created_at"] = "no-fecha-iso"
        with open(t_dir / "meta.json", "w", encoding="utf-8") as f:
            json.dump(meta_bad, f)
        assert (
            check_embeddings_contract(t_dir, docs_path=docs_file, expected_count=n, allow_standin=True)
            is False
        )

        # Restaurar meta válido
        with open(t_dir / "meta.json", "w", encoding="utf-8") as f:
            json.dump(meta, f)

        # 10. Debe rechazar float64 estrictamente (sin conversión silenciosa)
        vecs_64 = vecs.astype(np.float64)
        np.save(t_dir / "vectors.npy", vecs_64)
        assert (
            check_embeddings_contract(t_dir, docs_path=docs_file, expected_count=n, allow_standin=True)
            is False
        )

        # 11. Debe rechazar valores NaN e infinitos
        vecs_nan = vecs.copy()
        vecs_nan[0, 0] = np.nan
        np.save(t_dir / "vectors.npy", vecs_nan)
        assert (
            check_embeddings_contract(t_dir, docs_path=docs_file, expected_count=n, allow_standin=True)
            is False
        )

        vecs_inf = vecs.copy()
        vecs_inf[0, 0] = np.inf
        np.save(t_dir / "vectors.npy", vecs_inf)
        assert (
            check_embeddings_contract(t_dir, docs_path=docs_file, expected_count=n, allow_standin=True)
            is False
        )

        # 12. Debe rechazar vectores no normalizados cuando normalized=True
        vecs_unnorm = vecs.copy() * 2.5
        np.save(t_dir / "vectors.npy", vecs_unnorm)
        assert (
            check_embeddings_contract(t_dir, docs_path=docs_file, expected_count=n, allow_standin=True)
            is False
        )


def test_docs_loader_strict():
    from pipeline.preprocessing.documents.town_map import OFFICIAL_TOWN_NAMES, OFFICIAL_TOWN_REGIONS, REGION_MAP_ES

    with tempfile.TemporaryDirectory() as tmpdir:
        t_dir = Path(tmpdir)
        towns = list(OFFICIAL_TOWN_NAMES.keys())
        n = len(towns)  # 40
        dim = 16
        vecs = np.ones((n, dim), dtype=np.float32)
        vecs = vecs / np.linalg.norm(vecs, axis=1, keepdims=True)
        np.save(t_dir / "vectors.npy", vecs)

        text = "buen hotel colonial"
        df_docs = pd.DataFrame(
            {
                "vector_row": np.arange(n, dtype=np.int64),
                "doc_id": [f"{i:016x}" for i in range(n)],
                "embedding_text": [text] * n,
                "raw_row": np.arange(n, dtype=np.int64),
                "town_id": towns,
                "town_name": [OFFICIAL_TOWN_NAMES[t] for t in towns],
                "region": [OFFICIAL_TOWN_REGIONS[t] for t in towns],
                "region_name": [REGION_MAP_ES[OFFICIAL_TOWN_REGIONS[t]] for t in towns],
                "type": ["Hotel"] * n,
                "type_es": ["Hotel"] * n,
                "polarity": np.array([5] * n, dtype=np.int8),
                "title": [""] * n,
                "title_orig": [""] * n,
                "review": [text] * n,
                "review_orig": [text] * n,
                "translated": np.array([False] * n, dtype=bool),
                "n_chars": [len(text)] * n,
                "n_words": [len(text.split())] * n,
                "title_missing": [True] * n,
                "review_short": [False] * n,
                "label_conflict": [False] * n,
                "lang_guess": ["es"] * n,
            }
        )
        docs_file = t_dir / "test_docs.parquet"
        df_docs.to_parquet(docs_file)

        docs_h = hashlib.sha1(
            "".join(df_docs["doc_id"].tolist()).encode("utf-8")
        ).hexdigest()
        texts_h = hashlib.sha1(
            "".join(df_docs["embedding_text"].tolist()).encode("utf-8")
        ).hexdigest()

        meta = {
            "model_name": "test_model",
            "dim": dim,
            "normalized": True,
            "metric": "cosine",
            "text_field": "embedding_text",
            "docs_hash": docs_h,
            "texts_hash": texts_h,
            "n_vectors": n,
            "created_at": "2026-11-01T12:00:00",
            "standin": True,
            "notes": "Test",
        }
        with open(t_dir / "meta.json", "w", encoding="utf-8") as f:
            json.dump(meta, f)

        # 1. Llamada por defecto en producción debe fallar en corpus sintético de 40 docs
        with pytest.raises(ValueError, match="Discrepancia en volumen esperado"):
            load_docs_and_vectors(docs_file, t_dir)

        # 2. Carga válida con expected_count explícito
        df_l, v_l, m_l = load_docs_and_vectors(docs_file, t_dir, expected_count=n, allow_standin=True)
        assert len(df_l) == n
        assert v_l.shape == (n, dim)
        assert v_l.dtype == np.float32

        # 3. Rechazar float64 con TypeError estricto
        np.save(t_dir / "vectors.npy", vecs.astype(np.float64))
        with pytest.raises(TypeError, match="float32"):
            load_docs_and_vectors(docs_file, t_dir, expected_count=n, allow_standin=True)

        # Restaurar vectors.npy válido
        np.save(t_dir / "vectors.npy", vecs)

        # 4. Rechazar archivo de docs inexistente
        with pytest.raises(FileNotFoundError):
            load_docs_and_vectors(t_dir / "no_existe.parquet", t_dir, expected_count=n, allow_standin=True)

        # 5. Rechazar carpeta de embeddings inexistente
        with pytest.raises(FileNotFoundError):
            load_docs_and_vectors(docs_file, t_dir / "no_dir", expected_count=n, allow_standin=True)

        # 6. Rechazar si faltan claves en meta.json
        meta_bad = meta.copy()
        del meta_bad["docs_hash"]
        with open(t_dir / "meta.json", "w", encoding="utf-8") as f:
            json.dump(meta_bad, f)
        with pytest.raises(ValueError, match="Faltan claves"):
            load_docs_and_vectors(docs_file, t_dir, expected_count=n, allow_standin=True)

        # 7. Rechazar discrepancia de hash de docs
        meta_bad = meta.copy()
        meta_bad["docs_hash"] = "hash_invalido"
        with open(t_dir / "meta.json", "w", encoding="utf-8") as f:
            json.dump(meta_bad, f)
        with pytest.raises(ValueError, match="docs_hash"):
            load_docs_and_vectors(docs_file, t_dir, expected_count=n, allow_standin=True)

        # 8. Rechazar discrepancia de hash de textos
        meta_bad = meta.copy()
        meta_bad["texts_hash"] = "hash_textos_invalido"
        with open(t_dir / "meta.json", "w", encoding="utf-8") as f:
            json.dump(meta_bad, f)
        with pytest.raises(ValueError, match="texts_hash"):
            load_docs_and_vectors(docs_file, t_dir, expected_count=n, allow_standin=True)


def test_mongo_vector_store():
    # Verifica que MongoVectorStore exponga la interfaz y maneje errores de conexión
    try:
        from pipeline.indexing.backends.mongo_store import MongoVectorStore

        # Instanciación correcta sin TypeError
        store = MongoVectorStore(
            uri="mongodb://127.0.0.1:99999/?serverSelectionTimeoutMS=200"
        )
        assert store.collection_name == "reviews"
        assert callable(store.get)
        assert callable(store.delete)
        assert callable(store.query)

        # Intentar conectar a URI inválida debe fallar claramente
        with pytest.raises(Exception):
            store.count()
    except ImportError:
        pytest.skip("pymongo no instalado")


def test_common_input_validations_all_backends(synthetic_data):
    # Verifica que todos los backends cumplan exactamente las mismas validaciones de entrada
    ids, vecs, metas, dim = synthetic_data
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
        tmp_p = Path(tmpdir)
        stores = [NumpyVectorStore()]
        if HAS_FAISS:
            stores.extend(
                [
                    FaissVectorStore(index_type="flat"),
                    FaissVectorStore(index_type="hnsw"),
                ]
            )
        if HAS_CHROMA:
            stores.append(ChromaVectorStore(storage_dir=tmp_p / "chroma_validations"))

        for s in stores:
            s.create(dim, metric="cosine")

            # 1. Consulta en corpus vacío retorna lista vacía
            assert s.query(vecs[0], k=5) == []

            # 2. k inválido (k <= 0)
            with pytest.raises(ValueError, match="k debe ser un entero positivo"):
                s.query(vecs[0], k=0)
            with pytest.raises(ValueError, match="k debe ser un entero positivo"):
                s.query(vecs[0], k=-3)

            # 3. Consulta con NaN en vector
            bad_q = vecs[0].copy()
            bad_q[0] = np.nan
            with pytest.raises(ValueError, match="NaN"):
                s.query(bad_q, k=5)

            # 4. Consulta con dimensión incompatible
            with pytest.raises(ValueError, match="Dimensión"):
                s.query(np.ones(dim + 4, dtype=np.float32), k=5)

            # 5. Upsert con vector 1D en vez de 2D
            with pytest.raises(ValueError, match="2D"):
                s.upsert(["id_bad"], np.ones(dim, dtype=np.float32))

            # 6. Upsert con dimensión incompatible
            with pytest.raises(ValueError, match="Dimensión incompatible"):
                s.upsert(["id_bad"], np.ones((1, dim + 2), dtype=np.float32))

            # 7. Upsert con discrepancia de conteo de IDs y vectores
            with pytest.raises(ValueError, match="Discrepancia"):
                s.upsert(["id1", "id2"], np.ones((1, dim), dtype=np.float32))

            # 8. Upsert con discrepancia de conteo de IDs y metadatas
            with pytest.raises(ValueError, match="Discrepancia"):
                s.upsert(
                    ["id1"], np.ones((1, dim), dtype=np.float32), [{"a": 1}, {"b": 2}]
                )

            # 9. Upsert con valores NaN o Inf
            bad_vec = np.ones((1, dim), dtype=np.float32)
            bad_vec[0, 0] = np.nan
            with pytest.raises(ValueError, match="NaN"):
                s.upsert(["id_nan"], bad_vec)

            bad_vec_inf = np.ones((1, dim), dtype=np.float32)
            bad_vec_inf[0, 0] = np.inf
            with pytest.raises(ValueError, match="infinitos"):
                s.upsert(["id_inf"], bad_vec_inf)

            # 10. Política consistente de IDs repetidos: prevalece el último sin desalineación
            v_dup = np.zeros((2, dim), dtype=np.float32)
            v_dup[0, 0] = 1.0
            v_dup[1, 1] = 1.0
            s.upsert(["dup_id", "dup_id"], v_dup, [{"val": 1}, {"val": 2}])
            assert s.count() == 1
            rec = s.get(["dup_id"])[0]
            assert rec is not None
            assert rec["metadata"]["val"] == 2
            assert pytest.approx(rec["vector"][1], abs=1e-3) == 1.0

            # 11. Consulta con filtro sin coincidencias retorna lista vacía
            assert s.query(vecs[0], k=5, where={"town_id": "PuebloInexistente"}) == []


def test_cross_backend_comparison_ground_truth(synthetic_data):
    # Compara NumPy como referencia exacta frente a FAISS Flat, FAISS HNSW y ChromaDB
    ids, vecs, metas, dim = synthetic_data
    n_sample = 80
    sample_ids = ids[:n_sample]
    sample_vecs = vecs[:n_sample]
    sample_metas = metas[:n_sample]

    np_store = NumpyVectorStore()
    np_store.create(dim, metric="cosine")
    np_store.upsert(sample_ids, sample_vecs, sample_metas)

    flat_store = None
    if HAS_FAISS:
        flat_store = FaissVectorStore(index_type="flat")
        flat_store.create(dim, metric="cosine")
        flat_store.upsert(sample_ids, sample_vecs, sample_metas)

    hnsw_store = None
    if HAS_FAISS:
        hnsw_store = FaissVectorStore(
            index_type="hnsw", m=32, ef_construction=200, ef_search=128
        )
        hnsw_store.create(dim, metric="cosine")
        hnsw_store.upsert(sample_ids, sample_vecs, sample_metas)

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
        chroma_store = None
        if HAS_CHROMA:
            chroma_store = ChromaVectorStore(storage_dir=Path(tmpdir) / "chroma_cmp")
            chroma_store.create(dim, metric="cosine")
            chroma_store.upsert(sample_ids, sample_vecs, sample_metas)

        for q_idx in [0, 15, 30]:
            q = sample_vecs[q_idx].copy()
            k = 5
            hits_np = np_store.query(q, k=k)
            assert len(hits_np) == k
            assert hits_np[0].doc_id == sample_ids[q_idx]

            # 1. Comparación NumPy vs FAISS Flat (exacto)
            if flat_store:
                hits_flat = flat_store.query(q, k=k)
                assert len(hits_flat) == k
                assert [h.doc_id for h in hits_flat] == [h.doc_id for h in hits_np]
                for h_f, h_np in zip(hits_flat, hits_np):
                    assert pytest.approx(h_f.score, abs=1e-5) == h_np.score

            # 2. Comparación NumPy vs ChromaDB (exacto en similitud coseno)
            if chroma_store:
                hits_ch = chroma_store.query(q, k=k)
                assert len(hits_ch) == k
                assert [h.doc_id for h in hits_ch] == [h.doc_id for h in hits_np]
                for h_c, h_np in zip(hits_ch, hits_np):
                    assert pytest.approx(h_c.score, abs=1e-4) == h_np.score

            # 3. Comparación NumPy vs FAISS HNSW (aproximado, verificando top-1 y alta cobertura)
            if hnsw_store:
                hits_hnsw = hnsw_store.query(q, k=k)
                assert len(hits_hnsw) == k
                assert hits_hnsw[0].doc_id == sample_ids[q_idx]
                common_ids = set(h.doc_id for h in hits_np).intersection(
                    h.doc_id for h in hits_hnsw
                )
                assert len(common_ids) >= 4

        # 4. Comparación bajo filtrado estructurado
        where = {"town_id": "Tulum", "polarity": {"$gte": 3}}
        hits_np_f = np_store.query(sample_vecs[0], k=10, where=where)
        assert len(hits_np_f) > 0

        if flat_store:
            hits_flat_f = flat_store.query(sample_vecs[0], k=10, where=where)
            assert [h.doc_id for h in hits_flat_f] == [h.doc_id for h in hits_np_f]

        if chroma_store:
            hits_ch_f = chroma_store.query(sample_vecs[0], k=10, where=where)
            assert [h.doc_id for h in hits_ch_f] == [h.doc_id for h in hits_np_f]


@pytest.mark.skipif(not HAS_CHROMA, reason="chromadb no disponible")
def test_chroma_metric_spaces():
    # Verifica que Chroma configure la métrica solicitada y maneje distancias correctamente
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
        tmp_p = Path(tmpdir)

        # 1. Cosine space
        st_cos = ChromaVectorStore(storage_dir=tmp_p / "cos")
        st_cos.create(8, metric="cosine")
        assert st_cos.collection.metadata.get("hnsw:space") == "cosine"

        # 2. IP space
        st_ip = ChromaVectorStore(storage_dir=tmp_p / "ip")
        st_ip.create(8, metric="dot")
        assert st_ip.collection.metadata.get("hnsw:space") == "ip"

        # 3. L2 space
        st_l2 = ChromaVectorStore(storage_dir=tmp_p / "l2")
        st_l2.create(8, metric="l2")
        assert st_l2.collection.metadata.get("hnsw:space") == "l2"


def test_mongo_store_unit_mock_and_validations():
    # Pruebas unitarias de validaciones y lógica interna de MongoVectorStore con mocks
    try:
        from pipeline.indexing.backends.mongo_store import MongoVectorStore
    except ImportError:
        pytest.skip("pymongo no disponible")

    store = MongoVectorStore()
    mock_col = MagicMock()
    store._col = mock_col
    dim = 16

    # 1. Detección de índice existente incompatible por dimensión
    mock_col.list_search_indexes.return_value = [
        {
            "name": "vector_index",
            "latestDefinition": {
                "fields": [
                    {
                        "type": "vector",
                        "path": "embedding",
                        "numDimensions": 128,
                        "similarity": "cosine",
                    }
                ]
            },
        }
    ]
    with pytest.raises(ValueError, match="numDimensions"):
        store.create(dim=16, metric="cosine")

    # 2. Detección de índice existente incompatible por métrica
    mock_col.list_search_indexes.return_value = [
        {
            "name": "vector_index",
            "latestDefinition": {
                "fields": [
                    {
                        "type": "vector",
                        "path": "embedding",
                        "numDimensions": 16,
                        "similarity": "dotProduct",
                    }
                ]
            },
        }
    ]
    with pytest.raises(ValueError, match="similarity"):
        store.create(dim=16, metric="cosine")

    # 3. Timeout explícito al crear índice si no está queryable
    mock_col.list_search_indexes.side_effect = lambda *args: []
    with pytest.raises(TimeoutError, match="vector_index"):
        store.create(dim=16, metric="cosine", timeout=1)

    # 4. Protección contra sobrescritura accidental de _id y embedding por metadatos
    store.dim = dim
    vec = np.ones((1, dim), dtype=np.float32)
    store.upsert(
        ["doc_sec_01"],
        vec,
        [{"_id": "malicious_override", "embedding": [999.0], "town_id": "Tulum"}],
    )
    mock_col.bulk_write.assert_called_once()
    ops = mock_col.bulk_write.call_args[0][0]
    doc = ops[0]._doc
    assert doc["_id"] == "doc_sec_01"
    assert doc["embedding"] == vec[0].tolist()
    assert doc["town_id"] == "Tulum"

    # 5. Persistencia de configuración (save y load)
    with tempfile.TemporaryDirectory() as tmpdir:
        save_p = Path(tmpdir) / "mongo_cfg"
        store.save(save_p)

        store_rel = MongoVectorStore()
        store_rel.load(save_p)
        assert store_rel.dim == dim
        assert store_rel.metric == "cosine"
        assert store_rel.collection_name == "reviews"


def test_destination_vector_indexing_across_backends():
    # Verifica que los backends vectoriales mantengan índices independientes para los 40 destinos
    from pipeline.destination_profiles.profile_builder import compute_destinations_hash
    from pipeline.indexing.build_index import build_destination_index

    np.random.seed(42)
    n = 40
    dim = 16
    ids = [f"dest_{i + 1:03d}" for i in range(n)]
    raw_vecs = np.random.randn(n, dim).astype(np.float32)
    vectors = raw_vecs / np.linalg.norm(raw_vecs, axis=1, keepdims=True)

    metadatas = [
        {
            "destination_id": ids[i],
            "town_id": f"Town_{i + 1}",
            "town_name": f"Pueblo {i + 1}",
            "region": "Region_Test",
            "contract_version": "1.3.0",
        }
        for i in range(n)
    ]

    # 1. Backend NumPy para destinos
    np_store = NumpyVectorStore()
    np_store.create(dim, metric="cosine")
    np_store.upsert(ids=ids, vectors=vectors, metadatas=metadatas)
    assert np_store.count() == 40
    hits = np_store.query(vectors[0], k=3)
    assert len(hits) == 3
    assert hits[0].doc_id == "dest_001"
    assert hits[0].score == pytest.approx(1.0, abs=1e-4)
    assert hits[0].metadata["town_name"] == "Pueblo 1"

    # 2. Backend FAISS para destinos
    if HAS_FAISS:
        faiss_store = FaissVectorStore(index_type="flat")
        faiss_store.create(dim, metric="cosine")
        faiss_store.upsert(ids=ids, vectors=vectors, metadatas=metadatas)
        assert faiss_store.count() == 40
        f_hits = faiss_store.query(vectors[0], k=3)
        assert f_hits[0].doc_id == "dest_001"

    # 3. Backend ChromaDB para destinos con colección independiente 'p3_destinations'
    if HAS_CHROMA:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_chroma:
            chroma_store = ChromaVectorStore(
                storage_dir=tmp_chroma, collection_name="p3_destinations"
            )
            chroma_store.create(dim, metric="cosine")
            chroma_store.upsert(ids=ids, vectors=vectors, metadatas=metadatas)
            assert chroma_store.count() == 40
            c_hits = chroma_store.query(vectors[0], k=3)
            assert c_hits[0].doc_id == "dest_001"

    # 4. Pipeline CLI build_destination_index
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_p = Path(tmpdir)
        emb_dir = tmp_p / "dest_emb"
        emb_dir.mkdir()
        out_dir = tmp_p / "dest_idx"
        out_dir.mkdir()

        # Crear destinations.parquet
        df_dest = pd.DataFrame(
            [
                {
                    "destination_id": ids[i],
                    "town_id": f"Town_{i + 1}",
                    "town_name": f"Pueblo {i + 1}",
                    "region": "Region_Test",
                    "region_name": "Region Test",
                    "n_reviews": 10,
                    "polarity_mean": 4.5,
                    "polarity_std": 0.5,
                    "pol_1_pct": 0.0,
                    "pol_2_pct": 0.0,
                    "pol_3_pct": 0.0,
                    "pol_4_pct": 50.0,
                    "pol_5_pct": 50.0,
                    "hotel_count": 5,
                    "hotel_pct": 50.0,
                    "restaurant_count": 5,
                    "restaurant_pct": 50.0,
                    "attractive_count": 0,
                    "attractive_pct": 0.0,
                    "other_count": 0,
                    "other_pct": 0.0,
                    "profile_text": f"Perfil descriptivo del pueblo {i + 1}",
                    "contract_version": "1.3.0",
                }
                for i in range(40)
            ]
        )
        dest_parquet = tmp_p / "data03_destinations.parquet"
        df_dest.to_parquet(dest_parquet, index=False)
        d_hash = compute_destinations_hash(df_dest)

        # Guardar town_vectors.npy y meta.json
        np.save(emb_dir / "town_vectors.npy", vectors)
        meta = {
            "model_name": "destination_encoder_v1",
            "dim": dim,
            "normalized": True,
            "metric": "cosine",
            "destinations_hash": d_hash,
            "destination_ids": ids,
            "n_vectors": 40,
            "created_at": "2026-11-01T15:00:00",
            "standin": True,
            "notes": "Prueba de indexación de destinos",
        }
        with open(emb_dir / "meta.json", "w", encoding="utf-8") as f:
            json.dump(meta, f)

        build_destination_index(
            backend_name="numpy",
            embeddings_dir=emb_dir,
            out_dir=out_dir,
            destinations_path=dest_parquet,
            allow_standin=True,
        )

        assert (out_dir / "index_meta.json").exists()
        with open(out_dir / "index_meta.json", "r", encoding="utf-8") as f:
            idx_meta = json.load(f)
        assert idx_meta["target"] == "destinations"
        assert idx_meta["n_vectors"] == 40


# FASE 5.4: Verificación de Métricas e Ingestión Standin (DB-01 / DB-02)

def test_build_index_reads_metric_from_meta():
    from pipeline.indexing.backends.numpy_store import NumpyVectorStore
    from pipeline.indexing.build_index import build_index
    from pipeline.preprocessing.documents.town_map import OFFICIAL_TOWN_NAMES, OFFICIAL_TOWN_REGIONS, REGION_MAP_ES

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_p = Path(tmpdir)
        emb_dir = tmp_p / "emb"
        emb_dir.mkdir()
        out_dir = tmp_p / "idx"
        out_dir.mkdir()

        n = 5
        dim = 8
        vecs = np.random.randn(n, dim).astype(np.float32)
        np.save(emb_dir / "vectors.npy", vecs)

        meta = {
            "model_name": "test_metric_model",
            "dim": dim,
            "normalized": False,
            "metric": "euclidean",
            "text_field": "embedding_text",
            "docs_hash": "a" * 40,
            "texts_hash": "b" * 40,
            "n_vectors": n,
            "created_at": "2026-11-01T12:00:00",
            "standin": True,
            "notes": "Prueba de métrica euclidiana",
        }
        with open(emb_dir / "meta.json", "w", encoding="utf-8") as f:
            json.dump(meta, f)

        towns = list(OFFICIAL_TOWN_NAMES.keys())[:n]
        df_docs = pd.DataFrame(
            {
                "vector_row": np.arange(n, dtype=np.int64),
                "doc_id": [f"{i:016x}" for i in range(n)],
                "embedding_text": [f"Text {i}" for i in range(n)],
                "raw_row": np.arange(n, dtype=np.int64),
                "town_id": towns,
                "town_name": [OFFICIAL_TOWN_NAMES[t] for t in towns],
                "region": [OFFICIAL_TOWN_REGIONS[t] for t in towns],
                "region_name": [REGION_MAP_ES[OFFICIAL_TOWN_REGIONS[t]] for t in towns],
                "type": ["Hotel"] * n,
                "type_es": ["Hotel"] * n,
                "polarity": np.array([5] * n, dtype=np.int8),
                "title": [""] * n,
                "title_orig": [""] * n,
                "review": [f"Text {i}" for i in range(n)],
                "review_orig": [f"Text {i}" for i in range(n)],
                "translated": np.array([False] * n, dtype=bool),
                "n_chars": [6] * n,
                "n_words": [2] * n,
                "title_missing": [True] * n,
                "review_short": [False] * n,
                "label_conflict": [False] * n,
                "lang_guess": ["es"] * n,
            }
        )
        docs_p = tmp_p / "docs.parquet"
        df_docs.to_parquet(docs_p)
        meta["docs_hash"] = hashlib.sha1("".join(df_docs["doc_id"].tolist()).encode("utf-8")).hexdigest()
        meta["texts_hash"] = hashlib.sha1("".join(df_docs["embedding_text"].tolist()).encode("utf-8")).hexdigest()
        with open(emb_dir / "meta.json", "w", encoding="utf-8") as f:
            json.dump(meta, f)

        # Ingestión permitiendo standin explícito
        build_index("numpy", emb_dir, out_dir, docs_path=docs_p, expected_count=n, allow_standin=True)

        store = NumpyVectorStore()
        store.load(out_dir)
        assert store.metric == "euclidean"


# FASE 5.5: Pruebas Negativas de Métrica, Destinos y Anti-Standin (DB-01 / DB-02)

def test_check_destination_embeddings_rejects_missing_metric():
    from pipeline.embeddings.check_embeddings import check_destination_embeddings_contract
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_p = Path(tmpdir)
        vecs = np.random.randn(40, 8).astype(np.float32)
        np.save(tmp_p / "town_vectors.npy", vecs)
        meta = {
            "model_name": "test_model",
            "dim": 8,
            "normalized": False,
            "destinations_hash": "a" * 64,
            "destination_ids": [f"dest_{i:03d}" for i in range(40)],
            "n_vectors": 40,
            "created_at": "2026-11-01T12:00:00",
            "standin": True,
            "notes": "Sin metrica",
        }
        with open(tmp_p / "meta.json", "w", encoding="utf-8") as f:
            json.dump(meta, f)
        # Debe fallar al no tener metric
        assert check_destination_embeddings_contract(tmp_p, allow_standin=True) is False


def test_check_destination_embeddings_rejects_missing_destination_ids():
    from pipeline.embeddings.check_embeddings import check_destination_embeddings_contract
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_p = Path(tmpdir)
        vecs = np.random.randn(40, 8).astype(np.float32)
        np.save(tmp_p / "town_vectors.npy", vecs)
        meta = {
            "model_name": "test_model",
            "dim": 8,
            "normalized": False,
            "metric": "cosine",
            "destinations_hash": "a" * 64,
            "n_vectors": 40,
            "created_at": "2026-11-01T12:00:00",
            "standin": True,
            "notes": "Sin destination_ids",
        }
        with open(tmp_p / "meta.json", "w", encoding="utf-8") as f:
            json.dump(meta, f)
        # Debe fallar al no tener destination_ids
        assert check_destination_embeddings_contract(tmp_p, allow_standin=True) is False


def test_check_destination_embeddings_rejects_swapped_order():
    from pipeline.destination_profiles.profile_builder import compute_destinations_hash
    from pipeline.embeddings.check_embeddings import check_destination_embeddings_contract

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_p = Path(tmpdir)
        ids = [f"dest_{i:03d}" for i in range(40)]
        vecs = np.random.randn(40, 8).astype(np.float32)
        np.save(tmp_p / "town_vectors.npy", vecs)

        df_dest = pd.DataFrame([
            {
                "destination_id": ids[i],
                "town_id": f"Town_{i + 1}",
                "town_name": f"Pueblo {i + 1}",
                "region": "Region_Test",
                "region_name": "Region Test",
                "n_reviews": 10,
                "polarity_mean": 4.5,
                "polarity_std": 0.5,
                "pol_1_pct": 0.0,
                "pol_2_pct": 0.0,
                "pol_3_pct": 0.0,
                "pol_4_pct": 50.0,
                "pol_5_pct": 50.0,
                "hotel_count": 5,
                "hotel_pct": 50.0,
                "restaurant_count": 5,
                "restaurant_pct": 50.0,
                "attractive_count": 0,
                "attractive_pct": 0.0,
                "other_count": 0,
                "other_pct": 0.0,
                "profile_text": f"Perfil descriptivo del pueblo {i + 1}",
                "contract_version": "1.3.0",
            }
            for i in range(40)
        ])
        dest_p = tmp_p / "destinations.parquet"
        df_dest.to_parquet(dest_p, index=False)
        d_hash = compute_destinations_hash(df_dest)

        # Invertir el orden de los IDs en meta.json
        meta = {
            "model_name": "test_model",
            "dim": 8,
            "normalized": False,
            "metric": "cosine",
            "destinations_hash": d_hash,
            "destination_ids": list(reversed(ids)),
            "n_vectors": 40,
            "created_at": "2026-11-01T12:00:00",
            "standin": True,
            "notes": "Orden invertido",
        }
        with open(tmp_p / "meta.json", "w", encoding="utf-8") as f:
            json.dump(meta, f)

        # Debe fallar por orden no coincidente
        assert check_destination_embeddings_contract(tmp_p, destinations_path=dest_p, allow_standin=True) is False


def test_check_destination_embeddings_rejects_missing_destinations_path_in_production():
    from pipeline.embeddings.check_embeddings import check_destination_embeddings_contract
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_p = Path(tmpdir)
        vecs = np.random.randn(40, 8).astype(np.float32)
        np.save(tmp_p / "town_vectors.npy", vecs)
        meta = {
            "model_name": "test_model",
            "dim": 8,
            "normalized": False,
            "metric": "cosine",
            "destinations_hash": "a" * 64,
            "destination_ids": [f"dest_{i:03d}" for i in range(40)],
            "n_vectors": 40,
            "created_at": "2026-11-01T12:00:00",
            "standin": False,
            "notes": "Sin archivo destinos en produccion",
        }
        with open(tmp_p / "meta.json", "w", encoding="utf-8") as f:
            json.dump(meta, f)

        # En produccion (allow_standin=False) sin destinations_path existente -> debe rechazar
        fake_dest = tmp_p / "inexistente.parquet"
        assert check_destination_embeddings_contract(tmp_p, destinations_path=fake_dest, allow_standin=False) is False
