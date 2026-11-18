import pytest
import numpy as np
from pipeline.indexing.backends.mongo_store import MongoVectorStore

try:
    import pymongo

    client = pymongo.MongoClient(
        "mongodb://127.0.0.1:27017/?directConnection=true", serverSelectionTimeoutMS=500
    )
    client.server_info()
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


@pytest.mark.integration
@pytest.mark.skipif(not HAS_MONGO, reason="MongoDB Atlas Local no disponible")
def test_mongo_store_live(synthetic_data):
    ids, vecs, metas, dim = synthetic_data
    store = MongoVectorStore(db_name="test_proyecto3", collection_name="test_reviews")
    store.create(dim, metric="cosine")
    store.upsert(ids[:20], vecs[:20], metas[:20])

    assert store.count() >= 20
    rec = store.get([ids[0]])
    assert rec[0] is not None
    assert rec[0]["doc_id"] == ids[0]

    hits = store.query(vecs[0], k=5)
    assert len(hits) <= 5

    store.delete([ids[0]])
    assert store.get([ids[0]])[0] is None
