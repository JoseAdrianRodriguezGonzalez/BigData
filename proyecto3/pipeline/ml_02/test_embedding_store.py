
import shutil
from pathlib import Path

import numpy as np

from pipeline.embeddings.text_builder import EmbeddingInput
from pipeline.embeddings.batch_generator import EmbeddingBatch
from pipeline.embeddings.embedding_store import EmbeddingStore


def main():

    test_dir = Path("artifacts/test_embedding_store")

    if test_dir.exists():
        shutil.rmtree(test_dir)

    data = EmbeddingInput(
        ids=["doc_1", "doc_2", "doc_3", "doc_4"],
        texts=["Texto uno", "Texto dos", "Texto tres", "Texto cuatro"],
        metadata=[
            {"entity_type": "document"}
            for _ in range(4)
        ],
    )

    config = {
        "model_name": "modelo_prueba",
        "model_id": "modelo_prueba",
        "dimension": 3,
        "normalized": False,
        "metric": "cosine",
    }

    store = EmbeddingStore(
        dataset_name="test",
        data=data,
        config=config,
        output_dir=test_dir,
    )

    start = store.open()

    # Primer lote: dos vectores.
    batch1 = EmbeddingBatch(
        ids=data.ids[:2],
        texts=data.texts[:2],
        metadata=data.metadata[:2],
        vectors=np.array(
            [
                [1, 0, 0],
                [0, 1, 0],
            ],
            dtype=np.float32,
        ),
    )

    store.write_batch(start, batch1)

    # Simulamos una interrupción.
    del store

    # Recuperamos el almacenamiento.
    store = EmbeddingStore(
        dataset_name="test",
        data=data,
        config=config,
        output_dir=test_dir,
    )

    start = store.open(resume=True)

    assert start == 2, (
        f"Se esperaba reanudar en 2, se obtuvo {start}"
    )

    # Segundo lote.
    batch2 = EmbeddingBatch(
        ids=data.ids[2:],
        texts=data.texts[2:],
        metadata=data.metadata[2:],
        vectors=np.array(
            [
                [0, 0, 1],
                [1, 1, 0],
            ],
            dtype=np.float32,
        ),
    )

    store.write_batch(start, batch2)

    # Finalizamos con metadatos de prueba.
    store.finalize({
        "model_name": "modelo_prueba",
        "dim": 3,
        "normalized": False,
        "metric": "cosine",
        "text_field": "texto",
        "docs_hash": "0" * 40,
        "texts_hash": "0" * 40,
        "n_vectors": 4,
        "created_at": "2026-11-07T00:00:00+00:00",
        "standin": False,
        "notes": "Prueba local de almacenamiento.",
    })

    vectors = np.load(
        test_dir / "vectors.npy"
    )

    assert vectors.shape == (4, 3)
    assert vectors.dtype == np.float32
    assert np.isfinite(vectors).all()

    assert (test_dir / "meta.json").exists()
    assert not (test_dir / "progress.json").exists()

    print("\n" + "=" * 60)
    print("PRUEBA DE ALMACENAMIENTO COMPLETADA")
    print("=" * 60)
    print("Forma:", vectors.shape)
    print("Tipo:", vectors.dtype)
    print("Reanudación: correcta")
    print("Finalización: correcta")


if __name__ == "__main__":
    main()
