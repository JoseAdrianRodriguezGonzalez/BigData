
from dataclasses import dataclass
from typing import Iterator

import numpy as np

from pipeline.embeddings.model_loader import load_ml02_model
from pipeline.embeddings.text_builder import EmbeddingInput


@dataclass
class EmbeddingBatch:
    ids: list[str]
    texts: list[str]
    metadata: list[dict]
    vectors: np.ndarray


def generate_embedding_batches(
    model,
    config: dict,
    data: EmbeddingInput,
    batch_size: int = 32,
) -> Iterator[EmbeddingBatch]:
    """
    Genera embeddings por lotes.

    El texto original se conserva en data.texts.
    El prefijo se añade únicamente al texto enviado al modelo.
    """

    if batch_size <= 0:
        raise ValueError("batch_size debe ser mayor que cero.")

    if not (
        len(data.ids) == len(data.texts) == len(data.metadata)
    ):
        raise ValueError(
            "IDs, textos y metadatos tienen longitudes diferentes."
        )

    prefix = config.get("document_prefix", "")
    normalize = config.get("normalized", True)

    total = len(data.ids)

    for start in range(0, total, batch_size):

        end = min(start + batch_size, total)

        batch_ids = data.ids[start:end]
        original_texts = data.texts[start:end]
        batch_metadata = data.metadata[start:end]

        model_texts = [
            f"{prefix}{text}"
            for text in original_texts
        ]

        vectors = model.encode(
            model_texts,
            batch_size=batch_size,
            convert_to_numpy=True,
            normalize_embeddings=normalize,
            show_progress_bar=False,
        )

        vectors = np.asarray(vectors, dtype=np.float32)

        expected_shape = (
            len(batch_ids),
            int(config["dimension"]),
        )

        if vectors.shape != expected_shape:
            raise ValueError(
                f"Dimensión incorrecta: {vectors.shape}. "
                f"Esperada: {expected_shape}"
            )

        if not np.isfinite(vectors).all():
            raise ValueError(
                f"Se encontraron valores NaN o Inf "
                f"en el lote {start}:{end}."
            )

        yield EmbeddingBatch(
            ids=batch_ids,
            texts=original_texts,
            metadata=batch_metadata,
            vectors=vectors,
        )


def generate_single_batch(
    data: EmbeddingInput,
    batch_size: int = 32,
    device=None,
):
    """
    Función auxiliar para probar la generación
    de embeddings sin procesar todo el conjunto.
    """

    model, config = load_ml02_model(device=device)

    generator = generate_embedding_batches(
        model=model,
        config=config,
        data=data,
        batch_size=batch_size,
    )

    return next(generator, None)
