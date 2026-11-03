#Segmentación de textos largos para modelos con ventana limitada
import pandas as pd


def chunk_text(text: str, max_words: int = 300, overlap_words: int = 50) -> list[str]:
    # Función pura e idempotente para dividir texto en fragmentos con solapamiento
    if not text:
        return [""]
    words = text.split()
    if len(words) <= max_words:
        return [text]

    step = max_words - overlap_words
    if step <= 0:
        raise ValueError("max_words debe ser estrictamente mayor que overlap_words")

    chunks = []
    for i in range(0, len(words), step):
        chunk_words = words[i : i + max_words]
        chunks.append(" ".join(chunk_words))
        if i + max_words >= len(words):
            break

    return chunks


def build_chunks_dataframe(
    doc_ids: list[str], texts: list[str], max_words: int = 300, overlap_words: int = 50
) -> pd.DataFrame:
    # Genera DataFrame de fragmentos con columnas (doc_id, chunk_id, chunk_text, orden)
    rows = []
    for doc_id, text in zip(doc_ids, texts):
        c_list = chunk_text(text, max_words=max_words, overlap_words=overlap_words)
        for order, chunk_t in enumerate(c_list):
            chunk_id = f"{doc_id}_c{order:02d}"
            rows.append(
                {
                    "doc_id": doc_id,
                    "chunk_id": chunk_id,
                    "chunk_text": chunk_t,
                    "orden": int(order),
                }
            )
    return pd.DataFrame(rows)
