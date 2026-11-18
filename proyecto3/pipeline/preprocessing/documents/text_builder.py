#Construcción del texto unificado para embeddings

PUNCT_ENDS = (".", "!", "?", "…", ":")


def build_embedding_text(title: str, review: str) -> tuple[str, str]:
    # Función pura e idempotente para construir el texto de embedding
    # Devuelve (embedding_text, rama_utilizada)
    t = title.strip() if title else ""
    r = review.strip() if review else ""

    if not t:
        return r, "missing_title"

    # Comparación insensible a mayúsculas sobre los primeros 40 caracteres
    # Si el título es prefijo del inicio de la reseña, no duplicarlo
    t_prefix = t[:40].lower()
    r_prefix = r[: len(t_prefix)].lower()

    if len(t_prefix) >= 4 and r_prefix == t_prefix:
        return r, "title_is_prefix"

    if t.endswith(PUNCT_ENDS):
        return f"{t} {r}", "title_ends_punct"

    return f"{t}. {r}", "default_joined"


def build_all_embedding_texts(
    titles: list[str], reviews: list[str]
) -> tuple[list[str], dict, list[dict]]:
    # Procesa todas las tuplas de (title, review) eficientemente
    texts = []
    counts = {
        "missing_title": 0,
        "title_is_prefix": 0,
        "title_ends_punct": 0,
        "default_joined": 0,
    }
    examples = {k: [] for k in counts}

    for t, r in zip(titles, reviews):
        emb_text, branch = build_embedding_text(t, r)
        texts.append(emb_text)
        counts[branch] += 1
        if len(examples[branch]) < 5:
            examples[branch].append(
                {
                    "title": t,
                    "review_snippet": r[:60],
                    "embedding_text_snippet": emb_text[:80],
                }
            )

    return texts, counts, examples
