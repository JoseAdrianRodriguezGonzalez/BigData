#Tratamiento de valores faltantes y longitud de texto
import pandas as pd


def apply_missing_and_length_flags(
    clean_titles: list[str],
    clean_reviews: list[str],
) -> tuple[list[str], pd.Series, pd.Series, pd.Series]:
    # Evalúa condiciones de vacío y longitud mínima
    # 1. Title vacío o solo espacios -> title_clean = "" y title_missing = True
    processed_titles = []
    title_missing_list = []
    for t in clean_titles:
        if not t or t.strip() == "":
            processed_titles.append("")
            title_missing_list.append(True)
        else:
            processed_titles.append(t)
            title_missing_list.append(False)

    # 2. Review vacía -> máscara booleana para exclusión
    empty_review_list = [not r or r.strip() == "" for r in clean_reviews]

    # 3. Review corta: len < 20 caracteres (solo bandera, no se excluye)
    review_short_list = [len(r) < 20 for r in clean_reviews]

    return (
        processed_titles,
        pd.Series(title_missing_list, dtype="bool"),
        pd.Series(empty_review_list, dtype="bool"),
        pd.Series(review_short_list, dtype="bool"),
    )
