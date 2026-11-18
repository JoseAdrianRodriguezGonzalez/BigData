#Validación estricta del contrato de datos
import pandas as pd
import numpy as np

from pipeline.preprocessing.documents.town_map import OFFICIAL_TOWN_NAMES, OFFICIAL_TOWN_REGIONS, REGION_MAP_ES

EXPECTED_COLUMNS = [
    "vector_row",
    "doc_id",
    "raw_row",
    "town_id",
    "town_name",
    "region",
    "region_name",
    "type",
    "type_es",
    "polarity",
    "title",
    "title_orig",
    "review",
    "review_orig",
    "translated",
    "embedding_text",
    "n_chars",
    "n_words",
    "title_missing",
    "review_short",
    "label_conflict",
    "lang_guess",
]

EXPECTED_TYPES = {
    "Hotel": "Hotel",
    "Restaurant": "Restaurante",
    "Attractive": "Atractivo",
}

BOOLEAN_COLUMNS = ["translated", "title_missing", "review_short", "label_conflict"]
INTEGER_COLUMNS = ["raw_row", "vector_row", "n_chars", "n_words"]


def validate_docs(df: pd.DataFrame, expected_count: int = 207834) -> None:
    # Valida exhaustivamente que el DataFrame cumpla todos los invariantes del contrato de datos

    # 1. Columnas presentes
    missing_cols = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Faltan columnas requeridas en el DataFrame: {missing_cols}")

    extra_cols = [c for c in df.columns if c not in EXPECTED_COLUMNS]
    if extra_cols:
        raise ValueError(
            f"Columnas adicionales no permitidas por el contrato: {extra_cols}"
        )

    # 2. Conteo de filas
    if len(df) != expected_count:
        raise ValueError(
            f"Invariante de conteo violado: se esperaban {expected_count} filas, encontradas {len(df)}"
        )

    # 3. Sin valores nulos
    null_counts = df.isna().sum()
    if null_counts.any():
        cols_with_nulls = null_counts[null_counts > 0].to_dict()
        raise ValueError(f"Valores nulos prohibidos en data03_docs: {cols_with_nulls}")

    # 4. Invariante de vector_row consecutivo 0..N-1 y tipo entero
    if not np.issubdtype(df["vector_row"].dtype, np.integer):
        raise ValueError(
            f"vector_row debe ser de tipo entero, encontrado {df['vector_row'].dtype}"
        )

    expected_rows = np.arange(len(df), dtype=np.int64)
    if not np.array_equal(df["vector_row"].values, expected_rows):
        raise ValueError(
            "Invariante de vector_row violado: no es una secuencia consecutiva 0..N-1"
        )

    # 5. Invariante de orden canónico: raw_row estrictamente monótono creciente
    if not np.issubdtype(df["raw_row"].dtype, np.integer):
        raise ValueError(
            f"raw_row debe ser de tipo entero, encontrado {df['raw_row'].dtype}"
        )

    if len(df) > 1:
        raw_diffs = np.diff(df["raw_row"].values)
        if not (raw_diffs > 0).all():
            raise ValueError(
                "Invariante de orden canónico violado: raw_row debe ser estrictamente creciente"
            )

    # 6. Invariante de doc_id único y formato (16 hex)
    n_unique_ids = df["doc_id"].nunique()
    if n_unique_ids != len(df):
        raise ValueError(
            f"Invariante de unicidad violado: doc_id tiene {len(df) - n_unique_ids} duplicados"
        )

    invalid_ids = df[~df["doc_id"].str.match(r"^[0-9a-f]{16}$")]
    if not invalid_ids.empty:
        raise ValueError(
            f"doc_id con formato hexadecimal inválido (ej: {invalid_ids['doc_id'].iloc[0]})"
        )

    # 7. Invariante de tipos válidos y mapeo biunívoco type -> type_es
    invalid_types = df[~df["type"].isin(EXPECTED_TYPES.keys())]
    if not invalid_types.empty:
        raise ValueError(
            f"Tipos de documento inválidos: {invalid_types['type'].unique().tolist()}"
        )

    mismatched_es = df[df["type_es"] != df["type"].map(EXPECTED_TYPES)]
    if not mismatched_es.empty:
        raise ValueError(
            f"Inconsistencia entre type y type_es en {len(mismatched_es)} filas"
        )

    # 8. Invariante de regiones válidas y mapeo region -> region_name
    invalid_regions = df[~df["region"].isin(REGION_MAP_ES.keys())]
    if not invalid_regions.empty:
        raise ValueError(
            f"Regiones inválidas encontradas: {invalid_regions['region'].unique().tolist()}"
        )

    mismatched_reg = df[df["region_name"] != df["region"].map(REGION_MAP_ES)]
    if not mismatched_reg.empty:
        raise ValueError(
            f"Inconsistencia entre region y region_name en {len(mismatched_reg)} filas"
        )

    # 9. Invariante de polaridad (int8 estricto y valores en 1..5)
    if df["polarity"].dtype != np.int8 and str(df["polarity"].dtype) != "int8":
        raise ValueError(
            f"Tipo de polaridad debe ser estrictamente int8, encontrado {df['polarity'].dtype}"
        )

    invalid_pols = df[~df["polarity"].isin([1, 2, 3, 4, 5])]
    if not invalid_pols.empty:
        raise ValueError(
            f"Valores de polaridad fuera de rango 1..5: {invalid_pols['polarity'].unique().tolist()}"
        )

    # 10. Tipos booleanos estrictos
    for b_col in BOOLEAN_COLUMNS:
        if not np.issubdtype(df[b_col].dtype, np.bool_):
            raise ValueError(
                f"La columna {b_col} debe ser booleana, encontrado {df[b_col].dtype}"
            )

    # 11. Tipos enteros estrictos y consistencia de conteos de caracteres y palabras
    for i_col in INTEGER_COLUMNS:
        if not np.issubdtype(df[i_col].dtype, np.integer):
            raise ValueError(
                f"La columna {i_col} debe ser de tipo entero, encontrado {df[i_col].dtype}"
            )

    calc_chars = df["embedding_text"].str.len().values
    if not np.array_equal(df["n_chars"].values, calc_chars):
        raise ValueError(
            "Inconsistencia en n_chars con respecto a la longitud real de embedding_text"
        )

    calc_words = df["embedding_text"].str.split().str.len().values
    if not np.array_equal(df["n_words"].values, calc_words):
        raise ValueError(
            "Inconsistencia en n_words con respecto al conteo de palabras de embedding_text"
        )

    # 12. Reglas de texto: reseñas y embedding_text no vacíos
    empty_reviews = df[df["review"].str.strip() == ""]
    if not empty_reviews.empty:
        raise ValueError(f"Campo review vacío en {len(empty_reviews)} filas")

    empty_embs = df[df["embedding_text"].str.strip() == ""]
    if not empty_embs.empty:
        raise ValueError(f"embedding_text vacío en {len(empty_embs)} filas")

    # Relación title_missing con title vacío
    bad_title_missing = df[(df["title"].str.strip() == "") != df["title_missing"]]
    if not bad_title_missing.empty:
        raise ValueError(
            f"Inconsistencia en title_missing respecto al contenido de title en {len(bad_title_missing)} filas"
        )

    # 13. Dominio de lang_guess en el corpus limpio (estrictamente es o en)
    invalid_langs = df[~df["lang_guess"].isin(["es", "en"])]
    if not invalid_langs.empty:
        raise ValueError(
            f"Valores de lang_guess fuera del dominio oficial ('es', 'en'): {invalid_langs['lang_guess'].unique().tolist()}"
        )

    # 14. Cobertura geográfica y validación estricta de pueblos mágicos
    n_towns = df["town_id"].nunique()
    if expected_count >= 40:
        if n_towns != 40:
            raise ValueError(
                f"Se esperaban exactamente 40 pueblos únicos, encontrados {n_towns}"
            )
    else:
        if n_towns != expected_count:
            raise ValueError(
                f"Se esperaban {expected_count} pueblos únicos en conjunto reducido, encontrados {n_towns}"
            )

    # Validación determinista contra el catálogo canónico oficial
    unknown_town_ids = df[~df["town_id"].isin(OFFICIAL_TOWN_NAMES.keys())]
    if not unknown_town_ids.empty:
        raise ValueError(
            f"Pueblos con town_id fuera del catálogo oficial: {unknown_town_ids['town_id'].unique().tolist()}"
        )

    mismatched_town_names = df[df["town_name"] != df["town_id"].map(OFFICIAL_TOWN_NAMES)]
    if not mismatched_town_names.empty:
        raise ValueError(
            f"Inconsistencia entre town_id y town_name en {len(mismatched_town_names)} filas"
        )

    mismatched_town_regions = df[df["region"] != df["town_id"].map(OFFICIAL_TOWN_REGIONS)]
    if not mismatched_town_regions.empty:
        raise ValueError(
            f"Inconsistencia entre town_id y region en {len(mismatched_town_regions)} filas"
        )

    return None
