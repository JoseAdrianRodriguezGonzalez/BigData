import csv
from pathlib import Path
import pytest

from pipeline.ingestion.loader import load_raw, check_structure
from pipeline.ingestion.validator import validate_data, parse_readme_towns
from pipeline.ingestion.duplicates import detect_duplicates


@pytest.fixture
def synthetic_csv_path(tmp_path: Path) -> Path:
    # Genera un CSV sintético con todos los casos de prueba requeridos
    csv_file = tmp_path / "synthetic_test.csv"
    rows = [
        ["Title", "Review", "Polarity", "Town", "Region", "Type"],
        # 0: Fila base con reseña multilínea
        [
            "Hotel agradable",
            "Un lugar muy bonito\ncon excelente atención",
            "5.0",
            "Tulum",
            "QuintanaRoo",
            "Hotel",
        ],
        # 1: Title vacío
        [
            "   ",
            "Comida regular en el centro",
            "3.0",
            "Valladolid",
            "Yucatan",
            "Restaurant",
        ],
        # 2: Review vacía
        ["Playa linda", "   ", "4.0", "Isla_Mujeres", "QuintanaRoo", "Attractive"],
        # 3: Polarity '6' (fuera de rango)
        [
            "Servicio pésimo",
            "No vuelvo nunca a este sitio",
            "6",
            "Taxco",
            "Guerrero",
            "Restaurant",
        ],
        # 4: Polarity 'abc' (no numérico)
        [
            "Sin calificar",
            "Poco que destacar del lugar",
            "abc",
            "Bernal",
            "Queretaro",
            "Hotel",
        ],
        # 5: Type inválido ('Museum')
        [
            "Visita cultural",
            "Muy concurrido el museo",
            "4.0",
            "Creel",
            "Chihuahua",
            "Museum",
        ],
        # 6: Duplicado exacto de la fila 0
        [
            "Hotel agradable",
            "Un lugar muy bonito\ncon excelente atención",
            "5.0",
            "Tulum",
            "QuintanaRoo",
            "Hotel",
        ],
        # 7: Misma reseña que fila 0 pero distinto Town (conflicto de etiqueta)
        [
            "Hotel agradable",
            "Un lugar muy bonito\ncon excelente atención",
            "5.0",
            "Bacalar",
            "QuintanaRoo",
            "Hotel",
        ],
        # 8: Mojibake en título y reseña
        [
            "Viaje a CancÃºn",
            "HabÃ\xada peque;as piedras en el camino",
            "4.0",
            "Tulum",
            "QuintanaRoo",
            "Attractive",
        ],
    ]
    with open(csv_file, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerows(rows)
    return csv_file


def test_multiline_review_loaded_correctly(synthetic_csv_path: Path):
    # Regla: Respetar saltos de línea dentro de campos entrecomillados sin fragmentar filas
    df = load_raw(synthetic_csv_path)
    assert len(df) == 9
    assert "\n" in df.loc[0, "Review"]
    assert df.loc[0, "raw_row"] == 0


def test_structure_verification(synthetic_csv_path: Path):
    # Regla: Verificar columnas esperadas vs encontradas
    df = load_raw(synthetic_csv_path)
    struct = check_structure(df)
    assert struct["is_valid_structure"] is True
    assert struct["missing_columns"] == []
    assert struct["extra_columns"] == []


def test_empty_title_flag(synthetic_csv_path: Path):
    # Regla: Distinguir título vacío (espacios en blanco) de presente
    df = load_raw(synthetic_csv_path)
    flags, _ = validate_data(df)
    assert bool(flags.loc[1, "title_empty"]) is True
    assert bool(flags.loc[0, "title_empty"]) is False


def test_empty_review_flag(synthetic_csv_path: Path):
    # Regla: Distinguir reseña vacía de presente
    df = load_raw(synthetic_csv_path)
    flags, _ = validate_data(df)
    assert bool(flags.loc[2, "review_empty"]) is True
    assert bool(flags.loc[0, "review_empty"]) is False


def test_polarity_out_of_range(synthetic_csv_path: Path):
    # Regla: Polarity '6' debe marcarse como inválida
    df = load_raw(synthetic_csv_path)
    flags, _ = validate_data(df)
    assert bool(flags.loc[3, "polarity_invalid"]) is True
    assert bool(flags.loc[0, "polarity_invalid"]) is False


def test_polarity_non_numeric(synthetic_csv_path: Path):
    # Regla: Polarity 'abc' debe marcarse como inválida
    df = load_raw(synthetic_csv_path)
    flags, _ = validate_data(df)
    assert bool(flags.loc[4, "polarity_invalid"]) is True


def test_type_invalid(synthetic_csv_path: Path):
    # Regla: Type no perteneciente a {Hotel, Restaurant, Attractive} se marca inválido
    df = load_raw(synthetic_csv_path)
    flags, _ = validate_data(df)
    assert bool(flags.loc[5, "type_invalid"]) is True
    assert bool(flags.loc[0, "type_invalid"]) is False


def test_duplicate_full(synthetic_csv_path: Path):
    # Regla: Fila idéntica en las 6 columnas marcada como dup_full salvo la primera aparición
    df = load_raw(synthetic_csv_path)
    val_flags, _ = validate_data(df)
    dup_flags, _, dup_summary = detect_duplicates(df, val_flags)
    assert bool(dup_flags.loc[0, "dup_full"]) is False
    assert bool(dup_flags.loc[6, "dup_full"]) is True
    assert dup_summary["dup_full_count"] >= 1


def test_conflict_same_review_different_town(synthetic_csv_path: Path):
    # Regla: Misma Review pero distinto Town debe ser detectado como conflicto de etiquetas
    df = load_raw(synthetic_csv_path)
    val_flags, _ = validate_data(df)
    dup_flags, conflicts_df, dup_summary = detect_duplicates(df, val_flags)
    assert bool(dup_flags.loc[7, "dup_conflict"]) is True
    assert dup_summary["conflict_groups_count"] >= 1
    assert "Town" in conflicts_df["conflict_reasons"].values[0]


def test_mojibake_detection(synthetic_csv_path: Path):
    # Regla: Detectar secuencias mojibake mediante regex portado del EDA
    df = load_raw(synthetic_csv_path)
    flags, summary = validate_data(df)
    assert bool(flags.loc[8, "title_mojibake"]) is True
    assert bool(flags.loc[8, "review_mojibake"]) is True
    assert bool(flags.loc[0, "title_mojibake"]) is False
    assert len(summary["mojibake"]["title_samples"]) > 0


def test_is_invalid_critical_union(synthetic_csv_path: Path):
    # Regla: is_invalid solo evalúa errores críticos (review, polarity, type, town) y no title_empty
    df = load_raw(synthetic_csv_path)
    val_flags, _ = validate_data(df)
    dup_flags, _, _ = detect_duplicates(df, val_flags)
    # Fila 1 tiene solo title_empty: NO debe ser is_invalid
    assert bool(dup_flags.loc[1, "is_invalid"]) is False
    # Fila 2 (review vacía), 3 y 4 (polaridad inválida), 5 (tipo inválido) deben ser is_invalid
    assert bool(dup_flags.loc[2, "is_invalid"]) is True
    assert bool(dup_flags.loc[3, "is_invalid"]) is True
    assert bool(dup_flags.loc[4, "is_invalid"]) is True
    assert bool(dup_flags.loc[5, "is_invalid"]) is True


def test_parse_readme_towns(tmp_path: Path):
    # Regla: Parser de tabla Top 40 del Readme.txt
    sample_readme = tmp_path / "Readme.txt"
    sample_readme.write_text(
        "#### Top 40 Selected Towns\n```\n    Town                           Count\n"
        "----------------------------------------\n 1. Tulum                         45,345\n"
        " 2. Isla Mujeres                  29,826\n 3. Valladolid                    11,637\n"
        "----------------------------------------\n",
        encoding="utf-8",
    )
    towns, _ = parse_readme_towns(sample_readme)
    assert "Tulum" in towns
    assert towns["Tulum"] == 45345
    assert towns["Isla Mujeres"] == 29826


# FASE 5.4: Pruebas de Conformidad Estructural y Validación Geográfica (DATA-01)

def test_check_structure_extra_and_duplicate_columns():
    import pandas as pd
    from pipeline.ingestion.loader import check_structure
    from pipeline.ingestion.config import EXPECTED_COLUMNS

    # 1. DataFrame válido con columnas esperadas exactas
    df_valid = pd.DataFrame(columns=EXPECTED_COLUMNS)
    s_valid = check_structure(df_valid)
    assert s_valid["is_valid_structure"] is True
    assert len(s_valid["missing_columns"]) == 0
    assert len(s_valid["extra_columns"]) == 0
    assert s_valid["has_duplicate_columns"] is False

    # 2. Falla por columna faltante
    df_missing = pd.DataFrame(columns=[c for c in EXPECTED_COLUMNS if c != "Polarity"])
    s_missing = check_structure(df_missing)
    assert s_missing["is_valid_structure"] is False
    assert "Polarity" in s_missing["missing_columns"]

    # 3. Falla por columna adicional no permitida
    df_extra = pd.DataFrame(columns=EXPECTED_COLUMNS + ["ExtraCol"])
    s_extra = check_structure(df_extra)
    assert s_extra["is_valid_structure"] is False
    assert "ExtraCol" in s_extra["extra_columns"]

    # 4. Falla por columnas duplicadas en la cabecera
    df_dup_cols = pd.DataFrame(columns=EXPECTED_COLUMNS + ["Town"])
    s_dup_cols = check_structure(df_dup_cols)
    assert s_dup_cols["has_duplicate_columns"] is True
    assert s_dup_cols["is_valid_structure"] is False


def test_validator_geographic_mismatch_flags():
    import pandas as pd
    # Verifica detección de pueblos desconocidos, regiones desconocidas e inconsistencias pueblo-región
    df = pd.DataFrame(
        {
            "raw_row": [0, 1, 2, 3],
            "Town": ["Ajijic", "PuebloInexistente", "Tulum", ""],
            "Region": ["Jalisco", "Jalisco", "Yucatan", "QuintanaRoo"],
            "Type": ["Hotel", "Hotel", "Hotel", "Hotel"],
            "Polarity": ["5", "5", "5", "5"],
            "Title": ["T"] * 4,
            "Review": ["R"] * 4,
        }
    )
    flags, summary = validate_data(df)

    # Fila 0: Ajijic en Jalisco -> Válido
    assert bool(flags.loc[0, "town_unknown"]) is False
    assert bool(flags.loc[0, "region_unknown"]) is False
    assert bool(flags.loc[0, "town_region_mismatch"]) is False

    # Fila 1: PuebloInexistente -> town_unknown=True
    assert bool(flags.loc[1, "town_unknown"]) is True

    # Fila 2: Tulum (QuintanaRoo) asignado a Yucatan -> town_region_mismatch=True
    assert bool(flags.loc[2, "town_region_mismatch"]) is True

    # Fila 3: Town vacío -> town_empty=True, no town_unknown
    assert bool(flags.loc[3, "town_empty"]) is True
    assert bool(flags.loc[3, "town_unknown"]) is False
