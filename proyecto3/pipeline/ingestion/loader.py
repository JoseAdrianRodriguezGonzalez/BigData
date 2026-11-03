#Carga cruda del dataset
from pathlib import Path
import pandas as pd
from .config import EXPECTED_COLUMNS
from pipeline.paths import resolve_raw_csv_path


def find_dataset(custom_path: Path | str | None = None) -> Path:
    # Busca ruta personalizada o resuelve mediante la cadena determinista oficial
    if custom_path is not None:
        p = Path(custom_path)
        if p.exists():
            return p
        raise FileNotFoundError(f"No se encontró el dataset en: {custom_path}")
    return resolve_raw_csv_path()


def check_structure(df: pd.DataFrame) -> dict:
    # Comprueba columnas encontradas vs esperadas y número de filas
    cols_found = [c for c in df.columns if c != "raw_row"]
    missing = [c for c in EXPECTED_COLUMNS if c not in cols_found]
    extra = [c for c in cols_found if c not in EXPECTED_COLUMNS]
    has_duplicate_cols = len(cols_found) != len(set(cols_found))
    is_valid = len(missing) == 0 and len(extra) == 0 and not has_duplicate_cols
    return {
        "num_rows": len(df),
        "columns_found": cols_found,
        "columns_expected": EXPECTED_COLUMNS,
        "missing_columns": missing,
        "extra_columns": extra,
        "has_duplicate_columns": has_duplicate_cols,
        "is_valid_structure": is_valid,
    }


def load_raw(path: Path | str | None = None) -> pd.DataFrame:
    # Lee todo como texto sin interpretar NaNs para no perder información
    resolved_path = find_dataset(path)
    df = pd.read_csv(resolved_path, dtype=str, keep_default_na=False, encoding="utf-8")
    # raw_row = posición 0..n-1 para trazabilidad
    df.insert(0, "raw_row", range(len(df)))
    return df
