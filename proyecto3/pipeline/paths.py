import os
from pathlib import Path


def _find_root() -> Path:
    env_root = os.environ.get("PROYECTO3_ROOT")
    if env_root:
        return Path(env_root).resolve()
    curr = Path(__file__).resolve().parent
    while curr != curr.parent:
        if (curr / "pyproject.toml").exists():
            return curr
        curr = curr.parent
    return Path(__file__).resolve().parent.parent


ROOT = _find_root()
DATA_DIR = ROOT / "data"
ARTIFACTS_DIR = ROOT / "artifacts"
REPORTS_DIR = ROOT / "reports"
LOGS_DIR = ROOT / "logs"
STORAGE_DIR = ROOT / "storage"


def resolve_raw_csv_path() -> Path:
    tested_paths: list[str] = []

    # 1. Variable de entorno PROYECTO3_RAW_CSV
    env_csv = os.environ.get("PROYECTO3_RAW_CSV")
    if env_csv:
        p_env = Path(env_csv).resolve()
        tested_paths.append(f"PROYECTO3_RAW_CSV: {p_env}")
        if p_env.exists() and p_env.is_file():
            return p_env

    # 2. data/raw/Rest-Mex_2025_train.csv
    p_raw = DATA_DIR / "raw" / "Rest-Mex_2025_train.csv"
    tested_paths.append(str(p_raw))
    if p_raw.exists() and p_raw.is_file():
        return p_raw

    # 3. data/Rest-Mex_2025_train.csv
    p_direct = DATA_DIR / "Rest-Mex_2025_train.csv"
    tested_paths.append(str(p_direct))
    if p_direct.exists() and p_direct.is_file():
        return p_direct

    tested_str = "\n  - ".join(tested_paths)
    raise FileNotFoundError(
        f"No se encontró el dataset oficial REST-MEX 2025. Se probaron las siguientes rutas:\n  - {tested_str}\n"
        "Configure la variable PROYECTO3_RAW_CSV o coloque el archivo en data/raw/ o data/."
    )
