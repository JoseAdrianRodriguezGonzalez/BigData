#Rutas y configuraciones para DATA-03
from pathlib import Path

from pipeline.paths import ARTIFACTS_DIR, DATA_DIR, ROOT
from pipeline.paths import REPORTS_DIR as BASE_REPORTS_DIR

REPORTS_DIR = BASE_REPORTS_DIR / "data03"

INPUT_CLEAN_PATH = ARTIFACTS_DIR / "data02_clean.parquet"
OUTPUT_DOCS_PATH = ARTIFACTS_DIR / "data03_docs.parquet"
OUTPUT_CHUNKS_PATH = ARTIFACTS_DIR / "data03_chunks.parquet"
OUTPUT_TOWN_STATS_PATH = ARTIFACTS_DIR / "town_stats.parquet"

# Artefactos del Perfil de Pueblos Mágicos (FASE 3B)
OUTPUT_DESTINATIONS_PATH = ARTIFACTS_DIR / "data03_destinations.parquet"
OUTPUT_PROFILE_FEATURES_PATH = ARTIFACTS_DIR / "data03_profile_features.parquet"
OUTPUT_PROFILE_EVIDENCE_PATH = ARTIFACTS_DIR / "data03_profile_evidence.parquet"
OUTPUT_DESTINATIONS_JSON_PATH = ARTIFACTS_DIR / "data03_destinations.json"

TOWN_MAP_CSV = REPORTS_DIR / "town_map.csv"
SAMPLE_1000_CSV = REPORTS_DIR / "sample_1000.csv"
TOWN_STATS_MD = REPORTS_DIR / "town_stats.md"
TRANSLATIONS_CSV = Path(__file__).resolve().parent / "translations_en_es.csv"

RANDOM_SEED = 42

# Mapeo de tipos a español
TYPE_MAP = {
    "Hotel": "Hotel",
    "Restaurant": "Restaurante",
    "Attractive": "Atractivo",
}

__all__ = [
    "ARTIFACTS_DIR",
    "DATA_DIR",
    "INPUT_CLEAN_PATH",
    "OUTPUT_CHUNKS_PATH",
    "OUTPUT_DESTINATIONS_JSON_PATH",
    "OUTPUT_DESTINATIONS_PATH",
    "OUTPUT_DOCS_PATH",
    "OUTPUT_PROFILE_EVIDENCE_PATH",
    "OUTPUT_PROFILE_FEATURES_PATH",
    "OUTPUT_TOWN_STATS_PATH",
    "RANDOM_SEED",
    "REPORTS_DIR",
    "ROOT",
    "SAMPLE_1000_CSV",
    "TOWN_MAP_CSV",
    "TOWN_STATS_MD",
    "TRANSLATIONS_CSV",
    "TYPE_MAP",
]
