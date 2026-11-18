"""Configuración central del experimento ML-01.

Las rutas de los artefactos se reutilizan desde el pipeline existente para
no duplicar ni desincronizar la configuración del proyecto.
"""

from dataclasses import dataclass
from pathlib import Path

from pipeline.preprocessing.documents.config import (
    OUTPUT_DESTINATIONS_PATH,
    OUTPUT_PROFILE_EVIDENCE_PATH,
    OUTPUT_PROFILE_FEATURES_PATH,
)
from pipeline.paths import ROOT

EXPERIMENT_DIR = ROOT / "experiments" / "embeddings"
RESULTS_DIR = EXPERIMENT_DIR / "results"

DESTINATIONS_PATH = OUTPUT_DESTINATIONS_PATH
PROFILE_FEATURES_PATH = OUTPUT_PROFILE_FEATURES_PATH
PROFILE_EVIDENCE_PATH = OUTPUT_PROFILE_EVIDENCE_PATH

RANDOM_SEED = 42
BATCH_SIZE = 32
NORMALIZE_EMBEDDINGS = True
SIMILARITY_METRIC = "cosine"

# Modelos candidatos iniciales. Las dimensiones se registrarán también
# desde la salida real del modelo; estos valores son referencias esperadas.
@dataclass(frozen=True)
class ModelConfig:
    name: str
    model_id: str
    expected_dimension: int
    query_prefix: str = ""
    document_prefix: str = ""
    rationale: str = ""


CANDIDATE_MODELS = (
    ModelConfig(
        name="minilm_multilingual",
        model_id="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        expected_dimension=384,
        rationale="Línea base multilingüe ligera para comparar calidad y costo.",
    ),
    ModelConfig(
        name="multilingual_e5_small",
        model_id="intfloat/multilingual-e5-small",
        expected_dimension=384,
        query_prefix="query: ",
        document_prefix="passage: ",
        rationale="Modelo multilingüe compacto orientado a recuperación; requiere prefijos.",
    ),
    ModelConfig(
        name="multilingual_e5_base",
        model_id="intfloat/multilingual-e5-base",
        expected_dimension=768,
        query_prefix="query: ",
        document_prefix="passage: ",
        rationale="Variante de mayor capacidad de E5 para comparar costo contra calidad.",
    ),
    ModelConfig(
        name="bge_m3",
        model_id="BAAI/bge-m3",
        expected_dimension=1024,
        rationale="Modelo multilingüe con embeddings densos y soporte para textos largos.",
    ),
)


def validate_artifact_paths() -> None:
    """Comprueba que los tres artefactos requeridos estén disponibles."""
    paths = {
        "destinos": DESTINATIONS_PATH,
        "características": PROFILE_FEATURES_PATH,
        "evidencias": PROFILE_EVIDENCE_PATH,
    }
    missing = [f"{name}: {path}" for name, path in paths.items() if not Path(path).is_file()]
    if missing:
        details = "\n".join(f"- {item}" for item in missing)
        raise FileNotFoundError(
            "No se encontraron todos los artefactos de DATA-03:\n" + details
        )
