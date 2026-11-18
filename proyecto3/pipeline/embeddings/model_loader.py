
"""Carga y validación del modelo seleccionado por ML-01."""

import json
from pathlib import Path

from sentence_transformers import SentenceTransformer

from pipeline.paths import ARTIFACTS_DIR


MODEL_CONFIG_PATH = ARTIFACTS_DIR / "embedding_model.json"


def load_model_config(config_path=MODEL_CONFIG_PATH):
    """
    Lee y valida la configuración del modelo ganador de ML-01.
    """

    config_path = Path(config_path)

    if not config_path.is_file():
        raise FileNotFoundError(
            "No se encontró la configuración del modelo ganador:\n"
            f"{config_path}\n"
            "Ejecuta ML-01 antes de iniciar ML-02."
        )

    with config_path.open("r", encoding="utf-8") as file:
        config = json.load(file)

    required_fields = [
        "model_name",
        "model_id",
        "dimension",
        "normalized",
        "metric",
        "document_prefix",
    ]

    missing = [
        field
        for field in required_fields
        if field not in config
    ]

    if missing:
        raise ValueError(
            "La configuración del modelo está incompleta. "
            f"Faltan: {missing}"
        )

    if not isinstance(config["dimension"], int) or config["dimension"] <= 0:
        raise ValueError("La dimensión del modelo debe ser un entero positivo.")

    if config["metric"] not in {"cosine", "dot", "euclidean"}:
        raise ValueError(
            f"Métrica no compatible: {config['metric']}"
        )

    if not isinstance(config["normalized"], bool):
        raise ValueError(
            "El campo 'normalized' debe ser booleano."
        )

    return config


def load_embedding_model(config=None, device=None):
    """
    Carga el modelo seleccionado y comprueba su dimensión real.

    El modelo se carga una sola vez y se reutiliza durante ML-02.
    """

    if config is None:
        config = load_model_config()

    model_id = config["model_id"]

    print("\n" + "=" * 65)
    print("CARGANDO MODELO PARA ML-02")
    print("=" * 65)

    print(f"Modelo: {config['model_name']}")
    print(f"Identificador: {model_id}")
    print(f"Dimensión esperada: {config['dimension']}")

    model = SentenceTransformer(
        model_id,
        device=device,
    )

    actual_dimension = model.get_embedding_dimension()

    if actual_dimension != config["dimension"]:
        raise ValueError(
            "La dimensión del modelo no coincide con ML-01.\n"
            f"Esperada: {config['dimension']}\n"
            f"Obtenida: {actual_dimension}"
        )

    print(f"Dimensión comprobada: {actual_dimension}")
    print("Modelo cargado correctamente.")

    return model


def load_ml02_model(device=None):
    """
    Punto de entrada para recuperar la configuración
    y cargar el modelo de ML-01.
    """

    config = load_model_config()
    model = load_embedding_model(config, device=device)

    return model, config
