
"""Validación de los embeddings generados durante las pruebas de ML-02."""

import json
from pathlib import Path

import numpy as np

from pipeline.paths import ARTIFACTS_DIR


# ============================================================
# CONFIGURACIÓN
# ============================================================

TEST_DIR = ARTIFACTS_DIR / "ml02_tests"

EXPECTED_DIMENSION = 384

DATASETS = {
    "documents": {
        "filename": "vectors.npy",
        "expected_count": 5,
    },
    "destinations": {
        "filename": "town_vectors.npy",
        "expected_count": 5,
    },
    "features": {
        "filename": "vectors.npy",
        "expected_count": 10,
    },
    "evidence": {
        "filename": "vectors.npy",
        "expected_count": 10,
    },
}

# Tolerancia para comprobar la normalización L2.
NORMALIZATION_TOLERANCE = 1e-4


# ============================================================
# VALIDACIÓN DE UN CONJUNTO
# ============================================================

def validate_dataset(dataset_name, dataset_config):
    """Valida la matriz y los metadatos de un conjunto."""

    print("\n" + "=" * 70)
    print(f"VALIDANDO: {dataset_name.upper()}")
    print("=" * 70)

    dataset_dir = TEST_DIR / dataset_name

    vectors_path = dataset_dir / dataset_config["filename"]
    metadata_path = dataset_dir / "meta.json"

    errors = []
    warnings = []

    # --------------------------------------------------------
    # 1. Comprobar existencia de archivos
    # --------------------------------------------------------

    if not vectors_path.exists():
        errors.append(
            f"No existe la matriz: {vectors_path}"
        )

    if not metadata_path.exists():
        errors.append(
            f"No existe el archivo de metadatos: {metadata_path}"
        )

    if errors:
        for error in errors:
            print(f"[ERROR] {error}")

        return False

    # --------------------------------------------------------
    # 2. Cargar matriz y metadatos
    # --------------------------------------------------------

    try:
        vectors = np.load(
            vectors_path,
            mmap_mode="r",
        )
    except Exception as error:
        print(f"[ERROR] No se pudo cargar la matriz: {error}")
        return False

    try:
        with open(metadata_path, "r", encoding="utf-8") as file:
            metadata = json.load(file)
    except Exception as error:
        print(f"[ERROR] No se pudieron cargar los metadatos: {error}")
        return False

    # --------------------------------------------------------
    # 3. Comprobar estructura
    # --------------------------------------------------------

    print(f"Matriz: {vectors_path.name}")
    print(f"Forma: {vectors.shape}")
    print(f"Tipo de datos: {vectors.dtype}")

    if vectors.ndim != 2:
        errors.append(
            f"La matriz debe tener 2 dimensiones. "
            f"Dimensiones encontradas: {vectors.ndim}"
        )

    else:
        rows, columns = vectors.shape

        expected_count = dataset_config["expected_count"]

        if rows != expected_count:
            errors.append(
                f"Cantidad incorrecta de vectores: "
                f"{rows}. Se esperaban {expected_count}."
            )

        if columns != EXPECTED_DIMENSION:
            errors.append(
                f"Dimensión incorrecta: {columns}. "
                f"Se esperaba {EXPECTED_DIMENSION}."
            )

    # --------------------------------------------------------
    # 4. Comprobar tipo de datos
    # --------------------------------------------------------

    if vectors.dtype != np.float32:
        errors.append(
            f"Tipo incorrecto: {vectors.dtype}. "
            "Se esperaba float32."
        )

    # --------------------------------------------------------
    # 5. Comprobar valores finitos
    # --------------------------------------------------------

    if vectors.ndim == 2:

        finite = np.isfinite(vectors)

        if not finite.all():
            invalid_count = int((~finite).sum())

            errors.append(
                f"Se encontraron {invalid_count} valores "
                "NaN o infinitos."
            )

        else:
            print("Valores NaN/Inf: 0")

    # --------------------------------------------------------
    # 6. Comprobar normalización L2
    # --------------------------------------------------------

    if (
        vectors.ndim == 2
        and vectors.dtype == np.float32
        and np.isfinite(vectors).all()
    ):

        norms = np.linalg.norm(
            vectors,
            axis=1,
        )

        if np.allclose(
            norms,
            1.0,
            atol=NORMALIZATION_TOLERANCE,
            rtol=0,
        ):
            print("Normalización L2: correcta")

        else:
            errors.append(
                "Los vectores no tienen norma L2 igual a 1. "
                f"Norma mínima: {norms.min():.6f}; "
                f"máxima: {norms.max():.6f}."
            )

    # --------------------------------------------------------
    # 7. Comprobar metadatos
    # --------------------------------------------------------

    metadata_dimension = metadata.get("dim")

    if metadata_dimension is None:
        metadata_dimension = metadata.get("dimension")

    if metadata_dimension != EXPECTED_DIMENSION:
        errors.append(
            f"Dimensión en metadatos incorrecta: "
            f"{metadata_dimension}. "
            f"Se esperaba {EXPECTED_DIMENSION}."
        )

    metadata_count = metadata.get("n_vectors")

    if metadata_count != dataset_config["expected_count"]:
        errors.append(
            f"Cantidad en metadatos incorrecta: "
            f"{metadata_count}. "
            f"Se esperaba {dataset_config['expected_count']}."
        )

    if metadata.get("normalized") is not True:
        errors.append(
            "Los metadatos no indican normalized=True."
        )

    if metadata.get("metric") != "cosine":
        errors.append(
            f"Métrica incorrecta: {metadata.get('metric')}. "
            "Se esperaba cosine."
        )

    model_name = metadata.get("model_name")

    if not model_name:
        errors.append(
            "No se encontró model_name en los metadatos."
        )

    else:
        print(f"Modelo: {model_name}")

    # --------------------------------------------------------
    # 8. Resultado
    # --------------------------------------------------------

    for warning in warnings:
        print(f"[ADVERTENCIA] {warning}")

    if errors:

        print("\nRESULTADO: FALLÓ")

        for error in errors:
            print(f"[ERROR] {error}")

        return False

    print("\nRESULTADO: CORRECTO")
    print("La matriz y sus metadatos cumplen las comprobaciones.")

    return True


# ============================================================
# EJECUTOR DE PRUEBAS
# ============================================================

def main():

    print("\n" + "=" * 70)
    print("VALIDACIÓN DE SALIDAS ML-02")
    print("=" * 70)

    print(f"Directorio: {TEST_DIR}")
    print(f"Dimensión esperada: {EXPECTED_DIMENSION}")

    results = {}

    for dataset_name, dataset_config in DATASETS.items():

        results[dataset_name] = validate_dataset(
            dataset_name,
            dataset_config,
        )

    # --------------------------------------------------------
    # RESUMEN
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("RESUMEN DE VALIDACIÓN")
    print("=" * 70)

    for dataset_name, passed in results.items():

        status = "CORRECTO" if passed else "FALLÓ"

        print(f"{dataset_name:<15} {status}")

    passed_count = sum(results.values())
    total_count = len(results)

    print("-" * 70)
    print(f"Pruebas aprobadas: {passed_count}/{total_count}")

    if passed_count == total_count:
        print("\nTODAS LAS MATRICES FUERON VALIDADAS CORRECTAMENTE.")

    else:
        print("\nSE ENCONTRARON PROBLEMAS EN LAS MATRICES.")

        raise SystemExit(1)


if __name__ == "__main__":
    main()
