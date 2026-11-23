
import time
from pathlib import Path
import pandas as pd

from pipeline.embeddings import (
    prepare_corpus,
    model_comparison,
    generate_relevance_candidates,
    relevance_evaluation,
    model_selection,
)


# ============================================================
# ML-01: EXPERIMENTOS DE EMBEDDINGS
# ============================================================

def execute_step(step_name, function):
    """
    Ejecuta una etapa de ML-01 y mide su tiempo de ejecución.
    """

    print("\n" + "-" * 75)
    print(step_name)
    print("-" * 75)

    start_time = time.time()

    function()

    elapsed = time.time() - start_time

    print(f"\nEtapa completada en {elapsed:.2f} segundos.")


# ============================================================
# VALIDACIÓN DE ETIQUETAS MANUALES
# ============================================================

def validate_candidates(candidates_path: Path) -> bool:
    """
    Comprueba que el CSV exista y que todas las filas tengan
    una etiqueta en la columna 'relevance'.

    Devuelve:
        True: las etiquetas están completas.
        False: todavía falta revisión manual.
    """

    if not candidates_path.is_file():
        return False

    candidates_df = pd.read_csv(
        candidates_path,
        encoding="utf-8-sig",
    )

    if "relevance" not in candidates_df.columns:
        raise ValueError(
            "El archivo de candidatos no contiene "
            "la columna obligatoria 'relevance'."
        )

    missing_labels = (
        candidates_df["relevance"].isna()
        | candidates_df["relevance"].astype(str).str.strip().eq("")
    )

    if missing_labels.any():

        pending = int(missing_labels.sum())

        print("\n" + "=" * 75)
        print("REVISIÓN MANUAL INCOMPLETA")
        print("=" * 75)

        print(
            f"\nFaltan {pending} etiquetas de relevancia "
            f"de un total de {len(candidates_df)} candidatos."
        )

        print(
            "\nCompleta la columna 'relevance' en el CSV "
            "y vuelve a ejecutar ML-01."
        )

        print("\nEl archivo existente no será sobrescrito.")

        return False

    print(
        f"\nEtiquetas manuales completas: "
        f"{len(candidates_df)} candidatos."
    )

    return True


# ============================================================
# EJECUCIÓN COMPLETA DE ML-01
# ============================================================

def run_ml01_experiments():
    """
    Ejecuta el flujo experimental completo de ML-01:

    1. Preparación del corpus.
    2. Generación y comparación de embeddings.
    3. Generación de candidatos para revisión manual.
    4. Evaluación de relevancia semántica.
    5. Selección del modelo ganador.

    IMPORTANTE:
    - Los candidatos solamente se generan si el CSV no existe.
    - Si se genera un CSV nuevo, ML-01 se detiene para permitir
      la revisión manual de las etiquetas.
    - Nunca se sobrescribe automáticamente el CSV existente.
    """

    print("\n" + "=" * 75)
    print("INICIO DEL FLUJO EXPERIMENTAL ML-01")
    print("=" * 75)

    # --------------------------------------------------------
    # 1. Preparación del corpus
    # --------------------------------------------------------

    execute_step(
        "ML-01 / 1. PREPARACIÓN DEL CORPUS",
        prepare_corpus.main,
    )

    # --------------------------------------------------------
    # 2. Generación y comparación de modelos
    # --------------------------------------------------------

    execute_step(
        "ML-01 / 2. GENERACIÓN Y COMPARACIÓN DE MODELOS",
        model_comparison.main,
    )

    # --------------------------------------------------------
    # 3. Generación de candidatos
    # --------------------------------------------------------

    candidates_path = Path(model_selection.CANDIDATES_PATH)

    if not candidates_path.is_file():

        print("\n" + "-" * 75)
        print("ML-01 / 3. GENERACIÓN DE CANDIDATOS")
        print("-" * 75)

        generate_relevance_candidates.main()

        if not candidates_path.is_file():
            raise FileNotFoundError(
                "La generación de candidatos terminó, "
                "pero no se encontró el archivo esperado:\n"
                f"{candidates_path}"
            )

        print("\n" + "=" * 75)
        print("REVISIÓN MANUAL PENDIENTE")
        print("=" * 75)

        print("\nSe generó el archivo de candidatos correctamente:")
        print(candidates_path)

        print(
            "\nDebes abrir el CSV y completar manualmente "
            "la columna 'relevance'."
        )

        print(
            "\nUna vez terminada la revisión, vuelve a ejecutar "
            "ML-01 para continuar con los experimentos."
        )

        return False

    print("\nArchivo de candidatos encontrado:")
    print(candidates_path)

    # --------------------------------------------------------
    # 4. Validación de etiquetas manuales
    # --------------------------------------------------------

    if not validate_candidates(candidates_path):
        return False

    # --------------------------------------------------------
    # 5. Evaluación de relevancia semántica
    # --------------------------------------------------------

    execute_step(
        "ML-01 / 4. EVALUACIÓN Y VALIDACIÓN DE RELEVANCIA",
        relevance_evaluation.main,
    )

    # --------------------------------------------------------
    # 6. Selección final del modelo
    # --------------------------------------------------------

    execute_step(
        "ML-01 / 5. SELECCIÓN DEL MODELO",
        model_selection.main,
    )

    print("\n" + "=" * 75)
    print("FLUJO EXPERIMENTAL ML-01 COMPLETADO")
    print("=" * 75)

    return True


# ============================================================
# PUNTO DE ENTRADA
# ============================================================

def main():
    """
    Permite ejecutar ML-01 de forma independiente.
    """

    start_time = time.time()

    completed = run_ml01_experiments()

    elapsed = time.time() - start_time

    print(f"\nTiempo total de ML-01: {elapsed:.2f} segundos.")

    if completed:
        print("ML-01 finalizado correctamente.")
    else:
        print(
            "ML-01 quedó pendiente de revisión manual. "
            "No se ejecutaron las etapas de evaluación y selección."
        )

    return completed


if __name__ == "__main__":
    main()
