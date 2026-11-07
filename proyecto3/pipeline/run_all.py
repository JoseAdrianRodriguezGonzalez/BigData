
import argparse
import hashlib
import json
import time
from pathlib import Path

import pandas as pd

from pipeline.preprocessing.documents.config import (
    ARTIFACTS_DIR,
    OUTPUT_DOCS_PATH,
    INPUT_CLEAN_PATH,
    OUTPUT_TOWN_STATS_PATH,
    TOWN_MAP_CSV,
    OUTPUT_DESTINATIONS_PATH,
    OUTPUT_PROFILE_FEATURES_PATH,
    OUTPUT_PROFILE_EVIDENCE_PATH,
    OUTPUT_DESTINATIONS_JSON_PATH,
)
from pipeline.preprocessing.documents.validate import validate_docs


# ============================================================
# CONVERSIÓN DE ARGUMENTOS BOOLEANOS
# ============================================================

def parse_bool(value):
    """
    Convierte los argumentos de texto en valores booleanos.
    Acepta True/False, 1/0, yes/no y si/no.
    """

    if isinstance(value, bool):
        return value

    value = value.lower()

    if value in ("true", "1", "yes", "si", "sí"):
        return True

    if value in ("false", "0", "no"):
        return False

    raise argparse.ArgumentTypeError(
        "El valor debe ser True o False"
    )


# ============================================================
# ML-01: EXPERIMENTOS DE EMBEDDINGS
# ============================================================


# ============================================================
# ML-01: EXPERIMENTOS DE EMBEDDINGS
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
    - Nunca se sobrescribe automáticamente un CSV existente.
    """

    from pipeline.embeddings import (
        prepare_corpus,
        model_comparison,
        generate_relevance_candidates,
        relevance_evaluation,
        model_selection,
    )

    print("\n" + "=" * 75)
    print("INICIO DEL FLUJO EXPERIMENTAL ML-01")
    print("=" * 75)

    # --------------------------------------------------------
    # Función auxiliar para medir cada etapa
    # --------------------------------------------------------

    def execute_step(step_name, function):
        print("\n" + "-" * 75)
        print(step_name)
        print("-" * 75)

        start_time = time.time()

        function()

        elapsed = time.time() - start_time

        print(f"\nEtapa completada en {elapsed:.2f} segundos.")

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
    # 3. Generación y revisión manual de candidatos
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

        print(
            "\nSe generó el archivo de candidatos correctamente:"
        )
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
    # 4. Comprobar que las etiquetas estén completas
    # --------------------------------------------------------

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

        print(
            "\nNo se sobrescribirá el archivo existente."
        )

        return False

    print(
        f"\nEtiquetas manuales completas: "
        f"{len(candidates_df)} candidatos."
    )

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
# VALIDACIÓN DE ARTEFACTOS DATA-03
# ============================================================

def validate_data03_artifacts_for_skip(
    docs_path: Path | str = OUTPUT_DOCS_PATH,
    stats_path: Path | str = OUTPUT_TOWN_STATS_PATH,
    town_map_path: Path | str = TOWN_MAP_CSV,
    dest_path: Path | str = OUTPUT_DESTINATIONS_PATH,
    features_path: Path | str = OUTPUT_PROFILE_FEATURES_PATH,
    evidence_path: Path | str = OUTPUT_PROFILE_EVIDENCE_PATH,
    json_path: Path | str = OUTPUT_DESTINATIONS_JSON_PATH,
    manifest_path: Path | str | None = None,
    ontology_path: Path | str | None = None,
    expected_docs_count: int | None = 207834,
) -> bool:
    """
    Valida formalmente la existencia, integridad referencial,
    hashes, manifiesto y versión de ontología de los artefactos
    de DATA-03.
    """

    from pipeline.destination_profiles.profile_builder import (
        compute_destinations_hash,
        compute_features_hash,
        compute_evidence_hash,
        compute_profiles_hash,
    )

    from backend.infrastructure.profiles_loader import (
        validate_profile_schemas,
    )

    docs_p = Path(docs_path)
    stats_p = Path(stats_path)
    town_map_p = Path(town_map_path)
    dest_p = Path(dest_path)
    feat_p = Path(features_path)
    ev_p = Path(evidence_path)
    json_p = Path(json_path)

    man_p = (
        Path(manifest_path)
        if manifest_path is not None
        else dest_p.parent / "manifest.json"
    )

    # --------------------------------------------------------
    # 1. Comprobar existencia física de los 8 artefactos
    # --------------------------------------------------------

    required_files = [
        docs_p,
        stats_p,
        town_map_p,
        dest_p,
        feat_p,
        ev_p,
        json_p,
        man_p,
    ]

    for rf in required_files:
        if not rf.exists():
            print(f"SKIP_CHECK: falta artefacto obligatorio {rf}")
            return False

    # --------------------------------------------------------
    # 2. Validar manifiesto de trazabilidad
    # --------------------------------------------------------

    try:
        with open(man_p, "r", encoding="utf-8") as f:
            manifest = json.load(f)

    except Exception as e:
        print(f"SKIP_CHECK: manifest.json corrupto o ilegible: {e}")
        return False

    required_keys = [
        "profile_build_id",
        "contract_version",
        "ontology_version",
        "ontology_file_sha256",
        "counts",
        "hashes",
    ]

    for rk in required_keys:
        if rk not in manifest:
            print(f"SKIP_CHECK: clave '{rk}' ausente en manifest.json")
            return False

    # --------------------------------------------------------
    # 3. Validar versión y hash de ontología
    # --------------------------------------------------------

    if manifest.get("ontology_version") != "1.2.0":
        print(
            "SKIP_CHECK: versión de ontología en manifiesto "
            f"'{manifest.get('ontology_version')}' distinta de 1.2.0"
        )
        return False

    from pipeline.feature_extraction.ontology_loader import (
        DEFAULT_ONTOLOGY_PATH,
    )

    ont_file = (
        Path(ontology_path)
        if ontology_path is not None
        else DEFAULT_ONTOLOGY_PATH
    )

    if ont_file.exists():
        curr_ont_hash = hashlib.sha256(
            ont_file.read_bytes()
        ).hexdigest()

        if manifest.get("ontology_file_sha256") != curr_ont_hash:
            print(
                "SKIP_CHECK: hash de ontología no coincide "
                f"(activo: {curr_ont_hash}, "
                f"en manifiesto: {manifest.get('ontology_file_sha256')})"
            )
            return False

    # --------------------------------------------------------
    # 4. Validar Parquet de destinos, características y evidencias
    # --------------------------------------------------------

    try:
        df_dest = pd.read_parquet(dest_p)
        df_feat = pd.read_parquet(feat_p)
        df_ev = pd.read_parquet(ev_p)

    except Exception as e:
        print(f"SKIP_CHECK: error al leer Parquet de perfiles: {e}")
        return False

    counts = manifest.get("counts", {})

    if len(df_dest) != 40 or counts.get("destinations") != 40:
        print(
            "SKIP_CHECK: conteo de destinos incorrecto: "
            f"len={len(df_dest)}, "
            f"manifest={counts.get('destinations')}"
        )
        return False

    if (
        len(df_feat) != counts.get("features")
        or len(df_ev) != counts.get("evidence")
    ):
        print(
            "SKIP_CHECK: discrepancia en conteos de "
            "características o evidencias con manifest.json"
        )
        return False

    m_hashes = manifest.get("hashes", {})

    calc_dest_h = compute_destinations_hash(df_dest)
    calc_feat_h = compute_features_hash(df_feat)
    calc_ev_h = compute_evidence_hash(df_ev)

    calc_prof_h = compute_profiles_hash(
        calc_dest_h,
        calc_feat_h,
        calc_ev_h,
        contract_version=manifest.get("contract_version", "1.3.0"),
    )

    if m_hashes.get("destinations_hash") != calc_dest_h:
        print(
            "SKIP_CHECK: discrepancia en destinations_hash "
            f"({m_hashes.get('destinations_hash')} vs {calc_dest_h})"
        )
        return False

    if m_hashes.get("features_hash") != calc_feat_h:
        print(
            "SKIP_CHECK: discrepancia en features_hash "
            f"({m_hashes.get('features_hash')} vs {calc_feat_h})"
        )
        return False

    if m_hashes.get("evidence_hash") != calc_ev_h:
        print(
            "SKIP_CHECK: discrepancia en evidence_hash "
            f"({m_hashes.get('evidence_hash')} vs {calc_ev_h})"
        )
        return False

    if m_hashes.get("profiles_hash") != calc_prof_h:
        print(
            "SKIP_CHECK: discrepancia en profiles_hash "
            f"({m_hashes.get('profiles_hash')} vs {calc_prof_h})"
        )
        return False

    # --------------------------------------------------------
    # 5. Validar DataFrame de documentos y referencias cruzadas
    # --------------------------------------------------------

    try:
        df_docs = pd.read_parquet(docs_p)

    except Exception as e:
        print(f"SKIP_CHECK: error al leer data03_docs.parquet: {e}")
        return False

    if (
        expected_docs_count is not None
        and len(df_docs) != expected_docs_count
    ):
        print(
            "SKIP_CHECK: data03_docs.parquet tiene "
            f"{len(df_docs)} filas, esperadas {expected_docs_count}"
        )
        return False

    try:
        validate_docs(
            df_docs,
            expected_count=len(df_docs),
        )

        validate_profile_schemas(
            df_dest=df_dest,
            df_feat=df_feat,
            df_ev=df_ev,
            expected_count=len(df_dest),
            strict_official_towns=True,
            df_docs=df_docs,
        )

    except Exception as e:
        print(
            "SKIP_CHECK: validación formal de esquemas "
            f"o integridad referencial falló: {e}"
        )
        return False

    return True


# ============================================================
# ORQUESTADOR PRINCIPAL
# ============================================================

def run_pipeline(
    data01: bool = True,
    data02: bool = True,
    data03: bool = True,
    run_ml01: bool = True,
    skip_existing: bool = False,
) -> None:

    t_global = time.time()

    print("DATA: iniciando orquestador DATA-01 a DATA-03")

    # ========================================================
    # DATA-01: Carga, validación y detección de duplicados
    # ========================================================

    if data01:

        f1_artifact = ARTIFACTS_DIR / "data01_flags.parquet"

        if skip_existing and f1_artifact.exists():
            print(
                f"DATA-01: omitido por existir {f1_artifact.name}"
            )

        else:
            print("DATA-01: ejecutando")

            t0 = time.time()

            from pipeline.ingestion.run_data01 import (
                main as main_data01,
            )

            main_data01()

            print(
                f"DATA-01: completado en {time.time() - t0:.2f} s"
            )

    else:
        print("DATA-01: omitido por configuración.")

    # ========================================================
    # DATA-02: Limpieza, normalización y política de duplicados
    # ========================================================

    if data02:

        f2_artifact = INPUT_CLEAN_PATH

        if skip_existing and f2_artifact.exists():
            print(
                f"DATA-02: omitido por existir {f2_artifact.name}"
            )

        else:
            print("DATA-02: ejecutando")

            t0 = time.time()

            from pipeline.preprocessing.run_data02 import (
                main as main_data02,
            )

            main_data02()

            print(
                f"DATA-02: completado en {time.time() - t0:.2f} s"
            )

    else:
        print("DATA-02: omitido por configuración.")

    # ========================================================
    # DATA-03: Generación de perfiles y artefactos
    # ========================================================

    if data03:

        can_skip_d3 = False

        if skip_existing:
            can_skip_d3 = validate_data03_artifacts_for_skip()

            if can_skip_d3:
                print(
                    "DATA-03: omitido por verificarse formalmente "
                    "la integridad de todos sus artefactos obligatorios"
                )

            else:
                print(
                    "DATA-03: se requiere ejecución "
                    "(artefactos ausentes, inválidos o desalineados)"
                )

        if not can_skip_d3:

            print("DATA-03: ejecutando")

            t0 = time.time()

            from pipeline.destination_profiles.run_data03 import (
                main as main_data03,
            )

            main_data03()

            print(
                f"DATA-03: completado en {time.time() - t0:.2f} s"
            )

    else:
        print("DATA-03: omitido por configuración.")

    # ========================================================
    # VERIFICACIÓN FINAL DE DATA-01 A DATA-03
    # ========================================================

    if data03:

        print("DATA: verificando contrato de datos final")

        df_final = pd.read_parquet(OUTPUT_DOCS_PATH)

        validate_docs(
            df_final,
            expected_count=207834,
        )

        docs_h = hashlib.sha1(
            "".join(df_final["doc_id"].tolist()).encode("utf-8")
        ).hexdigest()

        texts_h = hashlib.sha1(
            "".join(
                df_final["embedding_text"].tolist()
            ).encode("utf-8")
        ).hexdigest()

        print(f"RUN_ALL: docs_hash {docs_h}")
        print(f"RUN_ALL: texts_hash {texts_h}")

        print(
            "DATA: contrato verificado con éxito: "
            "207834 documentos válidos"
        )

    else:
        print(
            "DATA: verificación final omitida "
            "porque DATA-03 no se ejecutó."
        )

    # ========================================================
    # ML-01: FLUJO EXPERIMENTAL COMPLETO
    # ========================================================

    if run_ml01:
        run_ml01_experiments()

    else:
        print("\nML-01: omitido por configuración.")

    # ========================================================
    # FINALIZACIÓN GENERAL
    # ========================================================

    total_time = time.time() - t_global

    print("\n" + "=" * 75)
    print(
        f"RUN_ALL: pipeline finalizado con éxito en {total_time:.2f} s"
    )
    print("=" * 75)


# ============================================================
# ARGUMENTOS DE TERMINAL
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Orquestador completo del proyecto: "
            "DATA-01 a DATA-03 y ML-01"
        )
    )

    parser.add_argument(
        "--data01",
        type=parse_bool,
        nargs="?",
        const=True,
        default=True,
        help="Ejecutar DATA-01 (True/False). Por defecto: True",
    )

    parser.add_argument(
        "--data02",
        type=parse_bool,
        nargs="?",
        const=True,
        default=True,
        help="Ejecutar DATA-02 (True/False). Por defecto: True",
    )

    parser.add_argument(
        "--data03",
        type=parse_bool,
        nargs="?",
        const=True,
        default=True,
        help="Ejecutar DATA-03 (True/False). Por defecto: True",
    )

    parser.add_argument(
        "--ml01",
        type=parse_bool,
        nargs="?",
        const=True,
        default=True,
        help="Ejecutar ML-01 (True/False). Por defecto: True",
    )

    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help=(
            "Omitir fases cuyos artefactos existentes "
            "superen las validaciones"
        ),
    )

    args = parser.parse_args()

    run_pipeline(
        data01=args.data01,
        data02=args.data02,
        data03=args.data03,
        run_ml01=args.ml01,
        skip_existing=args.skip_existing,
    )


if __name__ == "__main__":
    main()
