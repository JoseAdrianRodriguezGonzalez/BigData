import time
from pathlib import Path

from .loader import load_raw, check_structure
from .validator import validate_data
from .duplicates import detect_duplicates
from .report import save_all_reports


def run_pipeline(dataset_path: Path | str | None = None) -> dict:
    t_start = time.time()
    print("DATA-01: cargando dataset en crudo")
    df = load_raw(dataset_path)
    struct = check_structure(df)
    if not struct["is_valid_structure"]:
        raise ValueError(
            f"DATA-01 error estructural en el dataset: columnas faltantes={struct['missing_columns']}, "
            f"columnas sobrantes={struct['extra_columns']}, duplicadas={struct.get('has_duplicate_columns')}"
        )
    print(f"DATA-01: {struct['num_rows']} filas cargadas")

    print("DATA-01: validando datos y mojibake")
    val_flags, val_summary = validate_data(df)
    val_summary["columns_check"] = struct
    print(f"DATA-01: {val_summary['empty_counts']['title_empty']} titulos vacios")

    print("DATA-01: detectando duplicados y conflictos")
    dup_flags, conflicts_df, dup_summary = detect_duplicates(df, val_flags)
    print(f"DATA-01: {dup_summary['dup_full_count']} duplicados completos")

    # Unir banderas de validacion y duplicados
    all_flags = val_flags.merge(dup_flags, on="raw_row")

    print("DATA-01: generando reportes y artefactos")
    saved_files = save_all_reports(
        df, all_flags, conflicts_df, val_summary, dup_summary
    )

    elapsed = time.time() - t_start
    print(f"DATA-01: completado en {elapsed:.2f} s")
    return {
        "elapsed_seconds": elapsed,
        "total_rows": struct["num_rows"],
        "saved_files": saved_files,
    }


def main():
    run_pipeline()


if __name__ == "__main__":
    main()
