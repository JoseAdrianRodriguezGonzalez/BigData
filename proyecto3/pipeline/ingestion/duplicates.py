#Detección de duplicados, conflictos e invalidación
import pandas as pd
import numpy as np

from .config import EXPECTED_COLUMNS


def normalize_text_spaces(series: pd.Series) -> pd.Series:
    # Normaliza espacios al inicio/fin y colapsa espacios intermedios múltiples sin alterar mayúsculas
    return series.astype(str).str.strip().str.replace(r"\s+", " ", regex=True)


def detect_duplicates(
    df: pd.DataFrame, validation_flags: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    # Función pura para detectar duplicados exactos, por review, por title+review y conflictos
    flags = pd.DataFrame({"raw_row": df["raw_row"].astype(np.int64)})

    # Columnas disponibles para dup_full
    available_cols = [c for c in EXPECTED_COLUMNS if c in df.columns]

    # 1. dup_full: idéntica en las 6 columnas (todas las apariciones salvo la primera)
    dup_full_mask = df.duplicated(subset=available_cols, keep="first")
    dup_full_all = df.duplicated(subset=available_cols, keep=False)
    dup_full_groups = (
        df[dup_full_all].groupby(available_cols).ngroups if dup_full_all.any() else 0
    )
    flags["dup_full"] = dup_full_mask

    # 2. dup_review: misma Review normalizando solo espacios
    norm_rev = (
        normalize_text_spaces(df["Review"])
        if "Review" in df.columns
        else pd.Series("", index=df.index)
    )
    dup_rev_mask = norm_rev.duplicated(keep="first")
    dup_rev_all = norm_rev.duplicated(keep=False)
    dup_rev_groups = norm_rev[dup_rev_all].nunique() if dup_rev_all.any() else 0
    flags["dup_review"] = dup_rev_mask

    # 3. dup_title_review: mismo Title + Review normalizados en espacios
    norm_title = (
        normalize_text_spaces(df["Title"])
        if "Title" in df.columns
        else pd.Series("", index=df.index)
    )
    tr_df = pd.DataFrame({"t": norm_title, "r": norm_rev})
    dup_tr_mask = tr_df.duplicated(subset=["t", "r"], keep="first")
    dup_tr_all = tr_df.duplicated(subset=["t", "r"], keep=False)
    dup_tr_groups = (
        tr_df[dup_tr_all].groupby(["t", "r"]).ngroups if dup_tr_all.any() else 0
    )
    flags["dup_title_review"] = dup_tr_mask

    # 4. Conflictos de etiquetas: misma Review normalizada pero distinto Town, Type o Polarity
    flags["dup_conflict"] = False
    conflict_rows_list = []
    conflict_group_counter = 0

    if dup_rev_all.any():
        rev_groups = df.groupby(norm_rev)
        for _, group in rev_groups:
            if len(group) > 1:
                diff_town = (
                    group["Town"].nunique() > 1 if "Town" in group.columns else False
                )
                diff_type = (
                    group["Type"].nunique() > 1 if "Type" in group.columns else False
                )
                diff_pol = (
                    group["Polarity"].nunique() > 1
                    if "Polarity" in group.columns
                    else False
                )

                if diff_town or diff_type or diff_pol:
                    conflict_group_counter += 1
                    reasons = []
                    if diff_town:
                        reasons.append("Town")
                    if diff_type:
                        reasons.append("Type")
                    if diff_pol:
                        reasons.append("Polarity")
                    reason_str = "|".join(reasons)

                    for _, row in group.iterrows():
                        flags.loc[
                            flags["raw_row"] == row["raw_row"], "dup_conflict"
                        ] = True
                        conflict_rows_list.append(
                            {
                                "conflict_group_id": conflict_group_counter,
                                "raw_row": row["raw_row"],
                                "conflict_reasons": reason_str,
                                "Title": row.get("Title", ""),
                                "Review": row.get("Review", ""),
                                "Polarity": row.get("Polarity", ""),
                                "Town": row.get("Town", ""),
                                "Region": row.get("Region", ""),
                                "Type": row.get("Type", ""),
                            }
                        )

    conflicts_df = pd.DataFrame(conflict_rows_list)
    # Limitar muestra a los primeros 50 grupos
    if not conflicts_df.empty:
        top_groups = conflicts_df["conflict_group_id"].unique()[:50]
        conflicts_sample_df = conflicts_df[
            conflicts_df["conflict_group_id"].isin(top_groups)
        ].copy()
    else:
        conflicts_sample_df = pd.DataFrame(
            columns=[
                "conflict_group_id",
                "raw_row",
                "conflict_reasons",
                "Title",
                "Review",
                "Polarity",
                "Town",
                "Region",
                "Type",
            ]
        )

    # 5. Filas inválidas: unión crítica (review_empty | polarity_invalid | type_invalid | town_empty)
    critical_cols = ["review_empty", "polarity_invalid", "type_invalid", "town_empty"]
    is_invalid_series = pd.Series(False, index=flags.index)
    for c in critical_cols:
        if c in validation_flags.columns:
            is_invalid_series = is_invalid_series | validation_flags[c]
    flags["is_invalid"] = is_invalid_series

    # Resumen estructurado
    summary = {
        "dup_full_count": int(dup_full_mask.sum()),
        "dup_full_groups": int(dup_full_groups),
        "dup_review_count": int(dup_rev_mask.sum()),
        "dup_review_groups": int(dup_rev_groups),
        "dup_title_review_count": int(dup_tr_mask.sum()),
        "dup_title_review_groups": int(dup_tr_groups),
        "conflict_groups_count": conflict_group_counter,
        "conflict_rows_count": len(conflict_rows_list),
        "unique_raw_reviews": int(df["Review"].nunique())
        if "Review" in df.columns
        else 0,
        "unique_norm_reviews": int(norm_rev.nunique()) if "Review" in df.columns else 0,
        "is_invalid_count": int(flags["is_invalid"].sum()),
        "is_invalid_pct": round(float(flags["is_invalid"].mean() * 100), 4),
    }

    return flags, conflicts_sample_df, summary
