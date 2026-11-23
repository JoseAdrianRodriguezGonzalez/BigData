#Política de duplicados, conflictos y exclusiones
import pandas as pd
import numpy as np


def apply_policy(
    df: pd.DataFrame,
    clean_reviews: list[str],
    empty_review_mask: pd.Series,
) -> tuple[pd.DataFrame, pd.DataFrame, list[dict], dict]:
    # Aplica política estricta de filas sobre review_clean
    n = len(df)
    status = pd.Series(["kept"] * n, index=df.index, dtype="object")
    dup_group_id = pd.Series([pd.NA] * n, index=df.index, dtype="Int64")
    label_conflict = pd.Series([False] * n, index=df.index, dtype="bool")

    # 1. Marcar reseñas vacías
    status[empty_review_mask] = "excluded_review_empty"

    # 2. Agrupar reseñas no vacías duplicadas
    df_temp = pd.DataFrame(
        {
            "raw_row": df["raw_row"].astype(np.int64)
            if "raw_row" in df.columns
            else range(n),
            "review_clean": clean_reviews,
            "Town": df["Town"].values if "Town" in df.columns else [""] * n,
            "Type": df["Type"].values if "Type" in df.columns else [""] * n,
            "Polarity": df["Polarity"].values if "Polarity" in df.columns else [""] * n,
        },
        index=df.index,
    )

    dup_mask = (~empty_review_mask) & df_temp["review_clean"].duplicated(keep=False)
    dup_sub = df_temp[dup_mask]

    group_counter = 0
    conflict_town_groups = 0
    conflict_label_groups = 0
    conflict_details = []

    for rev, g in dup_sub.groupby("review_clean"):
        group_counter += 1
        g_indices = g.sort_values("raw_row").index
        dup_group_id.loc[g_indices] = group_counter

        diff_town = g["Town"].nunique() > 1
        diff_type = g["Type"].nunique() > 1
        diff_pol = g["Polarity"].nunique() > 1

        if diff_town:
            conflict_town_groups += 1
            status.loc[g_indices] = "excluded_conflict_town"
            conflict_details.append(
                {
                    "dup_group_id": int(group_counter),
                    "conflict_type": "Town (Pueblos distintos)",
                    "towns": [str(t) for t in g["Town"].unique()],
                    "types": [str(t) for t in g["Type"].unique()],
                    "polarities": [str(p) for p in g["Polarity"].unique()],
                    "review_length": int(len(rev)),
                    "review_snippet": str(rev[:120]),
                    "rows_affected": [int(x) for x in g["raw_row"].values],
                }
            )
        else:
            first_idx = g_indices[0]
            other_indices = g_indices[1:]
            status.loc[first_idx] = "kept"
            status.loc[other_indices] = "excluded_duplicate"

            if diff_type or diff_pol:
                label_conflict.loc[first_idx] = True
                conflict_label_groups += 1
                reasons = []
                if diff_type:
                    reasons.append("Type")
                if diff_pol:
                    reasons.append("Polarity")
                conflict_details.append(
                    {
                        "dup_group_id": int(group_counter),
                        "conflict_type": " / ".join(reasons),
                        "towns": [str(t) for t in g["Town"].unique()],
                        "types": [str(t) for t in g["Type"].unique()],
                        "polarities": [str(p) for p in g["Polarity"].unique()],
                        "review_length": int(len(rev)),
                        "review_snippet": str(rev[:120]),
                        "rows_affected": [int(x) for x in g["raw_row"].values],
                    }
                )

    # Construir DataFrame de exclusiones
    exclusions_list = []
    for idx in df.index:
        st = status.loc[idx]
        if st != "kept":
            motivo = ""
            if st == "excluded_review_empty":
                motivo = "Review vacía tras normalización"
            elif st == "excluded_conflict_town":
                motivo = "Conflicto crítico de Town (misma reseña en distintos pueblos mágicos)"
            elif st == "excluded_duplicate":
                motivo = (
                    "Duplicado de reseña (se conserva primera aparición por raw_row)"
                )

            raw_val = str(df.loc[idx, "Review"]) if "Review" in df.columns else ""
            exclusions_list.append(
                {
                    "raw_row": int(df.loc[idx, "raw_row"])
                    if "raw_row" in df.columns
                    else int(idx),
                    "status": st,
                    "dup_group_id": dup_group_id.loc[idx],
                    "motivo": motivo,
                    "primeros_100_caracteres": raw_val[:100],
                }
            )

    exclusions_df = pd.DataFrame(exclusions_list)

    summary = {
        "status_counts": status.value_counts().to_dict(),
        "total_duplicate_groups": group_counter,
        "conflict_town_groups": conflict_town_groups,
        "conflict_label_groups": conflict_label_groups,
        "total_exclusions": len(exclusions_list),
    }

    flags_df = pd.DataFrame(
        {
            "status": status,
            "dup_group_id": dup_group_id,
            "label_conflict": label_conflict,
        }
    )

    return flags_df, exclusions_df, conflict_details, summary
