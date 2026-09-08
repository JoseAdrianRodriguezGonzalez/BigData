import logging
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, wasserstein_distance
from sklearn.manifold import trustworthiness
logging.basicConfig(level=logging.INFO, format='%(message)s')

#Compara la distribución de las columnas numéricas de dos dataframes y devuelve un resumen de las diferencias encontradas.
def distribution_similarity(df_a, df_b, alpha=0.05, top_k=30):
    common_cols = [c for c in df_a.columns if c in df_b.columns]
    numeric_cols = [
        c for c in common_cols
        if pd.api.types.is_numeric_dtype(df_a[c]) and pd.api.types.is_numeric_dtype(df_b[c])
    ]
    ks_results = {}
    wasserstein_results = {}
    n_significant_shift = 0

    for col in numeric_cols:
        a = df_a[col].dropna().values
        b = df_b[col].dropna().values
        if len(a) < 2 or len(b) < 2:
            continue
        stat, p_value = ks_2samp(a, b)
        ks_results[col] = {"statistic": float(stat), "p_value": float(p_value)}
        wasserstein_results[col] = float(wasserstein_distance(a, b))
        if p_value < alpha:
            n_significant_shift += 1

    # las columnas con mayor "shift" (útiles para revisar primero)
    worst_cols = sorted(wasserstein_results, key=wasserstein_results.get, reverse=True)[:top_k]

    result = {
        "method": "distribution_similarity_KS_Wasserstein",
        "alpha": alpha,
        "n_columns_compared": len(numeric_cols),
        "n_columns_with_significant_shift": n_significant_shift,
        "worst_shift_columns": {c: wasserstein_results[c] for c in worst_cols},
        "ks_worst_columns": {c: ks_results[c] for c in worst_cols},
    }
    logging.info(
        f"Distribution similarity: {n_significant_shift}/{len(numeric_cols)} columns "
        f"with significant shift (KS, alpha={alpha})."
    )
    return result

#¿los vecinos cercanos en el espacio reducido también eran vecinos cercanos en el espacio original?
def trustworthiness_continuity(X_original, X_embedded, n_neighbors=10):
    X_orig = np.asarray(X_original)
    X_emb = np.asarray(X_embedded)
    n_neighbors = min(n_neighbors, X_orig.shape[0] - 2)
    trust = trustworthiness(X_orig, X_emb, n_neighbors=n_neighbors)
    continuity = trustworthiness(X_emb, X_orig, n_neighbors=n_neighbors)
    result = {
        "method": "trustworthiness_continuity",
        "n_neighbors": n_neighbors,
        "trustworthiness": float(trust),
        "continuity": float(continuity),
    }
    logging.info(
        f"Trustworthiness={trust:.4f}, Continuity={continuity:.4f} "
        f"(1.0 = perfect preservation)."
    )
    return result
