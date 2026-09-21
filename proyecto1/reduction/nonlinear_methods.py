import logging
import numpy as np
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
logging.basicConfig(level=logging.INFO, format='%(message)s')
MAX_RECOMMENDED_ROWS = 20000


def _warn_if_too_large(X):
    if X.shape[0] > MAX_RECOMMENDED_ROWS:
        logging.warning(
            f"Running a non-linear method on {X.shape[0]} rows. "
            f"It is recommended to sub-sample to <= {MAX_RECOMMENDED_ROWS} rows "
            f"(use random_sampling) for reasonable computation times."
        )


def run_tsne(X, n_components=2, perplexity=30, scale=True, random_state=42):
    _warn_if_too_large(X)
    scaler = StandardScaler() if scale else None
    X_in = scaler.fit_transform(X) if scaler is not None else X.values

    perplexity = min(perplexity, max(5, (X_in.shape[0] - 1) // 3))
    model = TSNE(
        n_components=n_components,
        perplexity=perplexity,
        random_state=random_state,
        init="pca",
        learning_rate="auto",
    )
    X_transformed = model.fit_transform(X_in)

    info = {
        "method": "t-SNE",
        "n_components": n_components,
        "perplexity_used": perplexity,
        "kl_divergence": float(model.kl_divergence_),
        "n_rows_used": int(X_in.shape[0]),
        "scaled_input": scale,
    }
    logging.info(f"t-SNE: KL divergence final = {info['kl_divergence']:.4f}")
    return X_transformed, model, scaler, info


def run_umap(X, n_components=2, n_neighbors=15, min_dist=0.1, scale=True, random_state=42):
    try:
        import umap
    except ImportError as e:
        raise ImportError(
            "umap-learn is not installed. Please install it using 'pip install umap-learn' to use UMAP."
        ) from e

    _warn_if_too_large(X)
    scaler = StandardScaler() if scale else None
    X_in = scaler.fit_transform(X) if scaler is not None else X.values

    n_neighbors = min(n_neighbors, X_in.shape[0] - 1)
    model = umap.UMAP(
        n_components=n_components,
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        random_state=random_state,
    )
    X_transformed = model.fit_transform(X_in)

    info = {
        "method": "UMAP",
        "n_components": n_components,
        "n_neighbors_used": n_neighbors,
        "min_dist": min_dist,
        "n_rows_used": int(X_in.shape[0]),
        "scaled_input": scale,
    }
    logging.info(f"UMAP: projection to {n_components}D completed on {X_in.shape[0]} rows.")
    return X_transformed, model, scaler, info
