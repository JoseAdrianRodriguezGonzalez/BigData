import logging
import numpy as np
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.preprocessing import StandardScaler
logging.basicConfig(level=logging.INFO, format='%(message)s')

#PCA clásico. Requiere escalado crítico en KDD/HIGGS donde columnas mezclan bytes, tasas [0,1] y conteos enteros)
def run_pca(X, n_components=2, scale=True):
    scaler = StandardScaler() if scale else None
    X_in = scaler.fit_transform(X) if scaler is not None else X.values
    n_components = min(n_components, X_in.shape[1])
    model = PCA(n_components=n_components, random_state=42)
    X_transformed = model.fit_transform(X_in)

    info = {
        "method": "PCA",
        "n_components": n_components,
        "explained_variance_ratio": model.explained_variance_ratio_.tolist(),
        "cumulative_explained_variance": float(np.sum(model.explained_variance_ratio_)),
        "scaled_input": scale,
    }
    logging.info(
        f"PCA: {n_components} componentes -> "
        f"{info['cumulative_explained_variance']*100:.2f}% accumulated explained variety."
    )
    return X_transformed, model, scaler, info

#No requiere centrar los datos, por lo que es útil cuando la matriz es dispersa o tiene muchos ceros (p.ej. variables one-hot en KDD).
def run_svd(X, n_components=2, scale=False):
    scaler = StandardScaler(with_mean=False) if scale else None
    X_in = scaler.fit_transform(X) if scaler is not None else X.values
    n_components = min(n_components, X_in.shape[1] - 1) if X_in.shape[1] > 1 else 1
    model = TruncatedSVD(n_components=n_components, random_state=42)
    X_transformed = model.fit_transform(X_in)

    info = {
        "method": "SVD",
        "n_components": n_components,
        "explained_variance_ratio": model.explained_variance_ratio_.tolist(),
        "cumulative_explained_variance": float(np.sum(model.explained_variance_ratio_)),
        "scaled_input": scale,
    }
    logging.info(
        f"SVD: {n_components} componentes -> "
        f"{info['cumulative_explained_variance']*100:.2f}% accumulated explained variety."
    )
    return X_transformed, model, scaler, info

# LDA supervisado: maximiza separabilidad entre clases. El número máximo de componentes es min(n_features, n_classes - 1)
def run_lda(X, y, n_components=2, scale=True):
    scaler = StandardScaler() if scale else None
    X_in = scaler.fit_transform(X) if scaler is not None else X.values
    n_classes = len(np.unique(y))
    max_components = min(X_in.shape[1], n_classes - 1)
    if max_components < 1:
        raise ValueError("LDA requiere al menos 2 clases en el target.")
    n_components = min(n_components, max_components)

    model = LinearDiscriminantAnalysis(n_components=n_components)
    X_transformed = model.fit_transform(X_in, y)

    info = {
        "method": "LDA",
        "n_components": n_components,
        "max_possible_components": max_components,
        "explained_variance_ratio": (
            model.explained_variance_ratio_.tolist()
            if hasattr(model, "explained_variance_ratio_") else None
        ),
        "scaled_input": scale,
    }
    logging.info(f"LDA: {n_components} component(s) (maximum possible: {max_components}).")
    return X_transformed, model, scaler, info

#Que tanta información se pierde al comprimir y luego descomprimir. Útil para decidir cuántos componentes conservar (ver evaluator.py).
def reconstruction_error(model, scaler, X_original):
    X_in = scaler.transform(X_original) if scaler is not None else X_original.values
    X_transformed = model.transform(X_in)
    X_reconstructed = model.inverse_transform(X_transformed)
    mse = float(np.mean((X_in - X_reconstructed) ** 2))
    return mse
