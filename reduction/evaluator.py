import logging
import numpy as np
import pandas as pd
from sklearn.metrics import silhouette_score
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsClassifier

from reduction.similarity_tests import trustworthiness_continuity

logging.basicConfig(level=logging.INFO, format='%(message)s')
#Son guías, noverdades absolutas. Siempre revisar el reporte completo antes de decidir.
THRESHOLDS = {
    "trustworthiness_min": 0.85,
    "silhouette_min": 0.05,   # separación de clusters suele ser baja en datos reales; 0.05 ya es indicio de estructura
    "knn_accuracy_min": 0.60,  # referencia laxa: cualquier cosa por debajo del azar+margen es sospechosa
}

# --------------------------------------------------------------------------
# Evaluación de reducción
def silhouette_check(X_reduced, y, sample_size=5000, random_state=42):
    n = X_reduced.shape[0]
    if n > sample_size:
        rng = np.random.RandomState(random_state)
        idx = rng.choice(n, size=sample_size, replace=False)
        X_sub, y_sub = X_reduced[idx], np.asarray(y)[idx]
    else:
        X_sub, y_sub = X_reduced, np.asarray(y)

    if len(np.unique(y_sub)) < 2:
        logging.warning("Silhouette score needs at least 2 classes.")
        return None

    score = silhouette_score(X_sub, y_sub)
    logging.info(f"Silhouette score (n={len(y_sub)}): {score:.4f}")
    return float(score)

#Prueba rápida: ¿un kNN simple ya logra separar las clases en el espacio reducido?
def knn_downstream_accuracy(X_reduced, y, k=5, cv=3):
    y_arr = np.asarray(y)
    class_counts = pd.Series(y_arr).value_counts()
    min_class_count = int(class_counts.min())

    if min_class_count < 2:
        logging.warning(
            f"kNN downstream accuracy ommited because the minority class has only "
            f"{min_class_count} samples"
        )
        return None, []

    effective_cv = min(cv, min_class_count)
    if effective_cv < cv:
        logging.warning(
            f"cv reduced from {cv} to {effective_cv}: the minority class has only "
            f"{min_class_count} samples."
        )
    k = min(k, min_class_count)  # kNN tampoco puede pedir más vecinos que muestras en la clase más chica
    model = KNeighborsClassifier(n_neighbors=k)
    scores = cross_val_score(model, X_reduced, y_arr, cv=effective_cv, scoring="accuracy")
    mean_acc = float(np.mean(scores))
    logging.info(f"kNN downstream accuracy (cv={effective_cv}, k={k}): {mean_acc:.4f}")
    return mean_acc, scores.tolist()

#Reporte de evaluación de reducción
def evaluate_reduction(X_original, X_reduced, y, reconstruction_mse=None, run_trustworthiness=True):
    report = {}
    if reconstruction_mse is not None:
        report["reconstruction_mse"] = reconstruction_mse

    if run_trustworthiness:
        # trustworthiness/continuity son costosos (O(n^2)); si el
        # conjunto es grande, se sub-muestrea igual que en nonlinear_methods.
        max_rows = 5000
        n = X_original.shape[0] if hasattr(X_original, "shape") else len(X_original)
        if n > max_rows:
            rng = np.random.RandomState(42)
            idx = rng.choice(n, size=max_rows, replace=False)
            X_o = np.asarray(X_original)[idx]
            X_r = np.asarray(X_reduced)[idx]
        else:
            X_o = np.asarray(X_original)
            X_r = np.asarray(X_reduced)
        report["trustworthiness_continuity"] = trustworthiness_continuity(X_o, X_r)

    sil = silhouette_check(X_reduced, y)
    if sil is not None:
        report["silhouette_score"] = sil

    knn_acc, knn_scores = knn_downstream_accuracy(X_reduced, y)
    report["knn_downstream_accuracy_mean"] = knn_acc
    report["knn_downstream_accuracy_folds"] = knn_scores
    checks = []
    if "trustworthiness_continuity" in report:
        checks.append(report["trustworthiness_continuity"]["trustworthiness"] >= THRESHOLDS["trustworthiness_min"])
    if "silhouette_score" in report:
        checks.append(report["silhouette_score"] >= THRESHOLDS["silhouette_min"])
    checks.append(knn_acc >= THRESHOLDS["knn_accuracy_min"]) if knn_acc is not None else None

    report["verdict"] = "pass" if all(checks) else "review"
    report["checks_passed"] = f"{sum(checks)}/{len(checks)}"

    logging.info(f"Reduction report: {report['verdict']} ({report['checks_passed']} checks passed).")
    return report