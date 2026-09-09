from typing import Dict, Any, Union
import numpy as np
import pandas as pd
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    accuracy_score,
    log_loss
)


def compute_classification_metrics(
    model: Any,
    X: pd.DataFrame,
    y: Union[pd.Series, np.ndarray],
    labels: list = None
) -> Dict[str, Any]:
    """Calcula las metricas completas de clasificacion sobre un conjunto de datos.
    
    Retorna:
        Dict con:
        - accuracy
        - f1_weighted
        - f1_macro
        - log_loss (None si el modelo no tiene predict_proba o no aplica)
        - confusion_matrix (np.ndarray)
        - classification_report (dict)
        - classification_report_text (str formateado)
    """
    y_pred = model.predict(X)
    
    acc = accuracy_score(y, y_pred)
    f1_weighted = f1_score(y, y_pred, average="weighted", zero_division=0)
    f1_macro = f1_score(y, y_pred, average="macro", zero_division=0)
    
    # Intento de calculo de log_loss si el modelo implementa predict_proba
    loss = None
    if hasattr(model, "predict_proba"):
        try:
            y_proba = model.predict_proba(X)
            # Solo si coinciden las clases del target con las columnas predichas
            loss = log_loss(y, y_proba)
        except Exception:
            loss = None

    cm = confusion_matrix(y, y_pred, labels=labels)
    report_dict = classification_report(y, y_pred, labels=labels, output_dict=True, zero_division=0)
    report_str = classification_report(y, y_pred, labels=labels, zero_division=0)

    return {
        "accuracy": acc,
        "f1_weighted": f1_weighted,
        "f1_macro": f1_macro,
        "log_loss": loss,
        "confusion_matrix": cm,
        "classification_report": report_dict,
        "classification_report_text": report_str
    }
