import time
from typing import List, Dict, Any, Union
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from models.base import BaseModel
from evaluation.metrics import compute_classification_metrics
from preprocessing.samplers import balanced_sampling
def run_scaling_benchmark_stratified(
    model_wrapper: BaseModel,
    params: dict,
    X_train_full: pd.DataFrame,
    y_train_full: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    target_col: str,
    sample_fractions: List[float] = None
) -> pd.DataFrame:

    if sample_fractions is None:
        sample_fractions = [0.10, 0.20, 0.50, 1.00]

    results = []

    # Unimos X + y para poder utilizar balanced_sampling()
    train_data = X_train_full.copy()
    train_data[target_col] = y_train_full.values

    for frac in sample_fractions:

        # Para 100% no necesitamos muestrear
        if frac >= 1.0:
            sampled_data = train_data
        else:
            sampled_data = balanced_sampling(
                data=train_data,
                frac=frac,
                target_col=target_col,
                random_state=42
            )

        X_sub = sampled_data.drop(columns=[target_col])
        y_sub = sampled_data[target_col]

        # Modelo nuevo
        model = model_wrapper.build(params)

        # Tiempo de entrenamiento
        start_time = time.perf_counter()

        model.fit(X_sub, y_sub)

        fit_duration = time.perf_counter() - start_time

        # Métricas
        train_metrics = compute_classification_metrics(
            model,
            X_sub,
            y_sub
        )

        val_metrics = compute_classification_metrics(
            model,
            X_val,
            y_val
        )

        results.append({
            "sample_fraction": frac,
            "sample_size": len(X_sub),
            "fit_time_seconds": round(fit_duration, 4),

            "train_f1_weighted": round(
                train_metrics["f1_weighted"], 4
            ),

            "train_accuracy": round(
                train_metrics["accuracy"], 4
            ),

            "val_f1_weighted": round(
                val_metrics["f1_weighted"], 4
            ),

            "val_accuracy": round(
                val_metrics["accuracy"], 4
            ),

            "val_log_loss": (
                round(val_metrics["log_loss"], 4)
                if val_metrics["log_loss"] is not None
                else None
            )
        })

    return pd.DataFrame(results)
def run_scaling_benchmark(
    model_wrapper: BaseModel,
    params: dict,
    X_train_full: pd.DataFrame,
    y_train_full: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    sample_sizes: List[int] = None
) -> pd.DataFrame:
    """Evalua el comportamiento del modelo frente a incrementos en el tamanio muestral.
    
    Parametros:
        sample_sizes: Lista de tamanios enteros (ej: [100, 500, 1000, 5000, 10000]).
                      Si no se especifica o es None, usa [100, 500, 1000, 2500, 5000, 10000].
    
    Retorna:
        pd.DataFrame con las metricas registradas en cada paso:
        - sample_size
        - fit_time_seconds
        - train_f1_weighted
        - train_accuracy
        - val_f1_weighted
        - val_accuracy
        - val_log_loss
    """
    total_samples = len(X_train_full)
    if sample_sizes is None:
        default_sizes = [100, 500, 1000, 2500, 5000, 10000]
        sample_sizes = [s for s in default_sizes if s <= total_samples]
        if not sample_sizes or total_samples not in sample_sizes:
            sample_sizes.append(total_samples)

    results = []

    for size in sample_sizes:
        if size > total_samples:
            continue

        # Muestreo estratificado de tamaño 'size' a partir del set de Train
        if size == total_samples:
            X_sub, y_sub = X_train_full, y_train_full
        else:
            X_sub, _, y_sub, _ = train_test_split(
                X_train_full,
                y_train_full,
                train_size=size,
                stratify=y_train_full,
                random_state=42
            )

        # Instanciar un modelo nuevo para no arrastrar estado
        model = model_wrapper.build(params)

        # Medicion de tiempo de ajuste
        start_time = time.perf_counter()
        model.fit(X_sub, y_sub)
        fit_duration = time.perf_counter() - start_time

        # Metricas en el subconjunto de entrenamiento
        train_metrics = compute_classification_metrics(model, X_sub, y_sub)
        # Metricas en el conjunto fijo de validacion
        val_metrics = compute_classification_metrics(model, X_val, y_val)

        results.append({
            "sample_size": size,
            "fit_time_seconds": round(fit_duration, 4),
            "train_f1_weighted": round(train_metrics["f1_weighted"], 4),
            "train_accuracy": round(train_metrics["accuracy"], 4),
            "val_f1_weighted": round(val_metrics["f1_weighted"], 4),
            "val_accuracy": round(val_metrics["accuracy"], 4),
            "val_log_loss": round(val_metrics["log_loss"], 4) if val_metrics["log_loss"] else None
        })

    return pd.DataFrame(results)


def diagnose_bias_variance(scaling_df: pd.DataFrame, delta_threshold: float = 0.01) -> Dict[str, Any]:
    """Analiza la progresion de validacion para detectar s
    i el modelo llego a un limite de saturacion
    (rendimiento decreciente) y estimar sesgo/varianza.
    """
    if len(scaling_df) < 2:
        return {"diagnosis": "Datos insuficientes para diagnosticar escalamiento."}

    last_row = scaling_df.iloc[-1]
    prev_row = scaling_df.iloc[-2]

    f1_train = last_row["train_f1_weighted"]
    f1_val = last_row["val_f1_weighted"]
    gap = f1_train - f1_val
    marginal_gain = f1_val - prev_row["val_f1_weighted"]

    # Deteccion de meseta
    is_saturated = marginal_gain < delta_threshold

    if gap > 0.15:
        issue = "Alta varianza (Overfitting). El modelo memoriza el set de entrenamiento; incrementar datos o regularizar ayudará."
    elif f1_val < 0.60:
        issue = "Alto sesgo (Underfitting). El modelo carece de capacidad para capturar el patrón con las características actuales."
    else:
        issue = "Equilibrio sesgo-varianza aceptable."

    recommendation = (
        f"Anadir mas datos no genera mejoras significativas (ganancia marginal: {marginal_gain:.4f} < umbral {delta_threshold}). "
        f"El tamanio {prev_row['sample_size']} ya ofrece un rendimiento casi optimo."
        if is_saturated else
        f"El modelo sigue beneficiandose de mas datos (ganancia marginal: {marginal_gain:.4f})."
    )

    return {
        "final_sample_size": int(last_row["sample_size"]),
        "train_val_gap": round(gap, 4),
        "marginal_gain_last_step": round(marginal_gain, 4),
        "is_saturated": is_saturated,
        "issue": issue,
        "recommendation": recommendation
    }
