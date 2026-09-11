import os
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve, auc, precision_recall_curve, average_precision_score


def plot_learning_curves(scaling_df: pd.DataFrame, save_path: str = None):
    """Grafica las curvas de aprendizaje y tiempo de entrenamiento vs tamaño muestral."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Grafica 1: F1-score vs Tamanio de muestra
    ax1.plot(scaling_df["sample_size"], scaling_df["train_f1_weighted"], marker="o", label="Train F1-Weighted", color="royalblue")
    ax1.plot(scaling_df["sample_size"], scaling_df["val_f1_weighted"], marker="s", label="Val F1-Weighted", color="darkorange")
    ax1.set_title("Curva de Aprendizaje (Escalamiento)")
    ax1.set_xlabel("Tamaño de Muestra de Entrenamiento (N)")
    ax1.set_ylabel("F1 Weighted Score")
    ax1.grid(True, linestyle="--", alpha=0.6)
    ax1.legend()

    # Grafica 2: Tiempo de computo vs Tamanio de muestra
    ax2.plot(scaling_df["sample_size"], scaling_df["fit_time_seconds"], marker="^", color="crimson", label="Tiempo de Ajuste")
    ax2.set_title("Costo Computacional vs Escalamiento")
    ax2.set_xlabel("Tamaño de Muestra de Entrenamiento (N)")
    ax2.set_ylabel("Segundos (s)")
    ax2.grid(True, linestyle="--", alpha=0.6)
    ax2.legend()

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300)
        plt.close()
    else:
        plt.show()


def plot_confusion_matrix(cm: np.ndarray, class_names: list = None, save_path: str = None):
    """Grafica la matriz de confusion como un mapa de calor."""
    plt.figure(figsize=(7, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names if class_names is not None else "auto",
        yticklabels=class_names if class_names is not None else "auto"
    )
    plt.title("Matriz de Confusión")
    plt.xlabel("Clase Predicha")
    plt.ylabel("Clase Verdadera")
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300)
        plt.close()
    else:
        plt.show()


def plot_roc_pr_curves(model, X_test: pd.DataFrame, y_test: pd.Series, pos_label: int = 1, save_path: str = None):
    """Grafica las curvas ROC y Precision-Recall para problemas 
    binarios o multiclase convertida."""
    if not hasattr(model, "predict_proba"):
        print("El modelo no soporta predict_proba; no se pueden generar curvas ROC / PR.")
        return

    y_proba = model.predict_proba(X_test)
    
    # Manejo binario (columna positiva)
    if y_proba.shape[1] == 2:
        y_scores = y_proba[:, 1]
    else:
        # Si es multiclase, tomamos la probabilidad de la clase dada por pos_label si existe
        y_scores = y_proba[:, pos_label]

    fpr, tpr, _ = roc_curve(y_test, y_scores, pos_label=pos_label)
    roc_auc = auc(fpr, tpr)

    precision, recall, _ = precision_recall_curve(y_test, y_scores, pos_label=pos_label)
    pr_auc = average_precision_score(y_test == pos_label, y_scores)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # ROC
    ax1.plot(fpr, tpr, color="darkorange", lw=2, label=f"ROC curve (AUC = {roc_auc:.3f})")
    ax1.plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--")
    ax1.set_xlim([0.0, 1.0])
    ax1.set_ylim([0.0, 1.05])
    ax1.set_xlabel("Tasa de Falsos Positivos (FPR)")
    ax1.set_ylabel("Tasa de Verdaderos Positivos (TPR)")
    ax1.set_title("Curva ROC")
    ax1.legend(loc="lower right")
    ax1.grid(True, linestyle="--", alpha=0.6)

    # Precision-Recall
    ax2.plot(recall, precision, color="purple", lw=2, label=f"PR curve (AP = {pr_auc:.3f})")
    ax2.set_xlim([0.0, 1.0])
    ax2.set_ylim([0.0, 1.05])
    ax2.set_xlabel("Recall")
    ax2.set_ylabel("Precision")
    ax2.set_title("Curva Precision-Recall")
    ax2.legend(loc="lower left")
    ax2.grid(True, linestyle="--", alpha=0.6)

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300)
        plt.close()
    else:
        plt.show()
