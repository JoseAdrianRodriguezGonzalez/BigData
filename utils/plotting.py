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


def plot_roc_pr_curves(
    model,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    pos_label: int = 1,
    save_path: str = None
):
    """
    Grafica ROC y Precision-Recall para clasificación
    binaria o multiclase.

    Binario:
        ROC y PR de la clase positiva.

    Multiclase:
        ROC OvR y PR OvR para cada clase,
        además de AUC/AP macro.
    """

    if not hasattr(model, "predict_proba"):
        print(
            "El modelo no soporta predict_proba; "
            "no se pueden generar curvas ROC / PR."
        )
        return

    y_proba = model.predict_proba(X_test)
    classes = model.classes_

    # =========================================================
    # BINARIO
    # =========================================================

    if len(classes) == 2:

        # Buscar posición de la clase positiva
        if pos_label not in classes:
            raise ValueError(
                f"pos_label={pos_label} no existe en las clases "
                f"del modelo: {classes}"
            )

        pos_idx = np.where(classes == pos_label)[0][0]
        y_scores = y_proba[:, pos_idx]

        y_binary = (np.asarray(y_test) == pos_label).astype(int)

        # ROC
        fpr, tpr, _ = roc_curve(
            y_binary,
            y_scores
        )

        roc_auc = auc(fpr, tpr)

        # PR
        precision, recall, _ = precision_recall_curve(
            y_binary,
            y_scores
        )

        pr_auc = average_precision_score(
            y_binary,
            y_scores
        )

        fig, (ax1, ax2) = plt.subplots(
            1, 2,
            figsize=(14, 5)
        )

        # ROC
        ax1.plot(
            fpr,
            tpr,
            lw=2,
            label=f"ROC (AUC = {roc_auc:.3f})"
        )

        ax1.plot(
            [0, 1],
            [0, 1],
            lw=2,
            linestyle="--"
        )

        ax1.set_xlim([0.0, 1.0])
        ax1.set_ylim([0.0, 1.05])
        ax1.set_xlabel("False Positive Rate")
        ax1.set_ylabel("True Positive Rate")
        ax1.set_title("ROC Curve")
        ax1.legend(loc="lower right")
        ax1.grid(True, linestyle="--", alpha=0.6)

        # PR
        ax2.plot(
            recall,
            precision,
            lw=2,
            label=f"PR (AP = {pr_auc:.3f})"
        )

        ax2.set_xlim([0.0, 1.0])
        ax2.set_ylim([0.0, 1.05])
        ax2.set_xlabel("Recall")
        ax2.set_ylabel("Precision")
        ax2.set_title("Precision-Recall Curve")
        ax2.legend(loc="lower left")
        ax2.grid(True, linestyle="--", alpha=0.6)

    # =========================================================
    # MULTICLASE
    # =========================================================

    else:

        y_test_array = np.asarray(y_test)

        # ROC AUC macro OvR
        roc_auc_macro = roc_auc_score(
            y_test_array,
            y_proba,
            multi_class="ovr",
            average="macro"
        )

        # AP macro OvR
        ap_scores = []

        fig, (ax1, ax2) = plt.subplots(
            1, 2,
            figsize=(14, 5)
        )

        for i, cls in enumerate(classes):

            # One-vs-Rest
            y_binary = (
                y_test_array == cls
            ).astype(int)

            y_scores = y_proba[:, i]

            # ---------------------------------------------
            # ROC
            # ---------------------------------------------

            fpr, tpr, _ = roc_curve(
                y_binary,
                y_scores
            )

            roc_auc_cls = auc(
                fpr,
                tpr
            )

            ax1.plot(
                fpr,
                tpr,
                lw=1,
                alpha=0.5,
                label=f"Clase {cls} (AUC={roc_auc_cls:.3f})"
            )

            # ---------------------------------------------
            # Precision-Recall
            # ---------------------------------------------

            precision, recall, _ = precision_recall_curve(
                y_binary,
                y_scores
            )

            ap_cls = average_precision_score(
                y_binary,
                y_scores
            )

            ap_scores.append(ap_cls)

            ax2.plot(
                recall,
                precision,
                lw=1,
                alpha=0.5,
                label=f"Clase {cls} (AP={ap_cls:.3f})"
            )

        ap_macro = np.mean(ap_scores)

        # ROC
        ax1.plot(
            [0, 1],
            [0, 1],
            linestyle="--",
            lw=2
        )

        ax1.set_xlim([0.0, 1.0])
        ax1.set_ylim([0.0, 1.05])
        ax1.set_xlabel("False Positive Rate")
        ax1.set_ylabel("True Positive Rate")
        ax1.set_title(
            f"ROC OvR — Macro AUC = {roc_auc_macro:.3f}"
        )

        # PR
        ax2.set_xlim([0.0, 1.0])
        ax2.set_ylim([0.0, 1.05])
        ax2.set_xlabel("Recall")
        ax2.set_ylabel("Precision")
        ax2.set_title(
            f"Precision-Recall OvR — Macro AP = {ap_macro:.3f}"
        )

        # Con 23 clases, la leyenda puede ser enorme
        ax1.legend(
            loc="lower right",
            fontsize=7
        )

        ax2.legend(
            loc="lower left",
            fontsize=7
        )

        ax1.grid(True, linestyle="--", alpha=0.6)
        ax2.grid(True, linestyle="--", alpha=0.6)

    plt.tight_layout()

    if save_path:
        directory = os.path.dirname(save_path)

        if directory:
            os.makedirs(
                directory,
                exist_ok=True
            )

        plt.savefig(
            save_path,
            dpi=300
        )
        plt.close()

    else:
        plt.show()
