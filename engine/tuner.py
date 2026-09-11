import optuna
import pandas as pd

from sklearn.metrics import f1_score

from models import MODEL_REGISTRY
from models.base import BaseModel


# Configuración de qué modelos corresponden a cada dataset
DATASET_MODELOS = {
    "epsilon": [
        "bayesgauss",
        "regresionlogistica",
        "knn",
        "linearsvm",
        "catboost",
        "xgboost",
        "svm",
    ],

    "higgs": [
        "xgboost",
        "catboost",
        "lightgbm"
        "gradientboost",
        "randomforest",
    ],

    "kdd": [
        
        "bayesgauss",
        "arbol",
        "randomforest",
        "catboost"
    ],

    "rlcp": [
        "svm",
        "bayesgauss",
        "bayesmulti",
        "arbol",
        "lightgbm",
        "randomforest"
    ]
}


def get_models_for_dataset(dataset_name: str) -> list:
    """Devuelve los modelos asignados según el dataset."""

    return DATASET_MODELOS.get(
        dataset_name.lower(),
        ["knn", "randomforest", "bayesmulti"]
    )


class ModelTuner:
    """
    Orquesta la optimización de hiperparámetros con Optuna.

    El tuning utiliza un conjunto de entrenamiento y una
    validación fija. La métrica objetivo es Macro-F1.
    """

    def __init__(
        self,
        model_wrapper: BaseModel,
        random_state: int = 42
    ):
        self.wrapper = model_wrapper
        self.random_state = random_state


    def _objective(
        self,
        trial: optuna.Trial,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: pd.DataFrame,
        y_val: pd.Series
    ) -> float:

        # --------------------------------------------------------
        # 1. Obtener hiperparámetros propuestos por Optuna
        # --------------------------------------------------------

        params = self.wrapper.sample_params(trial)

        # --------------------------------------------------------
        # 2. Construir modelo
        # --------------------------------------------------------

        model = self.wrapper.build(params)

        # --------------------------------------------------------
        # 3. Entrenar
        # --------------------------------------------------------

        model.fit(
            X_train,
            y_train
        )

        # --------------------------------------------------------
        # 4. Predecir validation
        # --------------------------------------------------------

        y_pred = model.predict(X_val)

        # --------------------------------------------------------
        # 5. Macro-F1
        # --------------------------------------------------------

        score = f1_score(
            y_val,
            y_pred,
            average="macro",
            zero_division=0
        )

        return score


    def tune(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: pd.DataFrame,
        y_val: pd.Series,
        n_trials: int = 50
    ) -> dict:
        """
        Ejecuta la optimización de hiperparámetros.

        Cada trial entrena sobre X_train/y_train y evalúa
        sobre X_val/y_val utilizando Macro-F1.
        """

        study = optuna.create_study(
            direction="maximize"
        )

        study.optimize(
            lambda trial: self._objective(
                trial,
                X_train,
                y_train,
                X_val,
                y_val
            ),
            n_trials=n_trials
        )

        return {
            "best_score": study.best_value,
            "best_params": study.best_params,
            "study": study
        }
