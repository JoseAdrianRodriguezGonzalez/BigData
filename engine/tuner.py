import optuna
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score

from models import MODEL_REGISTRY
from models.base import BaseModel

# Configuracion de que modelos corresponden a cada dataset
DATASET_MODELOS = {
    "epsilon": ["svm", "bayesgauss", "regresionlogistica", "knn"],
    "higgs": ["gradientboost", "randomforest", "xgboost", "adaboost", "arbol"],
    "kdd": ["svm", "bayesgauss", "arbol", "randomforest"],
    "rlcp": ["svm", "bayesgauss", "bayesmulti", "arbol", "randomforest"]
}


def get_models_for_dataset(dataset_name: str) -> list:
    """Devuelve los modelos asignados segun el dataset."""
    return DATASET_MODELOS.get(dataset_name.lower(), ["knn", "randomforest", "bayesmulti"])


class ModelTuner:
    """Orquesta la optimizacion de hiperparametros con Optuna y CV estratificado."""

    def __init__(self, model_wrapper: BaseModel, cv_splits: int = 5, random_state: int = 42):
        self.wrapper = model_wrapper
        self.cv_splits = cv_splits
        self.random_state = random_state

    def _objective(self, trial: optuna.Trial, X: pd.DataFrame, y: pd.Series) -> float:
        params = self.wrapper.sample_params(trial)
        model = self.wrapper.build(params)

        cv = StratifiedKFold(n_splits=self.cv_splits, shuffle=True, random_state=self.random_state)
        score = cross_val_score(model, X, y, cv=cv, n_jobs=-1, scoring="f1_weighted").mean()
        return score

    def tune(self, X_train: pd.DataFrame, y_train: pd.Series, n_trials: int = 50) -> dict:
        """Ejecuta la optimizacion bayesiana y devuelve 
        los mejores parametros y valor de score."""
        
        study = optuna.create_study(direction="maximize")
        study.optimize(lambda trial: self._objective(trial, X_train, y_train), n_trials=n_trials)

        return {
            "best_score": study.best_value,
            "best_params": study.best_params,
            "study": study
        }
