from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier
from xgboost import XGBClassifier
import optuna

from models.base import BaseModel


class AdaBoostModel(BaseModel):
    def sample_params(self, trial: optuna.Trial) -> dict:
        return {
            "n_estimators": trial.suggest_int("n_estimators", 20, 300),
            "learning_rate": trial.suggest_float("learning_rate", 1e-3, 1e-1, log=True)
        }

    def build(self, params: dict):
        return AdaBoostClassifier(
            n_estimators=params["n_estimators"],
            learning_rate=params["learning_rate"],
            random_state=42
        )


class GradientBoostModel(BaseModel):
    def sample_params(self, trial: optuna.Trial) -> dict:
        return {
            "n_estimators": trial.suggest_int("n_estimators", 20, 300),
            "learning_rate": trial.suggest_float("learning_rate", 1e-3, 1e-1, log=True)
        }

    def build(self, params: dict):
        return GradientBoostingClassifier(
            n_estimators=params["n_estimators"],
            learning_rate=params["learning_rate"],
            random_state=42
        )


class XGBoostModel(BaseModel):
    def sample_params(self, trial: optuna.Trial) -> dict:
        return {
            "max_depth": trial.suggest_int("max_depth", 6, 20),
            "learning_rate": trial.suggest_float("learning_rate", 1e-3, 1e-1, log=True),
            "n_estimators": trial.suggest_int("n_estimators", 2, 30)
        }

    def build(self, params: dict):
        return XGBClassifier(
            max_depth=params["max_depth"],
            learning_rate=params["learning_rate"],
            n_estimators=params["n_estimators"],
            eval_metric="logloss",
            random_state=42
        )
