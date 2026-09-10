from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier
from xgboost import XGBClassifier
import optuna
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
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
class CatBoostModel(BaseModel):
    def sample_params(self, trial: optuna.Trial) -> dict:
        return {
            "iterations": trial.suggest_int(
                "iterations", 100, 1000
            ),
            "learning_rate": trial.suggest_float(
                "learning_rate", 1e-3, 1e-1, log=True
            ),
            "depth": trial.suggest_int(
                "depth", 4, 10
            ),
            "l2_leaf_reg": trial.suggest_float(
                "l2_leaf_reg", 1.0, 10.0, log=True
            ),
            "random_strength": trial.suggest_float(
                "random_strength", 1e-3, 10.0, log=True
            )
        }

    def build(self, params: dict):
        return CatBoostClassifier(
            iterations=params["iterations"],
            learning_rate=params["learning_rate"],
            depth=params["depth"],
            l2_leaf_reg=params["l2_leaf_reg"],
            random_strength=params["random_strength"],
            loss_function="MultiClass",
            verbose=False,
            random_seed=42,
            thread_count=-1
        )


class LightGBMModel(BaseModel):
    def sample_params(self, trial: optuna.Trial) -> dict:
        return {
            "n_estimators": trial.suggest_int(
                "n_estimators", 50, 500
            ),
            "learning_rate": trial.suggest_float(
                "learning_rate", 1e-3, 1e-1, log=True
            ),
            "num_leaves": trial.suggest_int(
                "num_leaves", 15, 255
            ),
            "max_depth": trial.suggest_int(
                "max_depth", 3, 15
            ),
            "min_child_samples": trial.suggest_int(
                "min_child_samples", 10, 100
            ),
            "subsample": trial.suggest_float(
                "subsample", 0.6, 1.0
            ),
            "colsample_bytree": trial.suggest_float(
                "colsample_bytree", 0.6, 1.0
            )
        }

    def build(self, params: dict):
        return LGBMClassifier(
            n_estimators=params["n_estimators"],
            learning_rate=params["learning_rate"],
            num_leaves=params["num_leaves"],
            max_depth=params["max_depth"],
            min_child_samples=params["min_child_samples"],
            subsample=params["subsample"],
            colsample_bytree=params["colsample_bytree"],
            objective="multiclass",
            verbosity=-1,
            random_state=42,
            n_jobs=-1
        )
