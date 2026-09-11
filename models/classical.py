from sklearn.svm import SVC,LinearSVC
from sklearn.naive_bayes import GaussianNB, MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
import optuna

from models.base import BaseModel


class SVMModel(BaseModel):
    def sample_params(self, trial: optuna.Trial) -> dict:
        return {
            "svm_c": trial.suggest_float(
                "svm_c", 1e-2, 1e2, log=True
            )
        }

    def build(self, params: dict):
        return SVC(
            C=params["svm_c"],
            probability=False,
            random_state=42
        )


class LinearSVMModel(BaseModel):
    def sample_params(self, trial: optuna.Trial) -> dict:
        return {
            "svm_c": trial.suggest_float(
                "svm_c", 1e-3, 1e2, log=True
            )
        }

    def build(self, params: dict):
        return LinearSVC(
            C=params["svm_c"],
            max_iter=5000,
            random_state=42
        )
class BayesGaussModel(BaseModel):
    def sample_params(self, trial: optuna.Trial) -> dict:
        return {
            "var_smooth": trial.suggest_float("var_smooth", 1e-11, 1e-2, log=True)
        }

    def build(self, params: dict):
        return GaussianNB(var_smoothing=params["var_smooth"])


class BayesMultiModel(BaseModel):
    def sample_params(self, trial: optuna.Trial) -> dict:
        return {
            "alpha": trial.suggest_float("alpha", 1e-3, 1e1, log=True)
        }

    def build(self, params: dict):
        return MultinomialNB(alpha=params["alpha"])


class LogisticRegressionModel(BaseModel):
    def sample_params(self, trial: optuna.Trial) -> dict:
        return {
            "C": trial.suggest_float("C", 1e-3, 1e2, log=True),
            "max_iter": trial.suggest_int("max_iter", 10, 100)
        }

    def build(self, params: dict):
        return LogisticRegression(
            C=params["C"],
            max_iter=params["max_iter"],
            random_state=42
        )


class KNNModel(BaseModel):
    def sample_params(self, trial: optuna.Trial) -> dict:
        return {
            "n_neighbors": trial.suggest_int("n_neighbors", 1, 31, step=2),
            "distances": trial.suggest_categorical(
                "distances", ["euclidean", "manhattan", "chebyshev", "hamming", "cosine"]
            )
        }

    def build(self, params: dict):
        return KNeighborsClassifier(
            n_neighbors=params["n_neighbors"],
            metric=params["distances"]
        )
