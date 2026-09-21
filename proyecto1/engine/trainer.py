import os
import joblib
import pandas as pd
from models.base import BaseModel


class ModelTrainer:
    """Entrena el estimador final y gestiona la persistencia de artefactos."""

    def __init__(self, model_wrapper: BaseModel, params: dict):
        self.wrapper = model_wrapper
        self.params = params
        self.model = self.wrapper.build(self.params)

    def train(self, X_train: pd.DataFrame, y_train: pd.Series):
        """Entrena el estimador sobre el conjunto proporcionado."""
        self.model.fit(X_train, y_train)
        return self.model

    def save(self, filepath: str):
        """Persiste el estimador entrenado en disco usando joblib."""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        joblib.dump(self.model, filepath)

    @staticmethod
    def load(filepath: str):
        """Carga un modelo previamente guardado en disco."""
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"El artefacto {filepath} no existe.")
        return joblib.load(filepath)
