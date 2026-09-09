from typing import Tuple
import pandas as pd
from sklearn.model_selection import train_test_split


def train_val_test_split(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.20,
    val_size: float = 0.10,
    random_state: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    """Divide las caracteristicas y etiquetas en conjuntos de 
    Train (70%), Validation (10%) y Test (20%).
    
    Aplica estratificacion en ambas divisiones para preservar la proporcion de clases
    
    Retorna:
        X_train, X_val, X_test, y_train, y_val, y_test
    """
    # 1. Separar el conjunto de Test (20%)
    X_temp, X_test, y_temp, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state
    )

    # 2. Del 80% restante, extraer la fracción para obtener exactamente el 10% del total
    # (0.10 / (1.0 - 0.20) = 0.10 / 0.80 = 0.125)
    relative_val_size = val_size / (1.0 - test_size)

    X_train, X_val, y_train, y_val = train_test_split(
        X_temp,
        y_temp,
        test_size=relative_val_size,
        stratify=y_temp,
        random_state=random_state
    )

    return X_train, X_val, X_test, y_train, y_val, y_test
