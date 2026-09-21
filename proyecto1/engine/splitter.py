
import numpy as np
import pandas as pd

from typing import Tuple
from sklearn.model_selection import train_test_split


def train_val_test_split(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.20,
    val_size: float = 0.10,
    random_state: int = 42
) -> Tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.Series,
    pd.Series,
    pd.Series
]:
    """
    Divide los datos en:

        Train      = 70%
        Validation = 10%
        Test       = 20%

    Las clases con menos de 2 muestras se mantienen exclusivamente
    en Train.

    La estratificación se utiliza únicamente cuando todas las clases
    presentes en el conjunto tienen suficientes muestras.
    """

    # ==========================================================
    # 1. Identificar clases extremadamente pequeñas
    # ==========================================================

    class_counts = y.value_counts()

    singleton_mask = y.isin(
        class_counts[class_counts < 2].index
    )

    X_rare = X.loc[singleton_mask]
    y_rare = y.loc[singleton_mask]

    X_normal = X.loc[~singleton_mask]
    y_normal = y.loc[~singleton_mask]

    print(
        f"Clases singleton enviadas a train: "
        f"{len(X_rare)} muestras"
    )

    # ==========================================================
    # 2. TEST
    # ==========================================================

    counts_normal = y_normal.value_counts()

    use_stratify = counts_normal.min() >= 2

    X_temp, X_test, y_temp, y_test = train_test_split(
        X_normal,
        y_normal,
        test_size=test_size,
        random_state=random_state,
        stratify=y_normal if use_stratify else None
    )

    # ==========================================================
    # 3. VALIDATION
    # ==========================================================

    relative_val_size = (
        val_size / (1.0 - test_size)
    )

    counts_temp = y_temp.value_counts()

    use_stratify = counts_temp.min() >= 2

    X_train, X_val, y_train, y_val = train_test_split(
        X_temp,
        y_temp,
        test_size=relative_val_size,
        random_state=random_state,
        stratify=y_temp if use_stratify else None
    )

    # ==========================================================
    # 4. Agregar singleton al TRAIN
    # ==========================================================

    if len(X_rare) > 0:

        X_train = pd.concat(
            [X_train, X_rare],
            ignore_index=True
        )

        y_train = pd.concat(
            [y_train, y_rare],
            ignore_index=True
        )

    # ==========================================================
    # 5. Mezclar TRAIN
    # ==========================================================

    rng = np.random.default_rng(random_state)

    indices = rng.permutation(
        len(X_train)
    )

    X_train = X_train.iloc[
        indices
    ].reset_index(drop=True)

    y_train = y_train.iloc[
        indices
    ].reset_index(drop=True)

    # ==========================================================
    # 6. Reset índices
    # ==========================================================

    X_val = X_val.reset_index(drop=True)
    y_val = y_val.reset_index(drop=True)

    X_test = X_test.reset_index(drop=True)
    y_test = y_test.reset_index(drop=True)

    # ==========================================================
    # 7. Información del split
    # ==========================================================

    print("\nSplit:")
    print(f"Train: {len(X_train):,}")
    print(f"Val  : {len(X_val):,}")
    print(f"Test : {len(X_test):,}")

    print("\nClases:")
    print(f"Original : {y.nunique()}")
    print(f"Train    : {y_train.nunique()}")
    print(f"Val      : {y_val.nunique()}")
    print(f"Test     : {y_test.nunique()}")

    return (
        X_train,
        X_val,
        X_test,
        y_train,
        y_val,
        y_test
    )
