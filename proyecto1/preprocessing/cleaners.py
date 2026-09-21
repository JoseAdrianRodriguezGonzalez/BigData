import pandas as pd
from sklearn.preprocessing import OneHotEncoder


def preprocess_csv(df):
    try:
        # La última columna se considera target y no se modifica
        target_col = df.columns[-1]
        target = df[target_col].copy()

        features = df.iloc[:, :-1].copy()

        # Detectar columnas categóricas y de fecha
        categorical_cols = features.select_dtypes(
            include=["object", "string", "category"]
        ).columns.tolist()

        datetime_cols = features.select_dtypes(
            include=["datetime", "datetimetz"]
        ).columns.tolist()

        # One-Hot Encoding para columnas categóricas
        if categorical_cols:
            encoder = OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False
            )

            encoded = encoder.fit_transform(features[categorical_cols])

            encoded_cols = encoder.get_feature_names_out(categorical_cols)

            encoded_df = pd.DataFrame(
                encoded,
                columns=encoded_cols,
                index=features.index
            )

            # Eliminar categóricas originales y agregar las codificadas
            features = features.drop(columns=categorical_cols)
            features = pd.concat([features, encoded_df], axis=1)

        # Agregar nuevamente el target sin modificarlo
        features[target_col] = target

        print(
            f"Preprocessing completed: "
            f"{len(categorical_cols)} categorical columns encoded, "
            f"{len(datetime_cols)} datetime columns preserved, "
            f"target '{target_col}' preserved."
        )

        return features

    except Exception as e:
        print(f"Error processing DataFrame: {e}")
        return None
