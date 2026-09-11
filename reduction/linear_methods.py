import logging
import numpy as np
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.preprocessing import StandardScaler

from sklearn.decomposition import IncrementalPCA
import pyarrow.parquet as pq
from reduction.loader import unpack_epsilon_inputs

import os
import gc
import pandas as pd
import pyarrow as pa

logging.basicConfig(level=logging.INFO, format='%(message)s')

#PCA clásico. Requiere escalado crítico en KDD/HIGGS donde columnas mezclan bytes, tasas [0,1] y conteos enteros)
def run_pca(X, n_components=2, scale=True):
    scaler = StandardScaler() if scale else None
    X_in = scaler.fit_transform(X) if scaler is not None else X.values
    n_components = min(n_components, X_in.shape[1])
    model = PCA(n_components=n_components, random_state=42)
    X_transformed = model.fit_transform(X_in)

    info = {
        "method": "PCA",
        "n_components": n_components,
        "explained_variance_ratio": model.explained_variance_ratio_.tolist(),
        "cumulative_explained_variance": float(np.sum(model.explained_variance_ratio_)),
        "scaled_input": scale,
    }
    logging.info(
        f"PCA: {n_components} componentes -> "
        f"{info['cumulative_explained_variance']*100:.2f}% accumulated explained variety."
    )
    return X_transformed, model, scaler, info

#No requiere centrar los datos, por lo que es útil cuando la matriz es dispersa o tiene muchos ceros (p.ej. variables one-hot en KDD).
def run_svd(X, n_components=2, scale=False):
    scaler = StandardScaler(with_mean=False) if scale else None
    X_in = scaler.fit_transform(X) if scaler is not None else X.values
    n_components = min(n_components, X_in.shape[1] - 1) if X_in.shape[1] > 1 else 1
    model = TruncatedSVD(n_components=n_components, random_state=42)
    X_transformed = model.fit_transform(X_in)

    info = {
        "method": "SVD",
        "n_components": n_components,
        "explained_variance_ratio": model.explained_variance_ratio_.tolist(),
        "cumulative_explained_variance": float(np.sum(model.explained_variance_ratio_)),
        "scaled_input": scale,
    }
    logging.info(
        f"SVD: {n_components} componentes -> "
        f"{info['cumulative_explained_variance']*100:.2f}% accumulated explained variety."
    )
    return X_transformed, model, scaler, info

# LDA supervisado: maximiza separabilidad entre clases. El número máximo de componentes es min(n_features, n_classes - 1)
def run_lda(X, y, n_components=2, scale=True):
    scaler = StandardScaler() if scale else None
    X_in = scaler.fit_transform(X) if scaler is not None else X.values
    n_classes = len(np.unique(y))
    max_components = min(X_in.shape[1], n_classes - 1)
    if max_components < 1:
        raise ValueError("LDA requiere al menos 2 clases en el target.")
    n_components = min(n_components, max_components)

    model = LinearDiscriminantAnalysis(n_components=n_components)
    X_transformed = model.fit_transform(X_in, y)

    info = {
        "method": "LDA",
        "n_components": n_components,
        "max_possible_components": max_components,
        "explained_variance_ratio": (
            model.explained_variance_ratio_.tolist()
            if hasattr(model, "explained_variance_ratio_") else None
        ),
        "scaled_input": scale,
    }
    logging.info(f"LDA: {n_components} component(s) (maximum possible: {max_components}).")
    return X_transformed, model, scaler, info

#Que tanta información se pierde al comprimir y luego descomprimir. Útil para decidir cuántos componentes conservar (ver evaluator.py).
def reconstruction_error(model, scaler, X_original):
    X_in = scaler.transform(X_original) if scaler is not None else X_original.values
    X_transformed = model.transform(X_in)
    X_reconstructed = model.inverse_transform(X_transformed)
    mse = float(np.mean((X_in - X_reconstructed) ** 2))
    return mse


def run_incremental_pca_epsilon(
    parquet_path,
    output_file,
    n_components=2,
    batch_size=10000,
    target_col="label"
):
    """
    Ejecuta IncrementalPCA sobre EPSILON procesando los archivos Parquet
    por batches para evitar cargar todo el dataset en RAM.

    parquet_path puede ser:
        - un archivo .parquet
        - una carpeta que contenga múltiples archivos .parquet

    Se hacen dos pasadas:

    1. partial_fit:
       Entrena un único IncrementalPCA usando cada batch.

    2. transform:
       Vuelve a recorrer los mismos batches, los transforma usando
       el modelo PCA final y escribe el resultado directamente a Parquet.

    De esta forma nunca se mantiene todo EPSILON expandido en memoria.
    """

    # ==========================================================
    # Encontrar los archivos Parquet
    # ==========================================================

    if os.path.isdir(parquet_path):
        parquet_files = sorted([
            os.path.join(parquet_path, file)
            for file in os.listdir(parquet_path)
            if file.endswith(".parquet")
        ])

    elif os.path.isfile(parquet_path) and parquet_path.endswith(".parquet"):
        parquet_files = [parquet_path]

    else:
        raise FileNotFoundError(
            f"No se encontró archivo o carpeta Parquet válida: {parquet_path}"
        )

    if not parquet_files:
        raise FileNotFoundError(
            f"No se encontraron archivos .parquet en: {parquet_path}"
        )

    logging.info(
        f"EPSILON: {len(parquet_files)} archivo(s) Parquet encontrados."
    )

    logging.info(
        f"EPSILON: IncrementalPCA con batches de {batch_size} filas."
    )

    # ==========================================================
    # Crear modelo
    # ==========================================================

    model = IncrementalPCA(
        n_components=n_components
    )

    total_rows_fit = 0
    fit_batches = 0

    # ==========================================================
    # PASADA 1
    # ENTRENAMIENTO DEL PCA
    # ==========================================================

    logging.info(
        "EPSILON PCA - Fase 1/2: entrenamiento incremental."
    )

    for parquet_file_path in parquet_files:

        logging.info(
            f"Procesando para fit: {os.path.basename(parquet_file_path)}"
        )

        parquet_file = pq.ParquetFile(
            parquet_file_path
        )

        for batch in parquet_file.iter_batches(
            batch_size=batch_size
        ):

            # Solamente este batch entra a RAM
            df_chunk = batch.to_pandas()

            # Expandir [[val], [val], ...] SOLO para este batch
            df_flat = unpack_epsilon_inputs(
                df_chunk,
                target_col=target_col
            )

            # Obtener únicamente las features
            X_chunk = (
                df_flat
                .drop(
                    columns=[target_col, "inputs"],
                    errors="ignore"
                )
                .select_dtypes(include=["number"])
            )

            if X_chunk.empty:
                logging.warning(
                    "EPSILON: batch sin columnas numéricas. Se omite."
                )

                del df_chunk
                del df_flat
                del X_chunk

                gc.collect()

                continue

            # IncrementalPCA requiere al menos tantas filas
            # como componentes.
            if len(X_chunk) < n_components:

                logging.warning(
                    f"EPSILON: batch con {len(X_chunk)} filas "
                    f"demasiado pequeño para {n_components} componentes."
                )

                del df_chunk
                del df_flat
                del X_chunk

                gc.collect()

                continue

            X_values = X_chunk.to_numpy(
                dtype=np.float32,
                copy=False
            )

            # Aquí está la optimización:
            # el modelo aprende solamente con este batch.
            model.partial_fit(
                X_values
            )

            fit_batches += 1
            total_rows_fit += len(X_values)

            logging.info(
                f"  Fit batch {fit_batches}: "
                f"{len(X_values)} filas | "
                f"acumuladas: {total_rows_fit}"
            )

            # Liberamos referencias antes del siguiente batch
            del X_values
            del X_chunk
            del df_flat
            del df_chunk

            gc.collect()

    if fit_batches == 0:
        raise ValueError(
            "EPSILON: no se encontró ningún batch válido "
            "para entrenar IncrementalPCA."
        )

    logging.info(
        f"EPSILON: entrenamiento terminado con "
        f"{total_rows_fit} filas."
    )

    # ==========================================================
    # PASADA 2
    # TRANSFORMACIÓN Y ESCRITURA
    # ==========================================================

    logging.info(
        "EPSILON PCA - Fase 2/2: transformación por batches."
    )

    output_directory = os.path.dirname(
        output_file
    )

    if output_directory:
        os.makedirs(
            output_directory,
            exist_ok=True
        )

    writer = None

    total_rows_transformed = 0
    transform_batches = 0

    try:

        for parquet_file_path in parquet_files:

            logging.info(
                f"Procesando para transform: "
                f"{os.path.basename(parquet_file_path)}"
            )

            parquet_file = pq.ParquetFile(
                parquet_file_path
            )

            for batch in parquet_file.iter_batches(
                batch_size=batch_size
            ):

                # Solamente este batch entra a RAM
                df_chunk = batch.to_pandas()

                df_flat = unpack_epsilon_inputs(
                    df_chunk,
                    target_col=target_col
                )

                X_chunk = (
                    df_flat
                    .drop(
                        columns=[target_col, "inputs"],
                        errors="ignore"
                    )
                    .select_dtypes(include=["number"])
                )

                if X_chunk.empty:

                    del df_chunk
                    del df_flat
                    del X_chunk

                    gc.collect()

                    continue

                X_values = X_chunk.to_numpy(
                    dtype=np.float32,
                    copy=False
                )

                # Todos los batches utilizan EL MISMO PCA
                # ya completamente entrenado.
                X_transformed = model.transform(
                    X_values
                )

                # Crear únicamente el batch reducido.
                result = pd.DataFrame(
                    X_transformed,
                    columns=[
                        f"PC{i + 1}"
                        for i in range(n_components)
                    ]
                )

                # Conservar target
                if target_col in df_flat.columns:
                    result[target_col] = (
                        df_flat[target_col]
                        .to_numpy()
                    )

                # Convertir batch reducido a Arrow
                table = pa.Table.from_pandas(
                    result,
                    preserve_index=False
                )

                # Crear writer únicamente una vez
                if writer is None:
                    writer = pq.ParquetWriter(
                        output_file,
                        table.schema
                    )

                # Escribir este batch inmediatamente
                writer.write_table(
                    table
                )

                transform_batches += 1
                total_rows_transformed += len(result)

                logging.info(
                    f"  Transform batch {transform_batches}: "
                    f"{len(result)} filas | "
                    f"escritas: {total_rows_transformed}"
                )

                # IMPORTANTE:
                # no hacemos append de X_transformed.
                # Se escribe y se libera.
                del table
                del result
                del X_transformed
                del X_values
                del X_chunk
                del df_flat
                del df_chunk

                gc.collect()

    finally:

        if writer is not None:
            writer.close()

    # ==========================================================
    # Información final
    # ==========================================================

    info = {
        "method": "IncrementalPCA (Batches)",
        "n_components": n_components,
        "batch_size": batch_size,
        "parquet_files": len(parquet_files),
        "rows_fitted": total_rows_fit,
        "rows_transformed": total_rows_transformed,
        "explained_variance_ratio":
            model.explained_variance_ratio_.tolist(),
        "cumulative_explained_variance":
            float(
                np.sum(
                    model.explained_variance_ratio_
                )
            ),
        "scaled_input": False,
        "output_file": output_file
    }

    logging.info(
        f"IncrementalPCA completado: "
        f"{n_components} componentes -> "
        f"{info['cumulative_explained_variance'] * 100:.2f}% "
        f"de varianza explicada acumulada."
    )

    logging.info(
        f"Filas procesadas: {total_rows_transformed}"
    )

    logging.info(
        f"Resultado PCA guardado en: {output_file}"
    )

    return model, None, info