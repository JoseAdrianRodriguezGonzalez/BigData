import os
import glob
import logging
import numpy as np
import pandas as pd
logging.basicConfig(level=logging.INFO, format='%(message)s')

TARGET_COLUMNS = {
    "KDD": "label",
    "HIGGS": "label",
    "RLCP": "is_match",
    "EPSILON": "label",
}

FALLBACK_COMPLETE_FILE = {
    "KDD": "kdd_complete.csv",
    "HIGGS": "HIGGS.csv.gz",
    "RLCP": "rlcp_complete.csv",
}

#Devuelve una lista ordenada (más reciente primero) de rutas candidatas
def list_available_samples(dataset_path):
    patterns = ["*_cleaned.csv", "*_cleaned.parquet"]
    candidates = []
    for pattern in patterns:
        candidates += glob.glob(os.path.join(dataset_path, "**", pattern), recursive=True)
    candidates.sort(key=os.path.getmtime, reverse=True)
    return candidates

#Carga KDD / HIGGS / RLCP ya limpios y muestreados
def load_tabular_dataset(dataset_name, dataset_path, chosen_file=None):
    if chosen_file is None:
        candidates = list_available_samples(dataset_path)
        if candidates:
            chosen_file = candidates[0]
            logging.info(f"No file specified; using the most recent: {chosen_file}")
        else:
            fallback = FALLBACK_COMPLETE_FILE.get(dataset_name)
            chosen_file = os.path.join(dataset_path, fallback) if fallback else None
            logging.warning(
                f"No samples *_cleaned.csv found in {dataset_path}. "
                f"Using the complete file without sampling: {chosen_file}"
            )

    if not chosen_file or not os.path.exists(chosen_file):
        raise FileNotFoundError(
            f"No valid file found for {dataset_name} in {dataset_path}. "
            f"Verify that the sampling pipeline (pipeline.py, steps 1-3) has been run."
        )

    df = pd.read_csv(chosen_file, encoding="latin1")
    target_col = TARGET_COLUMNS.get(dataset_name)

    if target_col is None or target_col not in df.columns:
        raise ValueError(
            f"The expected target column ('{target_col}') is not in {chosen_file}. "
            f"Available columns: {list(df.columns)}"
        )

    logging.info(f"{dataset_name}: loaded {chosen_file} -> {df.shape[0]} rows, {df.shape[1]} columns.")
    return df, target_col, chosen_file

#Desempaqueta la columna 'inputs' de EPSILON en columnas separadas feature_0..feature_N.
def unpack_epsilon_inputs(df, target_col="label"):
    if "inputs" not in df.columns:
        return df

    logging.info(
        "EPSILON: 'inputs' column found; unpacking into separate feature columns"
    )
    raw_inputs = df["inputs"].tolist()

    #Algunas filas pueden traer 'inputs' nulo o con una longitud así que se descartan explícitamente antes de construir el array.
    lengths = [len(x) if x is not None else 0 for x in raw_inputs]
    from collections import Counter
    expected_len = Counter(lengths).most_common(1)[0][0]
    valid_mask = [l == expected_len for l in lengths]
    n_invalid = len(valid_mask) - sum(valid_mask)
    if n_invalid > 0:
        logging.warning(
            f"EPSILON:  {n_invalid} row(s) with null or null inputs or inputs of"
            f" unexpected length (expected {expected_len}) will be dropped from the dataset."
        )
        df = df[valid_mask].reset_index(drop=True)
        raw_inputs = df["inputs"].tolist()

# np.array(...) fuerza la conversión numérica explícita, algunos valores individuales pueden venir envueltos como arrays/escalares numpy de 1 elemento en vez de floats planos
    def _to_scalar(v):
        return v.item() if hasattr(v, "item") else float(v)

    raw_inputs_flat = [[_to_scalar(v) for v in row] for row in raw_inputs]
    values = np.array(raw_inputs_flat, dtype=np.float64)
    expanded = pd.DataFrame(
        values, index=df.index,
        columns=[f"feature_{i}" for i in range(values.shape[1])]
    )
    keep_cols = [c for c in df.columns if c != "inputs" and c not in expanded.columns]
    df = pd.concat([expanded, df[keep_cols]], axis=1)
    return df

# Carga EPSILON ya limpio y muestreado, desempaquetando la columna 'inputs' en features separadas.
def load_epsilon_dataset(dataset_path, sample_dir=None, max_rows=None):
    search_dirs = []
    if sample_dir:
        search_dirs.append(os.path.join(dataset_path, sample_dir))
    search_dirs += sorted(glob.glob(os.path.join(dataset_path, "sampled_*")), reverse=True)
    search_dirs.append(dataset_path)  # fallback: train*.parquet original / muestras ya planas

    parquet_files = []
    used_dir = None
    for d in search_dirs:
        if not os.path.isdir(d):
            continue
        files = glob.glob(os.path.join(d, "*.parquet"))
        if files:
            parquet_files = files
            used_dir = d
            break

    if not parquet_files:
        raise FileNotFoundError(
            f"parquet files not found for EPSILON under {dataset_path}."
        )

    logging.info(f"EPSILON: loading from {used_dir} - {len(parquet_files)} parquet files found.")

    dfs = []
    rows_loaded = 0
    for f in parquet_files:
        df_chunk = pd.read_parquet(f)
        dfs.append(df_chunk)
        rows_loaded += len(df_chunk)
        if max_rows is not None and rows_loaded >= max_rows:
            break

    df = pd.concat(dfs, ignore_index=True)
    if max_rows is not None and len(df) > max_rows:
        df = df.sample(n=max_rows, random_state=42).reset_index(drop=True)
        logging.info(f"EPSILON: truncated to {max_rows} rows after loading.")

    target_col = TARGET_COLUMNS["EPSILON"]
    if target_col not in df.columns:
        raise ValueError(
            f"Expected target column '{target_col}' not found in EPSILON dataset. "
            f"Available columns: {list(df.columns)}"
        )

    df = unpack_epsilon_inputs(df, target_col=target_col)

    logging.info(f"EPSILON: loaded -> {df.shape[0]} rows, {df.shape[1]} columns.")
    return df, target_col, used_dir

#Separa features numéricas de la columna target. Descarta columnas
def split_features_target(df, target_col):
    y = df[target_col]
    X_numeric = df.drop(columns=[target_col]).select_dtypes(include=["number"])

    id_like = [
        col for col in X_numeric.columns
        if col.lower() == "id" or col.lower().startswith("id_") or col.lower().endswith("_id")
    ]
    X = X_numeric.drop(columns=id_like)

    dropped_non_numeric = set(df.columns) - set(X_numeric.columns) - {target_col}
    if dropped_non_numeric:
        logging.warning(f"Non-numeric columns excluded from dimensionality reduction: {sorted(dropped_non_numeric)}")
    if id_like:
        logging.warning(f"Identifier columns excluded from dimensionality reduction: {sorted(id_like)}")
    return X, y
