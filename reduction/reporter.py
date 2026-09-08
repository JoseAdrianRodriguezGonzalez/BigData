import os
import json
import logging
import pandas as pd
logging.basicConfig(level=logging.INFO, format='%(message)s')


def ensure_output_dir(dataset_path):
    out_dir = os.path.join(dataset_path, "dimred")
    os.makedirs(out_dir, exist_ok=True)
    return out_dir


def _prefixed_name(prefix, base_name):
    return f"{prefix}__{base_name}" if prefix else base_name

#Guardado de reportes y datos transformados en el directorio "dimred" dentro del dataset_path
def save_report(report, dataset_path, method_name, n_components, prefix=None):
    out_dir = ensure_output_dir(dataset_path)
    base_name = f"{method_name.lower()}_{n_components}c.json"
    file_path = os.path.join(out_dir, _prefixed_name(prefix, base_name))
    with open(file_path, "w") as f:
        json.dump(report, f, indent=4, default=str)
    logging.info(f"Report saved to {file_path}")
    return file_path


def save_transformed_data(X_transformed, y, dataset_path, method_name, n_components, target_col="target", prefix=None):
    out_dir = ensure_output_dir(dataset_path)
    base_name = f"{method_name.lower()}_{n_components}c_transformed.parquet"
    file_path = os.path.join(out_dir, _prefixed_name(prefix, base_name))

    cols = [f"component_{i+1}" for i in range(X_transformed.shape[1])]
    df_out = pd.DataFrame(X_transformed, columns=cols)
    df_out[target_col] = pd.Series(y).reset_index(drop=True)

    df_out.to_parquet(file_path, index=False)
    logging.info(f"Transformed data saved to {file_path} ({df_out.shape[0]} rows).")
    return file_path


def scatter_path(dataset_path, method_name, n_components, prefix=None):
    out_dir = ensure_output_dir(dataset_path)
    base_name = f"{method_name.lower()}_{n_components}c_scatter.png"
    return os.path.join(out_dir, _prefixed_name(prefix, base_name))
