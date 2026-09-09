import os
import numpy as np
import pandas as pd
from scipy.stats import entropy

def audit_kdd(df):
    report = {}
    report["schema"] = list(df.columns)
    report["missing"] = {col: int(val) for col, val in df.isnull().sum().to_dict().items()}
    report["duplicates"] = int(df.duplicated().sum())
    report["categorical_consistency"] = {
        col: df[col].unique().tolist() for col in df.select_dtypes(include="object")
    }
    report["target"] = df["label"].value_counts().to_dict() if "label" in df.columns else None
    return report

def audit_higgs(df):
    report = {}
    report["nan"] = {col: int(val) for col, val in df.isnull().sum().to_dict().items()}
    report["inf"] = {col: int(val) for col, val in np.isinf(df.select_dtypes(include=[np.number])).sum().to_dict().items()}
    report["ranges"] = df.describe().applymap(lambda x: float(x)).to_dict()
    report["target"] = df["label"].value_counts().to_dict() if "label" in df.columns else None
    return report

def audit_rlcp(df):
    report = {}
    report["strings"] = {col: df[col].unique().tolist() for col in df.select_dtypes(include="object")}
    report["dates"] = {
        col: str(pd.to_datetime(df[col], errors="coerce").min()) 
        for col in df.select_dtypes(include="object") if "date" in col.lower()
    }
    report["missing"] = {col: int(val) for col, val in df.isnull().sum().to_dict().items()}
    report["categories"] = {col: int(df[col].nunique()) for col in df.select_dtypes(include="object")}
    report["target"] = df["is_match"].value_counts().to_dict() if "is_match" in df.columns else None
    return report
import pyarrow as pa 
import pyarrow.compute as pc 
import pyarrow.parquet as pq
def audit_epsilon(dataset_path, batch_size=100_000):

    report = {
        "nan": {},
        "inf": {},
        "min": {},
        "max": {},
        "mean": {},
        "std": {},
        "var": {},
        "target": {}
    }

    files = [
        f for f in os.listdir(dataset_path)
        if f.endswith(".parquet")
    ]

    if not files:
        raise ValueError(
            f"No Parquet files found in {dataset_path}"
        )

    for file in files:

        file_path = os.path.join(dataset_path, file)

        print(f"Auditing {file}...")

        parquet_file = pq.ParquetFile(file_path)

        
        count = 0
        sum_x = None
        sum_x2 = None
        min_x = None
        max_x = None
        nan_count = None
        inf_count = None
        valid_count = None
        target_counts = {}
        n_features=None
        # Leer por batches
    
        for batch in parquet_file.iter_batches(batch_size=batch_size,columns=["inputs", "label"]):

            labels = batch.column(batch.schema.get_field_index("label")).to_numpy()
            unique, counts = np.unique(labels,return_counts=True)

            for label, c in zip(unique, counts):
                label = int(label)
                target_counts[label] = (target_counts.get(label, 0) + int(c))
            # Inputs
            inputs = batch.column(batch.schema.get_field_index("inputs"))
            flat = pc.list_flatten(inputs)
            flat = pc.list_flatten(flat)

            X = flat.to_numpy(zero_copy_only=False).astype(np.float32,copy=False)
            X = X.reshape(len(batch),-1)

            # Inicialización
        
            if sum_x is None:
                n_features = X.shape[1]
                sum_x = np.zeros(n_features,dtype=np.float64)

                sum_x2 = np.zeros(n_features,dtype=np.float64)

                min_x = np.full(n_features,np.inf,dtype=np.float32)

                max_x = np.full(n_features,-np.inf,dtype=np.float32)

                nan_count = np.zeros(n_features,dtype=np.int64)

                inf_count = np.zeros(n_features,dtype=np.int64)

                valid_count = np.zeros(n_features,dtype=np.int64)
            # NaN / Inf
            nan_mask = np.isnan(X)
            inf_mask = np.isinf(X)
            nan_count += nan_mask.sum(axis=0)
            inf_count += inf_mask.sum(axis=0)
            # Valores realmente utilizables
            finite_mask = np.isfinite(X)
            valid_count += finite_mask.sum(axis=0)
            # Estadísticas 
            # Sustituimos valores no finitos por 0
            # para las sumas.
            X_valid = np.where(finite_mask,X,0.0)

            sum_x += X_valid.sum(axis=0,dtype=np.float64)
            sum_x2 += np.square(X_valid,dtype=np.float64).sum(axis=0,dtype=np.float64)

            # Min / Max
            batch_min = np.min(np.where(finite_mask,X,np.inf),axis=0)
            batch_max = np.max(np.where(finite_mask,X,-np.inf),axis=0)
            min_x = np.minimum(min_x,batch_min)
            max_x = np.maximum(max_x,batch_max)
            count += len(X)
        # Estadísticas finale
        mean_x = np.divide(sum_x,valid_count,
            out=np.full_like(sum_x,np.nan),where=valid_count > 0)

        var_x = np.divide(
            sum_x2,valid_count,
            out=np.full_like(sum_x2,np.nan),
            where=valid_count > 0
        ) - mean_x ** 2
        # Errores numéricos pequeños
        var_x = np.maximum(var_x,0)
        std_x = np.sqrt(var_x)
        # Guardar reporte
        report["nan"][file] = {str(i): int(v) for i, v in enumerate(nan_count)}
        report["inf"][file] = {str(i): int(v) for i, v in enumerate(inf_count)}
        report["min"][file] = {str(i): float(v) for i, v in enumerate(min_x)}
        report["max"][file] = { str(i): float(v) for i, v in enumerate(max_x)}
        report["mean"][file] = {str(i): float(v) for i, v in enumerate(mean_x)}
        report["std"][file] = {str(i): float(v)  for i, v in enumerate(std_x)}
        report["var"][file] = {str(i): float(v) for i, v in enumerate(var_x)}

        report["target"][file] = {str(k): int(v) for k, v in target_counts.items()}
        print(f"  Rows: {count:,} | " f"Features: {n_features}")

    return report
from scipy.stats import entropy
def audit_random(df, target_col, expected_size, output_file, original_df):
    report = {
        "sampling_type": "random",
        "output_file": output_file,
        "expected_size": expected_size if expected_size else "N/A",
        "obtained_size": {"rows": int(df.shape[0]), "columns": int(df.shape[1])},
        
    }
    if isinstance(expected_size, str):
        report["sampling_proportion"] = (
            "Se espera representatividad estadística similar al dataset original."
        )
        return report
    else:
        report["sampling_proportion"] = round(
            df.shape[0] / expected_size,
            3
        )
    sample_dist = df[target_col].value_counts(normalize=True).to_dict()
    report["target_distribution"] = sample_dist

    original_dist = original_df[target_col].value_counts(normalize=True).to_dict()

    all_classes = set(original_dist.keys()).union(set(sample_dist.keys()))
    p = np.array([original_dist.get(c, 0) for c in all_classes])
    q = np.array([sample_dist.get(c, 0) for c in all_classes])

    kl_div = float(entropy(p, q))
    report["KL_divergence"] = kl_div

    return report

def audit_balanced(df, target_col, output_file):
    report = {
        "sampling_type": "balanced",
        "output_file": output_file,
        "rows_total": int(df.shape[0])
    }
    if target_col:
        counts = df[target_col].value_counts().to_dict()
        report["num_classes"] = len(counts)
        report["samples_per_class"] = counts
        report["balanced_check"] = all(val == list(counts.values())[0] for val in counts.values())
        expected_classes = {0, 1}
        actual_classes = set(counts.keys())
        report["target_integrity"] = (expected_classes == actual_classes) and all(val > 0 for val in counts.values())
    
    return report

def audit_pattern(df, target_col, pattern, output_file):
    report = {
        "sampling_type": "pattern",
        "output_file": output_file
    }
    if pattern:
        try:
            subset = df.query(pattern)
            report["pattern_defined"] = pattern
            report["pattern_match"] = int(subset.shape[0])
            report["pattern_non_match"] = int(df.shape[0] - subset.shape[0])
            report["pattern_percentage"] = round(subset.shape[0] / df.shape[0] * 100, 2)
        except Exception as e:
            report["pattern_error"] = str(e)
    
    return report

def audit_hard_negative(df, target_col, model_info, output_file):
    report = {
        "sampling_type": "hard_negative",
        "output_file": output_file
    }
    if model_info:
        report["model_used"] = model_info.get("name", "N/A")
        report["model_version"] = model_info.get("version", "N/A")
        report["difficulty_criteria"] = model_info.get("criteria", "N/A")
    if target_col:
        negatives = df[df[target_col] == 0]
        report["num_negatives"] = int(negatives.shape[0])
        report["target_distribution"] = df[target_col].value_counts().to_dict()
        if "score" in df.columns:
            report["score_mean"] = float(df["score"].mean())
            report["score_std"] = float(df["score"].std())
    
    return report
