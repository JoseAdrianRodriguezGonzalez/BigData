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
    report["target"] = df["target"].value_counts().to_dict() if "target" in df.columns else None
    return report

def audit_epsilon(dataset_path):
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

    files = [f for f in os.listdir(dataset_path) if f.endswith(".parquet")]
    for file in files:
        file_path = os.path.join(dataset_path, file)
        df = pd.read_parquet(file_path)

        num_df = df.select_dtypes(include=[np.number])

        report["nan"][file] = {col: int(val) for col, val in df.isnull().sum().to_dict().items()}
        report["inf"][file] = {col: int(val) for col, val in np.isinf(num_df).sum().to_dict().items()}
        report["min"][file] = {col: float(val) for col, val in num_df.min().to_dict().items()}
        report["max"][file] = {col: float(val) for col, val in num_df.max().to_dict().items()}
        report["mean"][file] = {col: float(val) for col, val in num_df.mean().to_dict().items()}
        report["std"][file] = {col: float(val) for col, val in num_df.std().to_dict().items()}
        report["var"][file] = {col: float(val) for col, val in num_df.var().to_dict().items()}

        if "label" in df.columns:
            report["target"][file] = {str(k): int(v) for k, v in df["label"].value_counts().to_dict().items()}

    return report

def audit_random(df, target_col, expected_size, output_file, original_df):
    report = {
        "sampling_type": "random",
        "output_file": output_file,
        "expected_size": expected_size if expected_size else "N/A",
        "obtained_size": {"rows": int(df.shape[0]), "columns": int(df.shape[1])},
        "sampling_proportion": round(df.shape[0] / expected_size, 3)
    }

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
    if isinstance(df,tuple):
        train_df,test_df=df 
        report["train"] = {
            "num_rows": int(len(train_df)),
            "target_distribution": (
                train_df[target_col]
                .value_counts()
                .to_dict()
            )
        }

        report["test"] = {
            "num_rows": int(len(test_df)),
            "target_distribution": (
                test_df[target_col]
                .value_counts()
                .to_dict()
            )
        }

        report["num_rows_total"] = (
            int(len(train_df) + len(test_df))
        )

        return report
    if isinstance(df, pd.DataFrame):
        if target_col:
            negatives = df[df[target_col] == 0]
            report["num_negatives"] = int(negatives.shape[0])
            report["target_distribution"] = df[target_col].value_counts().to_dict()
            if "score" in df.columns:
                report["score_mean"] = float(df["score"].mean())
                report["score_std"] = float(df["score"].std())
        
        return report
