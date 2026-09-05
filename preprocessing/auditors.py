import pandas as pd
import numpy as np
import os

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

        # Solo columnas numéricas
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
