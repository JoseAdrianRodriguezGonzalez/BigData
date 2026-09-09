import pandas as pd
import logging
import glob
import os
import pyarrow.parquet as pq 

logging.basicConfig(level=logging.INFO)


def explore_parquet(base_path, prefix="train", target_col=None):
    files = glob.glob(os.path.join(base_path, f"{prefix}*.parquet"))
    if not files:
        print(f"No Parquet files found in {base_path} with prefix '{prefix}'.")
        return

    total_rows = 0
    missing_counts = {}
    dtypes_info = {}

    print(f"\n📊 Exploration of Parquet files in {base_path} with prefix '{prefix}':")
    print("-" * 50)

    for file in files:
        print(f"Processing: {os.path.basename(file)}")
        parquet_file = pq.ParquetFile(file)
        total_rows += parquet_file.metadata.num_rows

        for batch in parquet_file.iter_batches(batch_size=100000):
            df = batch.to_pandas()
            na_counts = df.isna().sum()

            for col, count in na_counts.items():
                if col not in dtypes_info:
                    dtypes_info[col] = str(df[col].dtype)
                missing_counts[col] = missing_counts.get(col, 0) + int(count)

            del df

    print(f"\nTotal rows across all files: {total_rows}")
    print("\nData types by column:")
    for col, dtype in dtypes_info.items():
        print(f"- {col}: {dtype}")

    print("\nMissing values by column:")
    for col, count in missing_counts.items():
        print(f"- {col}: {count}")

    print("-" * 50)
    print("Exploration completed.\n")



def explore_csv(csv_path, column_names=None):
    if not os.path.exists(csv_path):
        print(f"The file {csv_path} does not exist.")
        return
    
    # Read CSV
    try:
        if column_names is not None:
            # Usado para HIGGS: el archivo original no trae fila de encabezado.
            df = pd.read_csv(csv_path, encoding="latin1", header=None, names=column_names)
        else:
            df = pd.read_csv(csv_path, encoding="latin1")
    except Exception as e:
        print(f"Error reading the CSV: {e}")
        return
    
    print(f"\n📊 Exploration of: {csv_path}")
    print("-" * 50)
    
    # Dimensions
    print(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}")
    
    # Data types
    print("\nData types by column:")
    print(df.dtypes)
    
    # Missing values
    print("\nMissing values by column:")
    print(df.isna().sum())
    
    # Check for date columns and standardize them
    for col in df.columns:
        if "fecha" in col.lower() or "date" in col.lower():
            try:
                df[col] = pd.to_datetime(df[col], errors="coerce")
                if df[col].isna().sum() == 0:
                    print(f"\nColumn {col} is standardized as a date.")
                else:
                    print(f"\nColumn {col} has inconsistent date formats.")
            except Exception:
                print(f"\nCould not convert {col} to a date.")
    print("-" * 50)
    print("Exploration completed.\n")

# Example of use:
# explore_csv("data/HIGGS/HIGGS.csv")

# base_path = "data/EPSILON"
# explore_parquet(base_path, prefix="train")
