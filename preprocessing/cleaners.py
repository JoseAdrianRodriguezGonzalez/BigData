import pandas as pd


def preprocess_csv(df):
    try:
        str_cols = df.select_dtypes(include=['object']).columns
        for col in str_cols:
            df[col] = df[col].astype(str).str.strip().str.lower()

        print("Preprocessing completed successfully.")
        return df

    except Exception as e:
        print(f"Error processing DataFrame: {e}")
        return None