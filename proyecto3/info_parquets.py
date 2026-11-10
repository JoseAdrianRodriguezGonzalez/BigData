from pathlib import Path
import pandas as pd

ARTIFACTS = Path("artifacts")

archivos = [
    "data03_destinations.parquet",
    "data03_profile_features.parquet",
    "data03_profile_evidence.parquet",
    "data03_chunks.parquet",
    "town_stats.parquet"
]

for archivo in archivos:
    ruta = ARTIFACTS / archivo

    df = pd.read_parquet(ruta)

    print("\n" + "=" * 70)
    print(f"ARCHIVO: {archivo}")
    print(f"FILAS: {len(df)}")
    print(f"COLUMNAS: {len(df.columns)}")
    print("\nESQUEMA:")
    print(df.dtypes)
    print("\nPRIMEROS REGISTROS:")
    print(df.head(3).to_string(index=False))