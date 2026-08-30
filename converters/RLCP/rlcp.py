import pandas as pd

paths = [f"data/RLCP/donation/block_{i}.csv" for i in range(1, 11)]

df = pd.concat([pd.read_csv(path) for path in paths], ignore_index=True)
df.to_csv("data/RLCP/donation/rlcp_complete.csv", index=False)

print("Data concatenated and saved to rlcp_complete.csv. Total rows:", len(df))