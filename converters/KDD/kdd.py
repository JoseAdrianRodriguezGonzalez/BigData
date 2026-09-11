import pandas as pd

col_names = [
    "duration","protocol_type","service","flag","src_bytes","dst_bytes",
    "land","wrong_fragment","urgent","hot","num_failed_logins","logged_in",
    "num_compromised","root_shell","su_attempted","num_root","num_file_creations",
    "num_shells","num_access_files","num_outbound_cmds","is_host_login","is_guest_login",
    "count","srv_count","serror_rate","srv_serror_rate","rerror_rate","srv_rerror_rate",
    "same_srv_rate","diff_srv_rate","srv_diff_host_rate","dst_host_count","dst_host_srv_count",
    "dst_host_same_srv_rate","dst_host_diff_srv_rate","dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate","dst_host_serror_rate","dst_host_srv_serror_rate",
    "dst_host_rerror_rate","dst_host_srv_rerror_rate","label"
]

df = pd.read_csv(
    "data/KDD/kddcup.data.gz",
    names=col_names
)

# Limpiar etiqueta
df["label"] = df["label"].str.strip(".")

# Convertir a clasificación binaria
df["label"] = (df["label"] != "normal").astype(int)

# Guardar
df.to_csv("data/KDD/kdd_complete.csv", index=False)

print("Dataset binario creado.")
print("Total rows:", len(df))
print("\nDistribución:")
print(df["label"].value_counts())
print("\nProporciones:")
print(df["label"].value_counts(normalize=True))
