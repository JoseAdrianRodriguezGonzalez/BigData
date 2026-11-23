#Claves estables y verificación de alineación
import hashlib
import pandas as pd


def compute_doc_id(town_id: str, doc_type: str, review_clean: str) -> str:
    # Genera identificador determinista de 16 caracteres hexadecimales (SHA-1)
    # usando el delimitador ASCII unit separator \x1f
    content = f"{town_id}\x1f{doc_type}\x1f{review_clean}"
    return hashlib.sha1(content.encode("utf-8")).hexdigest()[:16]


def generate_doc_ids(df: pd.DataFrame) -> tuple[pd.Series, str]:
    # Genera doc_ids para todas las filas, verifica unicidad estricta y calcula docs_hash
    towns = (
        df["Town"].astype(str) if "Town" in df.columns else df["town_id"].astype(str)
    )
    types = df["Type"].astype(str) if "Type" in df.columns else df["type"].astype(str)
    reviews = df["review_clean"].astype(str)

    doc_ids = [compute_doc_id(t, tp, r) for t, tp, r in zip(towns, types, reviews)]

    series_ids = pd.Series(doc_ids, index=df.index, dtype="string")

    # Verificación de colisiones
    n_unique = series_ids.nunique()
    if n_unique != len(df):
        dups = series_ids[series_ids.duplicated(keep=False)]
        raise ValueError(
            f"Colisión crítica detectada en doc_id: {len(df) - n_unique} colisiones encontradas. "
            f"Ejemplos: {dups.head(10).to_dict()}"
        )

    # docs_hash: SHA-1 de los doc_id concatenados en orden
    docs_hash = hashlib.sha1("".join(doc_ids).encode("utf-8")).hexdigest()

    return series_ids, docs_hash
