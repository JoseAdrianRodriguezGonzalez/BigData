import pandas as pd 
reviews=pd.read_csv("data/Rest-Mex_2025_train.csv")
lugares=reviews["Town"].nunique()
print(f"Pueblos unicos {lugares}")
conteo_pueblos=reviews["Town"].value_counts(dropna=False).rename_axis("Town").reset_index(name="n_reviews")
print(conteo_pueblos.to_string(index=False))
print("\n EStadisticas por pueblos")
print(conteo_pueblos["n_reviews"].describe())
conteos_tipos=reviews.groupby(["Town","Type"],dropna=False).size().unstack(fill_value=0)
print(conteos_tipos)
print("reviews")
longitudes=reviews["Review"].apply(len)
print(longitudes.describe())

