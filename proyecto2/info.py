import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os
df = pd.read_csv("Rest-Mex_2025_train.csv")

#No.registros
print("No. registros: ", len(df))

#Variables
print("\nNo. variables:", len(df.columns))
print("Variables:")
print(list(df.columns))

#Tipos de datos
print("\nTipo de datos: ", df.dtypes)

#Valores faltantes
print("\n¿Hay valores nulos?: ",df.isnull().values.any())
if df.isnull().values.any() == True:
    nulos = df[df.isnull().any(axis=1)]
    print("Cantidad: ", df.isnull().sum().sum())
    faltantes = df.isnull().sum()
    porcentaje = (faltantes / len(df) * 100).round(3)
    print("\nValores faltantes (cantidad y %):")
    print(pd.DataFrame({"cantidad": faltantes, "%": porcentaje}))
    print("\nDetalle de los valores nulos por fila:")
    for indice, fila in nulos.iterrows():
        val = fila[fila.isnull()].index.tolist()
        print(f"\nFila: {indice}")
        print(fila.to_string())
else:
    print("No hay valores nulos\n")

#Valores únicos
print("\nValores únicos:")
for columna in df.columns:
    unicos = df[columna].dropna().unique()
    print(f"\nColumna: {columna}")
    print(f"No.Valores únicos: {len(unicos)}")
    print("Valores únicos:")
    print(unicos)

#Singletons
print("\nValores que aparecen una sola vez:")
for columna in df.columns:
    conteos = df[columna].dropna().value_counts()
    singletons = conteos[conteos == 1]
    print(f"\nColumna: {columna}")
    print(f"Singletons: {len(singletons)}")
    if len(singletons) > 0:
        print("Valores:")
        print(list(singletons.index[:20]))

#Duplicados
print("\nDuplicados:")

#Filas totalmente duplicadas, agrupadas mostrando los indices de cada grupo
dup_mask = df.duplicated(keep=False)
print("Filas totalmente duplicadas:", df.duplicated().sum())
if dup_mask.sum() > 0:
    grupos_indices = (
        df[dup_mask]
        .groupby(list(df.columns))
        .apply(lambda g: list(g.index), include_groups=False)
        .tolist()
    )
    print(f"Grupos de filas duplicadas ({len(grupos_indices)}):")
    print(grupos_indices)
else:
    print("No hay filas totalmente duplicadas")

#Valores repetidos por columna
print("\nValores repetidos por columna:")
UMBRAL_CARDINALIDAD = 0.1  #% de valores distintos sobre el total de filas
for columna in df.columns:
    proporcion_unicos = df[columna].nunique() / len(df)
    if proporcion_unicos > UMBRAL_CARDINALIDAD:
        repetidos = df[columna].duplicated().sum()
        print(f"Columna: {columna} - {repetidos} valores repetidos ({repetidos / len(df) * 100:.2f}%)")
    else:
        print(f"Columna: {columna} - omitida (columna categórica con pocas clases, "
              f"{df[columna].nunique()} valores distintos)")

#Posibles problemas de encoding
print("\nPosibles problemas de encoding:")
mojibake_patron = r"\S*[ÃÂ]\S*|\S*;[a-z]\S*"
for columna in df.columns:
    texto = df[columna].dropna().astype(str)
    matches = texto.str.findall(mojibake_patron)
    ocurrencias = [m for lista in matches for m in lista]
    sospechosos = matches.str.len() > 0
    print(f"\nColumna: {columna} - {sospechosos.sum()} filas con caracteres raros ({sospechosos.mean()*100:.2f}%)")
    if ocurrencias:
        palabras_unicas = sorted(set(ocurrencias))
        print(f"Ocurrencias totales: {len(ocurrencias)}, palabras distintas: {len(palabras_unicas)}")
        print(f"Ejemplos (primeras 20): {palabras_unicas[:20]}")

#Longitud de texto
print("\nLongitud de texto (caracteres):")
for columna in df.columns:
    longitudes = df[columna].dropna().astype(str).str.len()
    print(f"Columna: {columna} - min: {longitudes.min()}, max: {longitudes.max()}, "
          f"media: {longitudes.mean():.1f}, mediana: {longitudes.median()}")

#Gráficas/Tablas
CARPETA_SALIDA = "info_data"
os.makedirs(CARPETA_SALIDA, exist_ok=True)

#Tabla resumen
filas_resumen = []
for columna in df.columns:
    serie = df[columna]
    n_faltantes = serie.isnull().sum()
    n_unicos = serie.nunique()
    proporcion_unicos = n_unicos / len(df)

    texto = serie.dropna().astype(str)
    matches = texto.str.findall(mojibake_patron)
    n_sospechosos = (matches.str.len() > 0).sum()

    if proporcion_unicos > UMBRAL_CARDINALIDAD:
        n_repetidos = serie.duplicated().sum()
    else:
        n_repetidos = None

    indices_faltantes = df[serie.isnull()].index.tolist()

    filas_resumen.append({
        "Variable": columna,
        "Tipo de dato": str(serie.dtype),
        "Valores faltantes": n_faltantes,
        "% faltantes": round(n_faltantes / len(df) * 100, 3),
        "Índices con valores faltantes": " | ".join(map(str, indices_faltantes)) if indices_faltantes else "",
        "Valores únicos": n_unicos,
        "Valores repetidos": n_repetidos,
        "% filas con encoding sospechoso": round(n_sospechosos / len(df) * 100, 2),
    })
tabla_resumen = pd.DataFrame(filas_resumen)
tabla_resumen.to_csv(f"{CARPETA_SALIDA}/tabla_resumen_general.csv", index=False)

#Tabla duplicados
filas_dup = []
if dup_mask.sum() > 0:
    grupos = (
        df[dup_mask]
        .groupby(list(df.columns), dropna=False)
        .apply(lambda g: list(g.index), include_groups=False)
    )
    for valores_columnas, indices in grupos.items():
        fila = {"Filas duplicadas": " | ".join(map(str, indices))}
        fila.update(dict(zip(df.columns, valores_columnas)))
        filas_dup.append(fila)

tabla_duplicados = pd.DataFrame(filas_dup, columns=["Filas duplicadas"] + list(df.columns))
tabla_duplicados.to_csv(f"{CARPETA_SALIDA}/tabla_duplicados.csv", index=False)

#Graficas
plt.figure(figsize=(8, 5))
plt.bar(tabla_resumen["Variable"], tabla_resumen["Valores únicos"], color="#4C72B0")
plt.yscale("log")
plt.ylabel("Valores únicos (escala log)")
plt.title("Cardinalidad por columna")
plt.xticks(rotation=30, ha="right")
plt.tight_layout()
plt.savefig(f"{CARPETA_SALIDA}/grafica_valores_unicos.png", dpi=150)
plt.close()


plt.figure(figsize=(8, 5))
plt.bar(tabla_resumen["Variable"], tabla_resumen["% faltantes"], color="#DD8452")
plt.ylabel("% de valores faltantes")
plt.title("Valores faltantes por columna")
plt.xticks(rotation=30, ha="right")
plt.tight_layout()
plt.savefig(f"{CARPETA_SALIDA}/grafica_valores_faltantes.png", dpi=150)
plt.close()


plt.figure(figsize=(8, 5))
plt.bar(tabla_resumen["Variable"], tabla_resumen["% filas con encoding sospechoso"], color="#C44E52")
plt.ylabel("% de filas sospechosas")
plt.title("Posibles problemas de encoding por columna")
plt.xticks(rotation=30, ha="right")
plt.tight_layout()
plt.savefig(f"{CARPETA_SALIDA}/grafica_encoding_sospechoso.png", dpi=150)
plt.close()


for columna, color in [("Title", "#55A868"), ("Review", "#8172B2")]:
    longitudes = df[columna].dropna().astype(str).str.len()
    plt.figure(figsize=(8, 5))
    plt.hist(longitudes, bins=50, color=color)
    plt.xlabel("Longitud (caracteres)")
    plt.ylabel("Número de filas")
    plt.title(f"Distribución de longitud de texto — {columna}")
    plt.tight_layout()
    plt.savefig(f"{CARPETA_SALIDA}/grafica_longitud_{columna.lower()}.png", dpi=150)
    plt.close()


for columna in df.columns:
    proporcion_unicos = df[columna].nunique() / len(df)
    if proporcion_unicos <= UMBRAL_CARDINALIDAD:
        conteos = df[columna].value_counts().sort_values(ascending=False)
        plt.figure(figsize=(max(6, len(conteos) * 0.35), 5))
        plt.bar(conteos.index.astype(str), conteos.values, color="#4C72B0")
        plt.ylabel("Número de filas")
        plt.title(f"Distribución de valores — {columna}")
        plt.xticks(rotation=60, ha="right")
        plt.tight_layout()
        plt.savefig(f"{CARPETA_SALIDA}/grafica_distribucion_{columna.lower()}.png", dpi=150)
        plt.close()
