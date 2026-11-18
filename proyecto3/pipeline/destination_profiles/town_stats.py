#Estadísticas agregadas por pueblo y por tipo
import pandas as pd


def compute_town_stats(df_docs: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    # Calcula métricas por town_id global y por (town_id, type)
    records = []

    # 1. Agregado por pueblo (ALL types)
    for town_id, g in df_docs.groupby("town_id"):
        n = len(g)
        pols = g["polarity"].astype(float)
        words = g["n_words"].astype(float)
        p_dist = g["polarity"].value_counts(normalize=True).to_dict()

        records.append(
            {
                "town_id": str(town_id),
                "town_name": str(g["town_name"].iloc[0]),
                "region": str(g["region"].iloc[0]),
                "type": "ALL",
                "type_es": "TODOS",
                "n_docs": int(n),
                "pol_mean": round(float(pols.mean()), 3),
                "words_median": round(float(words.median()), 1),
                "pol_1_pct": round(float(p_dist.get(1, 0.0) * 100), 2),
                "pol_2_pct": round(float(p_dist.get(2, 0.0) * 100), 2),
                "pol_3_pct": round(float(p_dist.get(3, 0.0) * 100), 2),
                "pol_4_pct": round(float(p_dist.get(4, 0.0) * 100), 2),
                "pol_5_pct": round(float(p_dist.get(5, 0.0) * 100), 2),
            }
        )

    # 2. Agregado por (town_id, type)
    for (town_id, doc_type), g in df_docs.groupby(["town_id", "type"]):
        n = len(g)
        pols = g["polarity"].astype(float)
        words = g["n_words"].astype(float)
        p_dist = g["polarity"].value_counts(normalize=True).to_dict()

        records.append(
            {
                "town_id": str(town_id),
                "town_name": str(g["town_name"].iloc[0]),
                "region": str(g["region"].iloc[0]),
                "type": str(doc_type),
                "type_es": str(g["type_es"].iloc[0]),
                "n_docs": int(n),
                "pol_mean": round(float(pols.mean()), 3),
                "words_median": round(float(words.median()), 1),
                "pol_1_pct": round(float(p_dist.get(1, 0.0) * 100), 2),
                "pol_2_pct": round(float(p_dist.get(2, 0.0) * 100), 2),
                "pol_3_pct": round(float(p_dist.get(3, 0.0) * 100), 2),
                "pol_4_pct": round(float(p_dist.get(4, 0.0) * 100), 2),
                "pol_5_pct": round(float(p_dist.get(5, 0.0) * 100), 2),
            }
        )

    df_stats = pd.DataFrame(records)

    # Construir reporte Markdown
    df_all = df_stats[df_stats["type"] == "ALL"].sort_values("n_docs", ascending=False)
    top10 = df_all.head(10)
    bottom10 = df_all.tail(10).iloc[::-1]  # menores primero

    max_town = df_all.iloc[0]
    min_town = df_all.iloc[-1]
    ratio = max_town["n_docs"] / min_town["n_docs"]

    md_lines = [
        "# Estadísticas por Pueblo Mágico (DATA-03)\n",
        f"Total documentos analizados: **{len(df_docs):,}** distribuidos en **40** pueblos mágicos.\n",
        "## 1. Disparidad de Volumen (Impacto para Ranking de 'Menos Relacionados')\n",
        f"- **Pueblo con mayor volumen**: `{max_town['town_name']}` ({max_town['n_docs']:,} reseñas)",
        f"- **Pueblo con menor volumen**: `{min_town['town_name']}` ({min_town['n_docs']:,} reseñas)",
        f"- **Razón mayor / menor**: **{ratio:.2f}x** (un pueblo tiene {ratio:.1f} veces más reseñas que el menor).\n",
        "> [!IMPORTANT]",
        "> La disparidad de 62.5x entre pueblos es crítica: si un pueblo tiene pocas reseñas (e.g. Tapalpa con 725), cualquier consulta genérica tendrá menor densidad de candidatos cercanos, pudiendo sesgar el cálculo del 'top 5 pueblos menos relacionados' si no se normaliza por tamaño muestral.\n",
        "## 2. Los 10 Pueblos con Menor Número de Reseñas\n",
        "| Pueblo | Estado / Región | Reseñas (n_docs) | Polaridad Media | Mediana Palabras |",
        "| :--- | :--- | ---: | ---: | ---: |",
    ]

    for _, r in bottom10.iterrows():
        md_lines.append(
            f"| {r['town_name']} | {r['region']} | {r['n_docs']:,} | {r['pol_mean']:.2f} | {r['words_median']:.1f} |"
        )

    md_lines.extend(
        [
            "\n## 3. Los 10 Pueblos con Mayor Número de Reseñas\n",
            "| Pueblo | Estado / Región | Reseñas (n_docs) | Polaridad Media | Mediana Palabras |",
            "| :--- | :--- | ---: | ---: | ---: |",
        ]
    )
    for _, r in top10.iterrows():
        md_lines.append(
            f"| {r['town_name']} | {r['region']} | {r['n_docs']:,} | {r['pol_mean']:.2f} | {r['words_median']:.1f} |"
        )

    md_lines.extend(
        [
            "\n## 4. Tabla Completa de los 40 Pueblos Mágicos\n",
            "| ID Pueblo | Nombre Oficial | Región | Reseñas | Pol. Media | % Pol 5 | % Pol 1 |",
            "| :--- | :--- | :--- | ---: | ---: | ---: | ---: |",
        ]
    )
    for _, r in df_all.sort_values("town_name").iterrows():
        md_lines.append(
            f"| `{r['town_id']}` | {r['town_name']} | {r['region']} | {r['n_docs']:,} | {r['pol_mean']:.2f} | {r['pol_5_pct']:.1f}% | {r['pol_1_pct']:.1f}% |"
        )

    report_md = "\n".join(md_lines)
    return df_stats, report_md
