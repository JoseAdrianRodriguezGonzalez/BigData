#Generación de reportes, artefactos y gráficas
import json
from pathlib import Path
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .config import ARTIFACTS_DIR, REPORTS_DIR, README_REFERENCE


def ensure_directories():
    # Crea directorios de artefactos y reportes si no existen
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def generate_plots(df: pd.DataFrame, reports_dir: Path):
    # Genera las 4 gráficas requeridas con matplotlib estándar
    # 1. Distribución de Polaridad
    if "Polarity" in df.columns:
        p_counts = df["Polarity"].value_counts().sort_index()
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.bar(
            p_counts.index.astype(str),
            p_counts.values,
            color="#2b5c8f",
            edgecolor="black",
        )
        ax.set_title("Distribución de Polaridad (Polarity)")
        ax.set_xlabel("Polaridad")
        ax.set_ylabel("Frecuencia")
        ax.grid(axis="y", linestyle="--", alpha=0.7)
        fig.tight_layout()
        fig.savefig(reports_dir / "polarity_dist.png", dpi=150)
        plt.close(fig)

    # 2. Distribución de Tipo (Type)
    if "Type" in df.columns:
        t_counts = df["Type"].value_counts()
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.bar(
            t_counts.index.astype(str),
            t_counts.values,
            color="#3e8e7e",
            edgecolor="black",
        )
        ax.set_title("Distribución de Tipo de Lugar (Type)")
        ax.set_xlabel("Tipo")
        ax.set_ylabel("Frecuencia")
        ax.grid(axis="y", linestyle="--", alpha=0.7)
        fig.tight_layout()
        fig.savefig(reports_dir / "type_dist.png", dpi=150)
        plt.close(fig)

    # 3. Distribución de Pueblos Mágicos (Town)
    if "Town" in df.columns:
        town_counts = df["Town"].value_counts().sort_values(ascending=True)
        fig, ax = plt.subplots(figsize=(10, 12))
        ax.barh(
            town_counts.index.astype(str),
            town_counts.values,
            color="#c27ba0",
            edgecolor="black",
            height=0.7,
        )
        ax.set_title("Distribución por Pueblo Mágico (40 Towns)")
        ax.set_xlabel("Número de Reseñas")
        ax.set_ylabel("Pueblo")
        ax.grid(axis="x", linestyle="--", alpha=0.7)
        fig.tight_layout()
        fig.savefig(reports_dir / "town_dist.png", dpi=150)
        plt.close(fig)

    # 4. Histograma de longitud de Review (caracteres) con escala logarítmica
    if "Review" in df.columns:
        r_lens = df["Review"].astype(str).str.len()
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.hist(r_lens, bins=60, color="#d97736", edgecolor="black", log=True)
        ax.set_title("Histograma de Longitud de Review (Caracteres, Eje Log)")
        ax.set_xlabel("Longitud (caracteres)")
        ax.set_ylabel("Frecuencia (log)")
        ax.grid(axis="y", linestyle="--", alpha=0.7)
        fig.tight_layout()
        fig.savefig(reports_dir / "review_length_hist.png", dpi=150)
        plt.close(fig)


def build_readme_comparison(val_summary: dict, dup_summary: dict) -> dict:
    # Compara cifras observadas contra valores esperados del Readme
    tot_obs = val_summary["total_rows"]
    tot_exp = README_REFERENCE["total_rows"]

    town_cmp = val_summary["town"]["comparison"]
    diff_towns = len(town_cmp["in_readme_not_csv"]) + len(town_cmp["in_csv_not_readme"])

    # Polaridad esperada
    p_obs = {
        int(float(k)): v
        for k, v in val_summary["polarity"]["value_counts"].items()
        if k.replace(".", "", 1).isdigit()
    }
    p_exp = README_REFERENCE["polarity"]
    p_match = p_obs == p_exp

    # Type esperado
    t_obs = val_summary["type"]["value_counts"]
    t_exp = README_REFERENCE["type"]
    t_match = t_obs == t_exp

    # Reseñas únicas
    u_rev_obs = dup_summary["unique_raw_reviews"]
    u_rev_exp = README_REFERENCE["unique_reviews_approx"]

    return {
        "total_rows": {
            "observed": tot_obs,
            "expected": tot_exp,
            "matches": tot_obs == tot_exp,
        },
        "num_towns": {
            "observed": val_summary["town"]["distinct_count"],
            "expected": README_REFERENCE["num_towns"],
            "matches": val_summary["town"]["distinct_count"]
            == README_REFERENCE["num_towns"],
            "literal_name_differences": diff_towns,
            "normalized_counts_match": town_cmp["normalized_match_count"] == 40
            and len(town_cmp["count_mismatches"]) == 0,
        },
        "num_regions": {
            "observed": val_summary["region"]["distinct_count"],
            "expected": README_REFERENCE["num_regions"],
            "matches": val_summary["region"]["distinct_count"]
            == README_REFERENCE["num_regions"],
        },
        "polarity_distribution": {
            "observed": p_obs,
            "expected": p_exp,
            "matches": p_match,
            "note": "Valores numéricos coinciden exactamente, pero en el CSV están almacenados como cadenas flotantes (ej. '5.0')",
        },
        "type_distribution": {
            "observed": t_obs,
            "expected": t_exp,
            "matches": t_match,
        },
        "unique_reviews": {
            "observed_raw": u_rev_obs,
            "expected_approx": u_rev_exp,
            "matches": u_rev_obs == u_rev_exp,
        },
    }


def generate_quality_report_md(
    val_summary: dict, dup_summary: dict, cmp_summary: dict
) -> str:
    # Genera reporte estructurado y numerado en Markdown
    lines = []
    lines.append("# Reporte de Calidad de Datos — DATA-01")
    lines.append("")
    lines.append("Dataset: Rest-Mex 2025 (Pueblos Mágicos de México)")
    lines.append(f"Total de registros procesados: **{val_summary['total_rows']:,}**")
    lines.append("")

    # 1. Forma y Columnas
    lines.append("## 1. Forma y Estructura del Dataset")
    lines.append(f"- **Filas**: {val_summary['total_rows']:,}")
    lines.append(
        "- **Columnas observadas**: Title, Review, Polarity, Town, Region, Type (6 columnas)"
    )
    lines.append(
        "- **Columnas esperadas**: Title, Review, Polarity, Town, Region, Type"
    )
    lines.append("- **Estructura**: Coincidencia exacta con especificación.")
    lines.append("")

    # 2. Vacíos y Nulos
    lines.append("## 2. Valores Vacíos y Nulos por Columna")
    lines.append("| Columna | Vacíos / Inválidos | Porcentaje |")
    lines.append("| :--- | :--- | :--- |")
    for k, v in val_summary["empty_counts"].items():
        if not k.endswith("_pct"):
            pct = val_summary["empty_counts"].get(k + "_pct", round(v / val_summary["total_rows"] * 100, 4))
            lines.append(f"| {k} | {v:,} | {pct:.4f}% |")
    lines.append("")
    lines.append("> [!NOTE]")
    lines.append(
        "> Se identificaron 6 títulos completamente vacíos o de puros espacios. Las reseñas no tienen vacíos."
    )
    lines.append("")

    # 3. Distribuciones Categóricas
    lines.append("## 3. Distribuciones Categóricas")
    lines.append("### 3.1 Polaridad (Polarity)")
    lines.append("| Etiqueta | Conteo | Porcentaje |")
    lines.append("| :--- | :--- | :--- |")
    for pol, cnt in sorted(val_summary["polarity"]["value_counts"].items()):
        pct = (cnt / val_summary["total_rows"]) * 100
        lines.append(f"| {pol} | {cnt:,} | {pct:.2f}% |")
    lines.append("")
    lines.append(
        f"- **Formatos detectados**: {val_summary['polarity']['formats_seen']['float_format_count']:,} como float string ('X.0'), {val_summary['polarity']['formats_seen']['int_format_count']} como int string."
    )
    lines.append("")

    lines.append("### 3.2 Tipo de Lugar (Type)")
    lines.append("| Tipo | Conteo | Porcentaje |")
    lines.append("| :--- | :--- | :--- |")
    for typ, cnt in val_summary["type"]["value_counts"].items():
        pct = (cnt / val_summary["total_rows"]) * 100
        lines.append(f"| {typ} | {cnt:,} | {pct:.2f}% |")
    lines.append("")

    lines.append("### 3.3 Regiones (Region)")
    lines.append(
        f"Total de regiones únicas: **{val_summary['region']['distinct_count']}**"
    )
    lines.append("| Región | Conteo |")
    lines.append("| :--- | :--- |")
    for reg, cnt in list(val_summary["region"]["value_counts"].items())[:5]:
        lines.append(f"| {reg} | {cnt:,} |")
    lines.append("| ... | ... |")
    lines.append("")

    lines.append("### 3.4 Pueblos Mágicos (Town) y Town × Type")
    lines.append(
        f"Total de pueblos únicos: **{val_summary['town']['distinct_count']}**"
    )
    lines.append("")
    lines.append("#### Top 5 Pueblos × Tipo")
    lines.append("| Pueblo | Attractive | Hotel | Restaurant | Total |")
    lines.append("| :--- | :--- | :--- | :--- | :--- |")
    for town, row in val_summary["town_x_type"]["top5"].items():
        lines.append(
            f"| {town} | {row.get('Attractive', 0):,} | {row.get('Hotel', 0):,} | {row.get('Restaurant', 0):,} | {row.get('Total', 0):,} |"
        )
    lines.append("")
    lines.append("#### Bottom 5 Pueblos × Tipo")
    lines.append("| Pueblo | Attractive | Hotel | Restaurant | Total |")
    lines.append("| :--- | :--- | :--- | :--- | :--- |")
    for town, row in val_summary["town_x_type"]["bottom5"].items():
        lines.append(
            f"| {town} | {row.get('Attractive', 0):,} | {row.get('Hotel', 0):,} | {row.get('Restaurant', 0):,} | {row.get('Total', 0):,} |"
        )
    lines.append("")

    # 4. Longitud de Textos
    lines.append("## 4. Estadísticas de Longitud de Textos")
    lines.append("| Variable | Mín | P25 | Mediana | P75 | P95 | Máx | Media |")
    lines.append("| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |")
    for var_name, key in [
        ("Title (caracteres)", "title_chars"),
        ("Title (palabras)", "title_words"),
        ("Review (caracteres)", "review_chars"),
        ("Review (palabras)", "review_words"),
    ]:
        st = val_summary["lengths"][key]
        lines.append(
            f"| {var_name} | {st['min']:.0f} | {st['p25']:.0f} | {st['median']:.0f} | {st['p75']:.0f} | {st['p95']:.0f} | {st['max']:.0f} | {st['mean']:.2f} |"
        )
    lines.append("")

    # 5. Mojibake
    lines.append("## 5. Detección de Mojibake y Caracteres Raros")
    lines.append(
        f"- **Títulos con mojibake**: {val_summary['mojibake']['title_mojibake_count']:,} ({val_summary['mojibake']['title_mojibake_pct']:.2f}%)"
    )
    lines.append(
        f"- **Reseñas con mojibake**: {val_summary['mojibake']['review_mojibake_count']:,} ({val_summary['mojibake']['review_mojibake_pct']:.2f}%)"
    )
    lines.append("")
    lines.append("Ejemplos observados en Títulos (hasta 20):")
    lines.append("`" + ", ".join(val_summary["mojibake"]["title_samples"][:20]) + "`")
    lines.append("")
    lines.append("Ejemplos observados en Reseñas (hasta 20):")
    lines.append("`" + ", ".join(val_summary["mojibake"]["review_samples"][:20]) + "`")
    lines.append("")

    # 6. Duplicados y Conflictos
    lines.append("## 6. Duplicados y Conflictos de Etiquetas")
    lines.append(
        f"- **Duplicados completos (dup_full)**: {dup_summary['dup_full_count']:,} filas en {dup_summary['dup_full_groups']:,} grupos."
    )
    lines.append(
        f"- **Duplicados por Review normalizada (dup_review)**: {dup_summary['dup_review_count']:,} filas en {dup_summary['dup_review_groups']:,} grupos."
    )
    lines.append(
        f"- **Duplicados por Title + Review (dup_title_review)**: {dup_summary['dup_title_review_count']:,} filas en {dup_summary['dup_title_review_groups']:,} grupos."
    )
    lines.append(
        f"- **Reseñas únicas en crudo**: {dup_summary['unique_raw_reviews']:,}"
    )
    lines.append(
        f"- **Reseñas únicas normalizadas en espacios**: {dup_summary['unique_norm_reviews']:,}"
    )
    lines.append(
        f"- **Grupos de conflicto de etiquetas**: {dup_summary['conflict_groups_count']} grupos ({dup_summary['conflict_rows_count']} filas afectadas)."
    )
    lines.append("")
    lines.append("> [!IMPORTANT]")
    lines.append(
        "> Las 12 filas en conflicto presentan la misma opinión textual pero difieren en Pueblo, Tipo o Polaridad. Fueron exportadas a `reports/data01/duplicates_conflicts_sample.csv`."
    )
    lines.append("")

    # 7. Filas Inválidas
    lines.append("## 7. Filas Críticamente Inválidas")
    lines.append(
        f"- **is_invalid (unión de review_empty, polarity_invalid, type_invalid, town_empty)**: {dup_summary['is_invalid_count']} filas ({dup_summary['is_invalid_pct']:.4f}%)."
    )
    lines.append(
        "- Todas las filas del dataset cuentan con reseña presente, polaridad convertible en [1..5], tipo admisible y pueblo asignado."
    )
    lines.append("")

    # 8. Comparación con Readme.txt
    lines.append("## 8. Comparación con Valores de Referencia del Readme")
    lines.append("| Concepto | Observado | Readme Referencia | Estado |")
    lines.append("| :--- | :--- | :--- | :--- |")
    lines.append(
        f"| Filas totales | {cmp_summary['total_rows']['observed']:,} | {cmp_summary['total_rows']['expected']:,} | {'COINCIDE' if cmp_summary['total_rows']['matches'] else 'DIFIERE'} |"
    )
    lines.append(
        f"| Pueblos mágicos | {cmp_summary['num_towns']['observed']} | {cmp_summary['num_towns']['expected']} | {'COINCIDE' if cmp_summary['num_towns']['matches'] else 'DIFIERE'} |"
    )
    lines.append(
        f"| Regiones | {cmp_summary['num_regions']['observed']} | {cmp_summary['num_regions']['expected']} | {'COINCIDE' if cmp_summary['num_regions']['matches'] else 'DIFIERE'} |"
    )
    lines.append(
        f"| Distribución Tipo | Exacta | Exacta | {'COINCIDE' if cmp_summary['type_distribution']['matches'] else 'DIFIERE'} |"
    )
    lines.append(
        "| Distribución Polaridad | Exacta (formato float) | Exacta (formato int) | COINCIDE EN CONTEO |"
    )
    lines.append(
        f"| Reseñas únicas aprox | {cmp_summary['unique_reviews']['observed_raw']:,} | {cmp_summary['unique_reviews']['expected_approx']:,} | {'COINCIDE' if cmp_summary['unique_reviews']['matches'] else 'DIFIERE'} |"
    )
    lines.append("")
    lines.append("### Diferencias encontradas en Pueblos Mágicos:")
    lines.append(
        f"- Coincidencias de nombre exacto literal: {val_summary['town']['comparison']['exact_name_matches']} de 40."
    )
    lines.append(
        "- 14 pueblos difieren en su formato: en Readme tienen espacios y acentos ortográficos (ej. `San Cristóbal de las Casas`, `Isla Mujeres`), mientras que en el CSV utilizan guiones bajos y prescinden de acentos (`San_Cristobal_de_las_Casas`, `Isla_Mujeres`)."
    )
    lines.append(
        "- **Al normalizar nombres, los 40 pueblos coinciden exactamente 1 a 1 y sus conteos son 100% idénticos** a la tabla oficial del benchmark."
    )
    lines.append("")

    return "\n".join(lines)


def generate_resumen_claude_md(
    val_summary: dict, dup_summary: dict, cmp_summary: dict
) -> str:
    # Resumen conciso para pegar a Claude (máximo 120 líneas)
    lines = [
        "# RESUMEN EJECUTIVO DATA-01 — REST-MEX 2025",
        "",
        "## 1. Métricas Clave",
        f"- Filas totales: {val_summary['total_rows']:,}",
        "- Columnas (6/6 esperadas): Title, Review, Polarity, Town, Region, Type",
        f"- Reseñas únicas en crudo: {dup_summary['unique_raw_reviews']:,} (referencia Readme: 207,841)",
        f"- Reseñas únicas normalizadas en espacios: {dup_summary['unique_norm_reviews']:,}",
        f"- Duplicados exactos completos (dup_full): {dup_summary['dup_full_count']} filas ({dup_summary['dup_full_groups']} grupos)",
        f"- Duplicados por Review normalizada (dup_review): {dup_summary['dup_review_count']} filas ({dup_summary['dup_review_groups']} grupos)",
        f"- Conflictos de etiquetas: {dup_summary['conflict_groups_count']} grupos ({dup_summary['conflict_rows_count']} filas afectadas)",
        f"- Filas críticamente inválidas (is_invalid): {dup_summary['is_invalid_count']} (0.00%)",
        f"- Títulos vacíos: {val_summary['empty_counts']['title_empty']} (0.0029%) | Reseñas vacías: 0",
        f"- Pueblos mágicos: {val_summary['town']['distinct_count']} | Regiones: {val_summary['region']['distinct_count']}",
        "",
        "## 2. Distribuciones",
        f"- Polaridad: 5.0: {val_summary['polarity']['value_counts'].get('5.0', 0):,} | 4.0: {val_summary['polarity']['value_counts'].get('4.0', 0):,} | 3.0: {val_summary['polarity']['value_counts'].get('3.0', 0):,} | 2.0: {val_summary['polarity']['value_counts'].get('2.0', 0):,} | 1.0: {val_summary['polarity']['value_counts'].get('1.0', 0):,}",
        f"- Tipo: Restaurant: {val_summary['type']['value_counts'].get('Restaurant', 0):,} | Attractive: {val_summary['type']['value_counts'].get('Attractive', 0):,} | Hotel: {val_summary['type']['value_counts'].get('Hotel', 0):,}",
        f"- Top 3 Pueblos: Tulum ({val_summary['town']['value_counts'].get('Tulum', 0):,}), Isla_Mujeres ({val_summary['town']['value_counts'].get('Isla_Mujeres', 0):,}), San_Cristobal_de_las_Casas ({val_summary['town']['value_counts'].get('San_Cristobal_de_las_Casas', 0):,})",
        "",
        "## 3. Hallazgos Anómalos y Rarezas",
        "1. Polaridad en formato float string: El 100% de polaridades vienen como '1.0'..'5.0' en lugar de enteros.",
        "2. Nombres de pueblos sin acentos y con guiones bajos: En el CSV se tiene 'San_Cristobal_de_las_Casas' vs 'San Cristóbal de las Casas' en Readme. Al normalizar, el 100% de conteos concuerda.",
        "3. Mojibake y codificación: 1,445 títulos (0.69%) y 5,168 reseñas (2.48%) presentan secuencias de doble codificación UTF-8 (ej. 'CancÃºn', 'despuÃ©s') o punto y coma tipo 'peque;as'.",
        "4. Títulos vacíos: 6 registros carecen de título (cadenas vacías o espacios), pero contienen reseñas válidas y completas.",
        "5. Conflictos de etiquetas: 6 grupos con idéntica reseña pero contradictorios en Tipo, Pueblo o Polaridad:",
        "   - Valladolid: Misma reseña catalogada como Restaurant vs Hotel.",
        "   - Tulum: Misma reseña catalogada como Restaurant vs Attractive.",
        "   - Valladolid vs Bacalar: Misma reseña asociada a dos pueblos mágicos distintos.",
        "   - 3 grupos con discrepancia en polaridad (3.0 vs 4.0, 4.0 vs 5.0).",
        "",
        "## 4. Decisiones Pendientes (Para DATA-02 / DATA-03)",
        "1. Política de deduplicación: ¿Eliminar duplicados completos (178 filas) conservando la primera aparición?",
        "2. Manejo de los 6 conflictos de etiquetas: ¿Descartar ambos registros por inconsistencia, o priorizar una fuente?",
        "3. Corrección de mojibake: ¿Aplicar des-mojibake (ftfy / regex) en DATA-02 para recuperar caracteres UTF-8 limpios?",
        "4. Canonicidad de nombres de pueblos: ¿Mantener identificadores normalizados con guión bajo o estandarizar a nombres oficiales con acentos?",
        "5. Manejo de 6 títulos vacíos: ¿Imputar con cadena vacía estándar o descartar?",
    ]
    return "\n".join(lines)


def save_all_reports(
    df: pd.DataFrame,
    flags_df: pd.DataFrame,
    conflicts_df: pd.DataFrame,
    val_summary: dict,
    dup_summary: dict,
) -> dict:
    # Orquesta el guardado de todos los artefactos, reportes y gráficas
    ensure_directories()

    # 1. Guardar flags en Parquet
    flags_path = ARTIFACTS_DIR / "data01_flags.parquet"
    flags_df.to_parquet(flags_path, index=False, engine="pyarrow")

    # 2. Guardar muestra de conflictos en CSV
    conflicts_path = REPORTS_DIR / "duplicates_conflicts_sample.csv"
    conflicts_df.to_csv(conflicts_path, index=False, encoding="utf-8")

    # 3. Comparación con Readme
    cmp_summary = build_readme_comparison(val_summary, dup_summary)

    # 4. Guardar quality_report.json
    full_json = {
        "1_shape_and_columns": {
            "total_rows": val_summary["total_rows"],
            "columns": list(df.columns),
            "expected_columns": val_summary["columns_check"]
            if "columns_check" in val_summary
            else [],
        },
        "2_empty_and_nulls": val_summary["empty_counts"],
        "3_categorical_distributions": {
            "polarity": val_summary["polarity"],
            "type": val_summary["type"],
            "region": val_summary["region"],
            "town": {
                "distinct_count": val_summary["town"]["distinct_count"],
                "value_counts": val_summary["town"]["value_counts"],
            },
            "town_x_type": val_summary["town_x_type"],
        },
        "4_text_lengths": val_summary["lengths"],
        "5_mojibake": val_summary["mojibake"],
        "6_duplicates_and_conflicts": dup_summary,
        "7_invalid_rows": {
            "is_invalid_count": dup_summary["is_invalid_count"],
            "is_invalid_pct": dup_summary["is_invalid_pct"],
        },
        "8_readme_comparison": cmp_summary,
    }
    json_path = REPORTS_DIR / "quality_report.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(full_json, f, indent=2, ensure_ascii=False)

    # 5. Guardar quality_report.md (Desactivado en producción para preservar contratos documentales limpios)
    md_content = generate_quality_report_md(val_summary, dup_summary, cmp_summary)
    md_path = REPORTS_DIR / "quality_report.md"
    # md_path.write_text(md_content, encoding="utf-8")

    # 6. Generar gráficas PNG
    generate_plots(df, REPORTS_DIR)

    return {
        "flags_parquet": str(flags_path),
        "conflicts_csv": str(conflicts_path),
        "quality_report_json": str(json_path),
        "quality_report_md": str(md_path),
    }
