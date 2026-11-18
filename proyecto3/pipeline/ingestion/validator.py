#Validación de tipos, vacíos, dominio y mojibake
import re
import unicodedata
from pathlib import Path
import pandas as pd
import numpy as np

from pipeline.preprocessing.documents.town_map import OFFICIAL_TOWN_REGIONS
from .config import (
    DATA_DIR,
    EXPECTED_COLUMNS,
    VALID_TYPES,
    VALID_POLARITY,
    MOJIBAKE_RE,
)

# Tabla oficial del benchmark Rest-Mex 2025 para fallback o contraste
OFFICIAL_README_TOWNS = {
    "Tulum": 45345,
    "Isla Mujeres": 29826,
    "San Cristóbal de las Casas": 13060,
    "Valladolid": 11637,
    "Bacalar": 10822,
    "Palenque": 9512,
    "Sayulita": 7337,
    "Valle de Bravo": 5959,
    "Teotihuacan": 5810,
    "Loreto": 5525,
    "Todos Santos": 4600,
    "Pátzcuaro": 4454,
    "Taxco": 4201,
    "Tlaquepaque": 4041,
    "Ajijic": 3752,
    "Tequisquiapan": 3627,
    "Metepec": 3532,
    "Tepoztlán": 3445,
    "Cholula": 2790,
    "Tequila": 2650,
    "Orizaba": 2521,
    "Izamal": 2041,
    "Creel": 1786,
    "Ixtapan de la Sal": 1696,
    "Zacatlán": 1602,
    "Huasca de Ocampo": 1509,
    "Mazunte": 1466,
    "Xilitla": 1458,
    "Atlixco": 1444,
    "Malinalco": 1429,
    "Bernal": 1252,
    "Tepotzotlán": 1013,
    "Cuetzalan": 996,
    "Chiapa de Corzo": 960,
    "Parras": 953,
    "Dolores Hidalgo": 909,
    "Coatepec": 818,
    "Cuatro Ciénegas": 788,
    "Real de Catorce": 760,
    "Tapalpa": 725,
}


def parse_readme_towns(readme_path: Path | None = None) -> tuple[dict[str, int], str]:
    # Lee tabla Top 40 Selected Towns de Readme.txt o usa referencia oficial
    target = readme_path or (DATA_DIR / "Readme.txt")
    source_label = str(target)
    text = None
    if target.exists():
        text = target.read_text(encoding="utf-8", errors="replace")
    else:
        # Intenta variantes de mayúsculas/minúsculas en data/
        for candidate in ["README.txt", "readme.txt"]:
            alt = DATA_DIR / candidate
            if alt.exists():
                text = alt.read_text(encoding="utf-8", errors="replace")
                source_label = str(alt)
                break

    if text is None:
        return OFFICIAL_README_TOWNS.copy(), "referencia_oficial_benchmark"

    pattern = re.compile(r"^\s*\d+\.\s+(.+?)\s+([\d,]+)\s*$", re.MULTILINE)
    parsed = {}
    for m in pattern.finditer(text):
        town_name = m.group(1).strip()
        count = int(m.group(2).replace(",", ""))
        parsed[town_name] = count

    if len(parsed) >= 40:
        return parsed, source_label
    return OFFICIAL_README_TOWNS.copy(), "referencia_oficial_benchmark"


def _normalize_town_name(name: str) -> str:
    # Remueve acentos, guiones bajos, espacios y convierte a minúsculas
    norm = (
        unicodedata.normalize("NFKD", str(name))
        .encode("ASCII", "ignore")
        .decode("utf-8")
    )
    return norm.replace("_", "").replace(" ", "").lower()


def _extract_mojibake_samples(
    series: pd.Series, mask: pd.Series, pattern: re.Pattern, max_samples: int = 20
) -> list[str]:
    # Extrae tokens únicos que coinciden con el patrón de mojibake
    samples = []
    seen = set()
    for text in series[mask]:
        matches = pattern.findall(str(text))
        for m in matches:
            clean = m.strip(".,;:()[]\"'«»¡!¿?`*")
            if clean and clean not in seen:
                seen.add(clean)
                samples.append(clean)
                if len(samples) >= max_samples:
                    return samples
    return samples


def _calculate_length_stats(
    series: pd.Series, count_words: bool = False
) -> dict[str, float]:
    # Calcula estadísticos de distribución de longitud
    if count_words:
        lengths = series.apply(lambda s: len(str(s).split()) if s else 0)
    else:
        lengths = series.str.len()

    if len(lengths) == 0:
        return {k: 0.0 for k in ["min", "p25", "median", "p75", "p95", "max", "mean"]}

    return {
        "min": float(lengths.min()),
        "p25": float(lengths.quantile(0.25)),
        "median": float(lengths.median()),
        "p75": float(lengths.quantile(0.75)),
        "p95": float(lengths.quantile(0.95)),
        "max": float(lengths.max()),
        "mean": round(float(lengths.mean()), 2),
    }


def validate_data(
    df: pd.DataFrame, readme_path: Path | None = None
) -> tuple[pd.DataFrame, dict]:
    # Validación pura: genera flags booleanos y métricas de calidad
    total_rows = len(df)
    flags = pd.DataFrame({"raw_row": df["raw_row"].astype(np.int64)})

    # 1. Banderas de vacíos (cadena vacía o solo espacios)
    for col in EXPECTED_COLUMNS:
        if col in df.columns:
            empty_mask = df[col].astype(str).str.strip() == ""
        else:
            empty_mask = pd.Series(True, index=df.index)
        if col == "Title":
            flags["title_empty"] = empty_mask
        elif col == "Review":
            flags["review_empty"] = empty_mask
        elif col == "Town":
            flags["town_empty"] = empty_mask
        elif col == "Region":
            flags["region_empty"] = empty_mask

    # 2. Polarity: convertible a entero y en {1,2,3,4,5}
    if "Polarity" in df.columns:
        p_raw = df["Polarity"].astype(str).str.strip()
        p_num = pd.to_numeric(p_raw, errors="coerce")
        # Es válido si es numérico, entero exacto y está en {1,2,3,4,5}
        p_valid = p_num.notna() & (p_num % 1 == 0) & p_num.isin(VALID_POLARITY)
        flags["polarity_invalid"] = ~p_valid

        # Registrar formatos observados
        has_dot = p_raw.str.contains(r"\.", regex=True) & p_valid
        no_dot = (~p_raw.str.contains(r"\.", regex=True)) & p_valid
        polarity_formats = {
            "float_format_count": int(has_dot.sum()),
            "int_format_count": int(no_dot.sum()),
            "invalid_count": int((~p_valid).sum()),
        }
        polarity_val_counts = {
            str(k): int(v) for k, v in df["Polarity"].value_counts().items()
        }
    else:
        flags["polarity_invalid"] = pd.Series(True, index=df.index)
        polarity_formats = {
            "float_format_count": 0,
            "int_format_count": 0,
            "invalid_count": total_rows,
        }
        polarity_val_counts = {}

    # 3. Type: Hotel, Restaurant, Attractive
    if "Type" in df.columns:
        type_raw = df["Type"].astype(str).str.strip()
        type_valid = type_raw.isin(VALID_TYPES)
        flags["type_invalid"] = ~type_valid
        type_val_counts = {str(k): int(v) for k, v in df["Type"].value_counts().items()}
        unexpected_types = [t for t in type_val_counts if t not in VALID_TYPES]
    else:
        flags["type_invalid"] = pd.Series(True, index=df.index)
        type_val_counts = {}
        unexpected_types = []

    # 4. Town y comparación con Readme.txt
    town_val_counts = (
        {str(k): int(v) for k, v in df["Town"].value_counts().items()}
        if "Town" in df.columns
        else {}
    )
    readme_towns, readme_source = parse_readme_towns(readme_path)

    # Comparar nombres exactos vs normalizados
    csv_towns_set = set(town_val_counts.keys())
    readme_towns_set = set(readme_towns.keys())
    exact_matches = csv_towns_set & readme_towns_set
    in_readme_not_csv = sorted(list(readme_towns_set - csv_towns_set))
    in_csv_not_readme = sorted(list(csv_towns_set - readme_towns_set))

    # Mapeo normalizado para verificar correspondencia 1 a 1 de conteos
    norm_csv_map = {_normalize_town_name(t): (t, c) for t, c in town_val_counts.items()}
    norm_readme_map = {_normalize_town_name(t): (t, c) for t, c in readme_towns.items()}
    count_mismatches = []
    matched_pairs = []
    for norm_k, (r_name, r_cnt) in norm_readme_map.items():
        if norm_k in norm_csv_map:
            c_name, c_cnt = norm_csv_map[norm_k]
            matched_pairs.append(
                {
                    "readme_name": r_name,
                    "csv_name": c_name,
                    "readme_count": r_cnt,
                    "csv_count": c_cnt,
                    "count_match": r_cnt == c_cnt,
                }
            )
            if r_cnt != c_cnt:
                count_mismatches.append({"town": r_name, "readme": r_cnt, "csv": c_cnt})

    town_comparison = {
        "readme_source": readme_source,
        "readme_towns_count": len(readme_towns),
        "csv_towns_count": len(town_val_counts),
        "exact_name_matches": len(exact_matches),
        "in_readme_not_csv": in_readme_not_csv,
        "in_csv_not_readme": in_csv_not_readme,
        "normalized_match_count": len(matched_pairs),
        "count_mismatches": count_mismatches,
    }

    # 5. Validación geográfica exhaustiva: town_unknown, region_unknown, town_region_mismatch
    valid_town_ids = set(OFFICIAL_TOWN_REGIONS.keys())
    valid_region_names = set(OFFICIAL_TOWN_REGIONS.values())

    if "Town" in df.columns:
        town_s = df["Town"].astype(str).str.strip()
        flags["town_unknown"] = (~town_s.isin(valid_town_ids)) & (~flags["town_empty"])
    else:
        flags["town_unknown"] = pd.Series(True, index=df.index)

    if "Region" in df.columns:
        reg_s = df["Region"].astype(str).str.strip()
        flags["region_unknown"] = (~reg_s.isin(valid_region_names)) & (~flags["region_empty"])
    else:
        flags["region_unknown"] = pd.Series(True, index=df.index)

    if "Town" in df.columns and "Region" in df.columns:
        expected_regs = df["Town"].astype(str).str.strip().map(OFFICIAL_TOWN_REGIONS)
        actual_regs = df["Region"].astype(str).str.strip()
        flags["town_region_mismatch"] = (
            expected_regs.notna() & (actual_regs != expected_regs)
        )
    else:
        flags["town_region_mismatch"] = pd.Series(False, index=df.index)

    region_val_counts = (
        {str(k): int(v) for k, v in df["Region"].value_counts().items()}
        if "Region" in df.columns
        else {}
    )

    # 6. Town x Type cross-tabulation (Top 5 y Bottom 5)
    if "Town" in df.columns and "Type" in df.columns:
        ct = pd.crosstab(df["Town"], df["Type"])
        ct["Total"] = ct.sum(axis=1)
        ct = ct.sort_values(by="Total", ascending=False)
        top5_crosstab = ct.head(5).to_dict(orient="index")
        bottom5_crosstab = ct.tail(5).to_dict(orient="index")
    else:
        top5_crosstab, bottom5_crosstab = {}, {}

    # 7. Mojibake
    mojibake_pat = re.compile(MOJIBAKE_RE)
    if "Title" in df.columns:
        flags["title_mojibake"] = (
            df["Title"].astype(str).str.contains(MOJIBAKE_RE, regex=True, na=False)
        )
        title_mojibake_samples = _extract_mojibake_samples(
            df["Title"], flags["title_mojibake"], mojibake_pat, 20
        )
    else:
        flags["title_mojibake"] = pd.Series(False, index=df.index)
        title_mojibake_samples = []

    if "Review" in df.columns:
        flags["review_mojibake"] = (
            df["Review"].astype(str).str.contains(MOJIBAKE_RE, regex=True, na=False)
        )
        review_mojibake_samples = _extract_mojibake_samples(
            df["Review"], flags["review_mojibake"], mojibake_pat, 20
        )
    else:
        flags["review_mojibake"] = pd.Series(False, index=df.index)
        review_mojibake_samples = []

    # 8. Estadísticas de longitud (Title y Review)
    lengths_summary = {
        "title_chars": _calculate_length_stats(df["Title"])
        if "Title" in df.columns
        else {},
        "title_words": _calculate_length_stats(df["Title"], count_words=True)
        if "Title" in df.columns
        else {},
        "review_chars": _calculate_length_stats(df["Review"])
        if "Review" in df.columns
        else {},
        "review_words": _calculate_length_stats(df["Review"], count_words=True)
        if "Review" in df.columns
        else {},
    }

    # Resumen estructurado
    summary = {
        "total_rows": total_rows,
        "empty_counts": {
            "title_empty": int(flags["title_empty"].sum()),
            "title_empty_pct": round(float(flags["title_empty"].mean() * 100), 4),
            "review_empty": int(flags["review_empty"].sum()),
            "review_empty_pct": round(float(flags["review_empty"].mean() * 100), 4),
            "polarity_invalid": int(flags["polarity_invalid"].sum()),
            "polarity_invalid_pct": round(
                float(flags["polarity_invalid"].mean() * 100), 4
            ),
            "type_invalid": int(flags["type_invalid"].sum()),
            "type_invalid_pct": round(float(flags["type_invalid"].mean() * 100), 4),
            "town_empty": int(flags["town_empty"].sum()),
            "town_empty_pct": round(float(flags["town_empty"].mean() * 100), 4),
            "region_empty": int(flags["region_empty"].sum()),
            "region_empty_pct": round(float(flags["region_empty"].mean() * 100), 4),
            "town_unknown": int(flags["town_unknown"].sum()),
            "town_unknown_pct": round(float(flags["town_unknown"].mean() * 100), 4),
            "region_unknown": int(flags["region_unknown"].sum()),
            "region_unknown_pct": round(float(flags["region_unknown"].mean() * 100), 4),
            "town_region_mismatch": int(flags["town_region_mismatch"].sum()),
            "town_region_mismatch_pct": round(float(flags["town_region_mismatch"].mean() * 100), 4),
        },
        "polarity": {
            "formats_seen": polarity_formats,
            "value_counts": polarity_val_counts,
        },
        "type": {
            "value_counts": type_val_counts,
            "unexpected_values": unexpected_types,
        },
        "town": {
            "distinct_count": len(town_val_counts),
            "value_counts": town_val_counts,
            "comparison": town_comparison,
        },
        "region": {
            "distinct_count": len(region_val_counts),
            "value_counts": region_val_counts,
        },
        "town_x_type": {
            "top5": top5_crosstab,
            "bottom5": bottom5_crosstab,
        },
        "mojibake": {
            "title_mojibake_count": int(flags["title_mojibake"].sum()),
            "title_mojibake_pct": round(float(flags["title_mojibake"].mean() * 100), 4),
            "title_samples": title_mojibake_samples,
            "review_mojibake_count": int(flags["review_mojibake"].sum()),
            "review_mojibake_pct": round(
                float(flags["review_mojibake"].mean() * 100), 4
            ),
            "review_samples": review_mojibake_samples,
        },
        "lengths": lengths_summary,
    }

    return flags, summary
