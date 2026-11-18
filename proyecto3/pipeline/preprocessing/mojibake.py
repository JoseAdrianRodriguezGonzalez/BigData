#Vocabulario de ñ, diagnóstico y estadísticas de mojibake
import re
from collections import Counter
import pandas as pd
import numpy as np
import ftfy

from .config import INVISIBLES

SEMI_PAT = re.compile(r"([a-zA-ZáéíóúÁÉÍÓÚüÜ]+);([a-zA-ZáéíóúÁÉÍÓÚüÜ]+)")
WORD_NN_PAT = re.compile(r"\b[a-zA-ZáéíóúÁÉÍÓÚüÜñÑ]+\b")
UTF8_MOJIBAKE_PAT = re.compile(r"[ÃÂ]")


def build_nn_vocab(df: pd.DataFrame, min_freq: int = 5) -> set[str]:
    # Construye vocabulario de palabras con ñ con frecuencia >= min_freq
    # a partir de textos del corpus que no contengan el patrón de ';' entre letras
    counts = Counter()
    for col in ["Title", "Review"]:
        if col not in df.columns:
            continue
        for text in df[col]:
            if not text or SEMI_PAT.search(text):
                continue
            # Normalizar posible doble codificación previa en palabras con ñ
            fixed_text = ftfy.fix_encoding(text)
            for w in WORD_NN_PAT.findall(fixed_text):
                if "ñ" in w or "Ñ" in w:
                    counts[w.lower()] += 1
    return {w for w, c in counts.items() if c >= min_freq}


def analyze_semicolon_tokens(
    df: pd.DataFrame, vocab_nn: set[str]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    # Analiza todos los tokens con ';' entre letras clasificándolos en reemplazados o no
    token_counts = Counter()
    for col in ["Title", "Review"]:
        if col in df.columns:
            for text in df[col]:
                if text and ";" in text:
                    for m in SEMI_PAT.finditer(text):
                        token_counts[m.group(0)] += 1

    replaced_rows = []
    unreplaced_rows = []

    for token, count in token_counts.most_common():
        m = SEMI_PAT.fullmatch(token)
        if m:
            l, r = m.group(1), m.group(2)
            rep = "Ñ" if (l.isupper() and r.isupper()) else "ñ"
            candidate = f"{l}{rep}{r}"
            if candidate.lower() in vocab_nn:
                replaced_rows.append(
                    {
                        "token": token,
                        "count": count,
                        "replacement": candidate,
                        "in_vocab": True,
                    }
                )
            else:
                unreplaced_rows.append(
                    {
                        "token": token,
                        "count": count,
                        "candidate_rejected": candidate,
                        "reason": "Candidato no presente en vocabulario de ñ (frecuencia < 5)",
                    }
                )

    df_rep = pd.DataFrame(replaced_rows).head(30)
    df_unrep = pd.DataFrame(unreplaced_rows).head(30)
    return df_rep, df_unrep


def diagnose_mojibake(
    df: pd.DataFrame,
    vocab_nn: set[str],
    clean_titles: list[str],
    clean_reviews: list[str],
    title_utf8_flags: list[bool] | None = None,
    review_utf8_flags: list[bool] | None = None,
    title_semi_flags: list[bool] | None = None,
    review_semi_flags: list[bool] | None = None,
) -> tuple[dict, pd.DataFrame]:
    # Diagnóstico detallado antes y después de aplicar correcciones
    results = {}
    diagnostic_samples = []

    field_configs = [
        ("Title", clean_titles, title_utf8_flags, title_semi_flags),
        ("Review", clean_reviews, review_utf8_flags, review_semi_flags),
    ]

    for col, clean_list, u_flags, s_flags in field_configs:
        raw_series = (
            df[col].astype(str) if col in df.columns else pd.Series([""] * len(df))
        )

        # Banderas de clasificación eficientes
        if u_flags is not None:
            is_utf8 = pd.Series(u_flags, index=df.index)
        else:
            is_utf8 = raw_series.apply(
                lambda s: bool(UTF8_MOJIBAKE_PAT.search(s)) or ftfy.fix_encoding(s) != s
            )

        if s_flags is not None:
            is_semi = pd.Series(s_flags, index=df.index)
        else:
            is_semi = raw_series.apply(lambda s: bool(SEMI_PAT.search(s)))

        is_other = raw_series.apply(
            lambda s: "\ufffd" in s or any(c in INVISIBLES for c in s)
        )

        results[col] = {
            "total_rows": len(df),
            "clase_a_utf8_count": int(is_utf8.sum()),
            "clase_b_semicolon_count": int(is_semi.sum()),
            "clase_c_otros_count": int(is_other.sum()),
            "ufffd_count_before": int(raw_series.str.count("\ufffd").sum()),
            "ufffd_count_after": sum(s.count("\ufffd") for s in clean_list),
        }

        # 30 ejemplos aleatorios de cada clase (semilla 42)
        for cat_name, mask in [
            ("a_doble_utf8", is_utf8),
            ("b_patron_punto_coma", is_semi),
            ("c_otros_invisibles", is_other),
        ]:
            matching_indices = df[mask].index
            if len(matching_indices) > 0:
                n_sample = min(30, len(matching_indices))
                rng = np.random.default_rng(42)
                sampled_idx = rng.choice(matching_indices, size=n_sample, replace=False)
                for idx in sampled_idx:
                    raw_val = str(df.loc[idx, col])
                    diagnostic_samples.append(
                        {
                            "field": col,
                            "raw_row": int(df.loc[idx, "raw_row"])
                            if "raw_row" in df.columns
                            else int(idx),
                            "clase": cat_name,
                            "snippet_raw": raw_val[:120],
                        }
                    )

    # Residuos de Ã/Â tras limpiar
    residual_samples = []
    residual_count = 0
    for idx, (t, r) in enumerate(zip(clean_titles, clean_reviews)):
        has_t = bool(UTF8_MOJIBAKE_PAT.search(t))
        has_r = bool(UTF8_MOJIBAKE_PAT.search(r))
        if has_t or has_r:
            residual_count += 1
            if len(residual_samples) < 10:
                residual_samples.append(
                    {
                        "raw_row": int(df.loc[idx, "raw_row"])
                        if "raw_row" in df.columns
                        else idx,
                        "title_clean": t[:100],
                        "review_clean": r[:120],
                    }
                )

    results["residual_mojibake"] = {
        "residual_count": residual_count,
        "residual_samples": residual_samples,
    }

    df_diag = pd.DataFrame(diagnostic_samples)
    return results, df_diag
