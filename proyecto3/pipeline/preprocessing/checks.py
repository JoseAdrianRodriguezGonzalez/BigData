#Verificaciones de invarianza y control de calidad
import re
import numpy as np

NEGATION_RE = re.compile(r"\b(no|nunca|sin|tampoco|ni|nada)\b", re.IGNORECASE)
ACCENT_RE = re.compile(r"[áéíóúÁÉÍÓÚüÜñÑ]")
WS_RE = re.compile(r"\s")
SEMI_SUSP_RE = re.compile(r"([a-zA-ZáéíóúÁÉÍÓÚüÜ]+);([a-zA-ZáéíóúÁÉÍÓÚüÜ]+)")
MOJIBAKE_SUSP_RE = re.compile(r"[ÃÂ]")


def run_invariance_checks(
    raw_reviews: list[str] | None = None,
    clean_reviews: list[str] | None = None,
    fixed_utf8_flags: list[bool] | None = None,
    fixed_semi_flags: list[bool] | None = None,
    *,
    raw_titles: list[str] | None = None,
    clean_titles: list[str] | None = None,
    title_utf8_fixed: list[bool] | None = None,
    review_utf8_fixed: list[bool] | None = None,
    title_semicolon_fixed: list[bool] | None = None,
    review_semicolon_fixed: list[bool] | None = None,
) -> dict:
    if raw_reviews is None:
        raw_reviews = []
    if clean_reviews is None:
        clean_reviews = []

    # 0. Verificación estricta de longitudes de registros
    n_reviews = len(raw_reviews)
    if len(clean_reviews) != n_reviews:
        raise ValueError(
            f"Discrepancia en longitud de reseñas: raw={n_reviews}, clean={len(clean_reviews)}"
        )

    if raw_titles is not None or clean_titles is not None:
        if raw_titles is None or clean_titles is None:
            raise ValueError("raw_titles y clean_titles deben proporcionarse conjuntamente")
        if len(raw_titles) != n_reviews or len(clean_titles) != n_reviews:
            raise ValueError(
                f"Discrepancia en longitud de títulos respecto a reseñas: "
                f"raw_titles={len(raw_titles)}, clean_titles={len(clean_titles)}, reviews={n_reviews}"
            )

    if fixed_utf8_flags is None:
        if title_utf8_fixed is not None and review_utf8_fixed is not None:
            fixed_utf8_flags = [bool(t or r) for t, r in zip(title_utf8_fixed, review_utf8_fixed)]
        elif review_utf8_fixed is not None:
            fixed_utf8_flags = [bool(r) for r in review_utf8_fixed]
        else:
            fixed_utf8_flags = [False] * n_reviews

    if fixed_semi_flags is None:
        if title_semicolon_fixed is not None and review_semicolon_fixed is not None:
            fixed_semi_flags = [bool(t or r) for t, r in zip(title_semicolon_fixed, review_semicolon_fixed)]
        elif review_semicolon_fixed is not None:
            fixed_semi_flags = [bool(r) for r in review_semicolon_fixed]
        else:
            fixed_semi_flags = [False] * n_reviews

    if len(fixed_utf8_flags) != n_reviews or len(fixed_semi_flags) != n_reviews:
        raise ValueError("Longitud de banderas fixed_utf8 o fixed_semi no coincide con volumen de reseñas")

    # 1. Conteo y preservación estricta de negaciones en reseñas (por documento y global)
    tot_neg_clean = 0
    tot_neg_raw = 0
    tot_neg_raw_boundary_fixed = 0

    for idx, (r, c) in enumerate(zip(raw_reviews, clean_reviews)):
        r_norm = r.replace("â€¦", "…").replace("\u00e2\u0080\u00a6", "…")
        neg_r = len(NEGATION_RE.findall(r_norm))
        neg_c = len(NEGATION_RE.findall(c))
        if neg_c < neg_r:
            raise AssertionError(
                f"Falla de invarianza en documento {idx}: las negaciones disminuyeron en reseña de {neg_r} a {neg_c}"
            )
        tot_neg_clean += neg_c
        tot_neg_raw += len(NEGATION_RE.findall(r))
        tot_neg_raw_boundary_fixed += neg_r

    if tot_neg_clean < tot_neg_raw:
        raise AssertionError(
            f"Falla de invarianza global: las negaciones disminuyeron de {tot_neg_raw} a {tot_neg_clean}"
        )
    if tot_neg_clean != tot_neg_raw_boundary_fixed:
        raise AssertionError(
            f"Falla de invarianza: discrepancia no explicada en negaciones ({tot_neg_clean} vs {tot_neg_raw_boundary_fixed})"
        )

    # 2. Total de letras acentuadas y de ñ en reseñas (no debe disminuir)
    tot_accents_raw = sum(len(ACCENT_RE.findall(r)) for r in raw_reviews)
    tot_accents_clean = sum(len(ACCENT_RE.findall(c)) for c in clean_reviews)
    if tot_accents_clean < tot_accents_raw:
        raise AssertionError(
            f"Falla de invarianza: las letras acentuadas disminuyeron de {tot_accents_raw} a {tot_accents_clean}"
        )

    # 2b. Validación exhaustiva sobre títulos (si se proporcionan)
    tot_title_neg_raw = 0
    tot_title_neg_clean = 0
    tot_title_accents_raw = 0
    tot_title_accents_clean = 0
    non_mojibake_title_max_loss = 0.0
    title_losses = []

    if raw_titles is not None and clean_titles is not None:
        t_utf_list = title_utf8_fixed if title_utf8_fixed is not None else [False] * n_reviews
        t_semi_list = title_semicolon_fixed if title_semicolon_fixed is not None else [False] * n_reviews

        for idx, (tr, tc, t_utf, t_semi) in enumerate(zip(raw_titles, clean_titles, t_utf_list, t_semi_list)):
            tr_norm = tr.replace("â€¦", "…").replace("\u00e2\u0080\u00a6", "…")
            neg_tr = len(NEGATION_RE.findall(tr_norm))
            neg_tc = len(NEGATION_RE.findall(tc))
            if neg_tc < neg_tr:
                raise AssertionError(
                    f"Falla de invarianza en título {idx}: las negaciones disminuyeron en título de {neg_tr} a {neg_tc}"
                )
            tot_title_neg_raw += len(NEGATION_RE.findall(tr))
            tot_title_neg_clean += neg_tc

            # Pérdida de longitud en título (salvo espacios y títulos vacíos)
            len_tr = len(WS_RE.sub("", tr))
            len_tc = len(WS_RE.sub("", tc))
            if len_tr > 0:
                t_loss_pct = (len_tr - len_tc) / len_tr * 100.0
                title_losses.append({
                    "idx": idx,
                    "loss_pct": t_loss_pct,
                    "len_raw_no_ws": len_tr,
                    "len_clean_no_ws": len_tc,
                    "chars_lost": len_tr - len_tc,
                    "has_mojibake_repair": bool(t_utf or t_semi),
                })
                if not (t_utf or t_semi):
                    non_mojibake_title_max_loss = max(non_mojibake_title_max_loss, t_loss_pct)

        if tot_title_neg_clean < tot_title_neg_raw:
            raise AssertionError(
                f"Falla de invarianza en títulos: negaciones disminuyeron de {tot_title_neg_raw} a {tot_title_neg_clean}"
            )
        tot_title_accents_raw = sum(len(ACCENT_RE.findall(t)) for t in raw_titles)
        tot_title_accents_clean = sum(len(ACCENT_RE.findall(t)) for t in clean_titles)
        if tot_title_accents_clean < tot_title_accents_raw:
            raise AssertionError(
                f"Falla de invarianza en títulos: acentos disminuyeron de {tot_title_accents_raw} a {tot_title_accents_clean}"
            )
        if non_mojibake_title_max_loss > 2.0:
            raise AssertionError(
                f"Falla de invarianza: título sin mojibake perdió {non_mojibake_title_max_loss:.2f}% de longitud"
            )

    # 3. Pérdida de longitud en caracteres en reseñas (salvo espacios)
    losses = []
    non_mojibake_max_loss = 0.0

    for idx, (r, c, f_utf, f_semi) in enumerate(
        zip(raw_reviews, clean_reviews, fixed_utf8_flags, fixed_semi_flags)
    ):
        len_r = len(WS_RE.sub("", r))
        len_c = len(WS_RE.sub("", c))
        if len_r > 0:
            loss_pct = (len_r - len_c) / len_r * 100.0
            losses.append(
                {
                    "idx": idx,
                    "loss_pct": loss_pct,
                    "len_raw_no_ws": len_r,
                    "len_clean_no_ws": len_c,
                    "chars_lost": len_r - len_c,
                    "has_mojibake_repair": bool(f_utf or f_semi),
                    "raw_snippet": r[:80],
                    "clean_snippet": c[:80],
                }
            )
            if not (f_utf or f_semi):
                non_mojibake_max_loss = max(non_mojibake_max_loss, loss_pct)

    # Las reseñas sin reparación de mojibake no deben perder > 2% bajo ninguna circunstancia
    if non_mojibake_max_loss > 2.0:
        raise AssertionError(
            f"Falla de invarianza: reseña sin mojibake perdió {non_mojibake_max_loss:.2f}% de longitud"
        )

    losses.sort(key=lambda x: x["loss_pct"], reverse=True)
    top10_losses = losses[:10]

    # 4. Métricas de diagnóstico que distinguen sospechosos de efectivamente modificados y reparados
    t_suspicious = sum(1 for t in raw_titles if (MOJIBAKE_SUSP_RE.search(t) or SEMI_SUSP_RE.search(t))) if raw_titles else 0
    t_modified = sum(1 for tr, tc in zip(raw_titles, clean_titles) if tr != tc) if raw_titles else 0
    r_suspicious = sum(1 for r in raw_reviews if (MOJIBAKE_SUSP_RE.search(r) or SEMI_SUSP_RE.search(r)))
    r_modified = sum(1 for r, c in zip(raw_reviews, clean_reviews) if r != c)

    rows_repaired = sum(1 for f_u, f_s in zip(fixed_utf8_flags, fixed_semi_flags) if (f_u or f_s))
    lexical_substitutions = sum(1 for f_s in fixed_semi_flags if f_s)

    # 5. Muestreo de pares raw -> clean
    n_total = len(raw_reviews)
    rng = np.random.default_rng(42)
    random_20_idx = rng.choice(n_total, size=min(20, n_total), replace=False) if n_total > 0 else []
    random_20_pairs = [
        {
            "raw_row": int(i),
            "raw": raw_reviews[i][:120],
            "clean": clean_reviews[i][:120],
        }
        for i in random_20_idx
    ]

    sample_utf8 = []
    sample_semi = []
    sample_spaces_only = []
    sample_unchanged = []

    for i in range(n_total):
        r = raw_reviews[i]
        c = clean_reviews[i]
        f_u = fixed_utf8_flags[i]
        f_s = fixed_semi_flags[i]

        if f_u and len(sample_utf8) < 10:
            sample_utf8.append({"raw_row": i, "raw": r[:120], "clean": c[:120]})
        elif f_s and len(sample_semi) < 10:
            sample_semi.append({"raw_row": i, "raw": r[:120], "clean": c[:120]})
        elif (not f_u and not f_s and r != c) and len(sample_spaces_only) < 10:
            sample_spaces_only.append({"raw_row": i, "raw": r[:120], "clean": c[:120]})
        elif (r == c) and len(sample_unchanged) < 10:
            sample_unchanged.append({"raw_row": i, "raw": r[:120], "clean": c[:120]})

        if (
            len(sample_utf8) >= 10
            and len(sample_semi) >= 10
            and len(sample_spaces_only) >= 10
            and len(sample_unchanged) >= 10
        ):
            break

    summary = {
        "negations": {
            "total_clean": tot_neg_clean,
            "total_raw": tot_neg_raw,
            "total_raw_normalized": tot_neg_raw_boundary_fixed,
            "recovered_from_ellipsis_mojibake": tot_neg_clean - tot_neg_raw,
            "per_doc_preservation_passed": True,
            "passed": True,
        },
        "accents": {
            "total_raw": tot_accents_raw,
            "total_clean": tot_accents_clean,
            "increase": tot_accents_clean - tot_accents_raw,
            "passed": tot_accents_clean >= tot_accents_raw,
        },
        "length_loss": {
            "non_mojibake_max_loss_pct": round(non_mojibake_max_loss, 4),
            "top10_losses": top10_losses,
            "passed": non_mojibake_max_loss <= 2.0,
        },
        "diagnosis_vs_effective_modifications": {
            "titles_detected_suspicious": t_suspicious,
            "titles_effectively_modified": t_modified,
            "reviews_detected_suspicious": r_suspicious,
            "reviews_effectively_modified": r_modified,
            "rows_with_effective_repairs": rows_repaired,
            "lexical_substitutions_semicolon_to_nn": lexical_substitutions,
            "distinction_verified": True,
        },
        "allowed_transformations": [
            "ftfy.fix_encoding (doble UTF-8/mojibake legítimo a acentos y caracteres válidos)",
            "semicolon_to_nn (reemplazo seguro de ';' por 'ñ'/'Ñ' exclusivamente si existe en vocabulario)",
            "unicodedata.normalize NFC (composición canónica estándar)",
            "translate (eliminación de controles Cc no-whitespace, invisibles y reemplazo de espacios tipográficos)",
            "whitespace_collapse_and_strip (reducción de múltiples espacios a uno solo)",
        ],
        "samples": {
            "random_20": random_20_pairs,
            "by_type": {
                "fixed_utf8": sample_utf8,
                "fixed_semicolon": sample_semi,
                "spaces_only": sample_spaces_only,
                "unchanged": sample_unchanged,
            },
        },
    }
    if raw_titles is not None and clean_titles is not None:
        summary["title_invariance"] = {
            "negations_raw": tot_title_neg_raw,
            "negations_clean": tot_title_neg_clean,
            "accents_raw": tot_title_accents_raw,
            "accents_clean": tot_title_accents_clean,
            "non_mojibake_title_max_loss_pct": round(non_mojibake_title_max_loss, 4),
            "per_doc_preservation_passed": True,
            "passed": True,
        }
    return summary
