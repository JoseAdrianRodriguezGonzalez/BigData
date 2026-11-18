import pandas as pd

from pipeline.preprocessing.text_normalizer import clean_text
from pipeline.preprocessing.missing import apply_missing_and_length_flags
from pipeline.preprocessing.checks import run_invariance_checks
from pipeline.preprocessing.policy import apply_policy


def test_utf8_mojibake_repair():
    # Regla: CancÃºn -> Cancún reparado con ftfy.fix_encoding
    raw = "Viaje a CancÃºn y despuÃ©s a Tulum"
    cleaned = clean_text(raw)
    assert cleaned == "Viaje a Cancún y después a Tulum"
    assert "Ã" not in cleaned


def test_semicolon_repair_with_vocab():
    # Regla: peque;as -> pequeñas cuando candidate está en vocabulario
    vocab = {"pequeñas", "pequeño", "baño"}
    raw = "Eran unas peque;as ruinas cerca del mar"
    cleaned = clean_text(raw, vocab)
    assert cleaned == "Eran unas pequeñas ruinas cerca del mar"
    assert ";as" not in cleaned


def test_semicolon_unreplaced_when_not_in_vocab():
    # Regla: bueno;pero permanece intacto porque buenoñpero no existe en vocabulario
    vocab = {"pequeñas", "pequeño", "baño"}
    raw = "Estuvo bueno;pero caro el servicio"
    cleaned = clean_text(raw, vocab)
    assert cleaned == "Estuvo bueno;pero caro el servicio"
    assert "bueno;pero" in cleaned


def test_whitespace_and_invisibles_idempotence():
    # Regla: NBSP, zero-width, BOM y saltos de línea -> un espacio, e idempotencia
    raw = "  Hola\u00a0mundo\u200b\n\r\tcon   espacios\ufeff  "
    cleaned = clean_text(raw)
    assert cleaned == "Hola mundo con espacios"
    # Idempotencia: clean(clean(x)) == clean(x)
    assert clean_text(cleaned) == cleaned


def test_title_missing_and_review_short():
    # Regla: Title vacío -> title_clean = "" y title_missing = True; Review < 20 chars -> review_short = True
    titles = ["   ", "Título Válido"]
    reviews = [
        "Corta",
        "Esta es una reseña con longitud suficiente para superar veinte caracteres",
    ]
    proc_titles, t_missing, empty_rev, r_short = apply_missing_and_length_flags(
        titles, reviews
    )

    assert proc_titles[0] == ""
    assert bool(t_missing.iloc[0]) is True
    assert bool(t_missing.iloc[1]) is False
    assert bool(r_short.iloc[0]) is True
    assert bool(r_short.iloc[1]) is False
    assert bool(empty_rev.iloc[0]) is False


def test_review_empty_flag():
    # Regla: Review vacía se marca para exclusión
    titles = ["Título"]
    reviews = ["   "]
    _, _, empty_rev, _ = apply_missing_and_length_flags(titles, reviews)
    assert bool(empty_rev.iloc[0]) is True


def test_invariance_checks_on_mini_corpus():
    # Regla: Verificaciones 02.3 (negaciones y acentos no disminuyen, pérdida < 2%)
    raw = [
        "No vuelvo nunca a este hotel sin previo aviso",
        "Tampoco me gustó nada, ni la atención",
        "Hermosa playa en CancÃºn con vistas increÃ\xadbles",
    ]
    vocab = {"increíbles"}
    clean = [clean_text(r, vocab) for r in raw]
    fixed_u = [True if "Ã" in r else False for r in raw]
    fixed_s = [False] * len(raw)

    summary = run_invariance_checks(raw, clean, fixed_u, fixed_s)
    assert summary["negations"]["passed"] is True
    assert summary["accents"]["passed"] is True
    assert summary["length_loss"]["passed"] is True


def test_policy_exact_duplicate():
    # Regla: Duplicado exacto conserva el primero por raw_row y marca demás excluded_duplicate
    df = pd.DataFrame(
        {
            "raw_row": [10, 20],
            "Town": ["Tulum", "Tulum"],
            "Type": ["Hotel", "Hotel"],
            "Polarity": ["5.0", "5.0"],
        }
    )
    clean_reviews = [
        "Misma reseña repetida exactamente",
        "Misma reseña repetida exactamente",
    ]
    empty_mask = pd.Series([False, False])

    flags, exclusions, _, summary = apply_policy(df, clean_reviews, empty_mask)
    assert flags.loc[0, "status"] == "kept"
    assert flags.loc[1, "status"] == "excluded_duplicate"
    assert flags.loc[0, "dup_group_id"] == flags.loc[1, "dup_group_id"]
    assert len(exclusions) == 1
    assert bool(flags.loc[0, "label_conflict"]) is False


def test_policy_conflict_town():
    # Regla: Conflicto de Town excluye todas las filas del grupo con excluded_conflict_town
    df = pd.DataFrame(
        {
            "raw_row": [1, 2],
            "Town": ["Valladolid", "Bacalar"],
            "Type": ["Restaurant", "Restaurant"],
            "Polarity": ["5.0", "5.0"],
        }
    )
    clean_reviews = [
        "La comida muy buena en este sitio",
        "La comida muy buena en este sitio",
    ]
    empty_mask = pd.Series([False, False])

    flags, exclusions, details, summary = apply_policy(df, clean_reviews, empty_mask)
    assert flags.loc[0, "status"] == "excluded_conflict_town"
    assert flags.loc[1, "status"] == "excluded_conflict_town"
    assert len(exclusions) == 2
    assert summary["conflict_town_groups"] == 1
    assert len(details) == 1


def test_policy_conflict_polarity_or_type():
    # Regla: Mismo Town pero distinto Type o Polarity conserva el primero con label_conflict=True
    df = pd.DataFrame(
        {
            "raw_row": [5, 15],
            "Town": ["Tulum", "Tulum"],
            "Type": ["Restaurant", "Attractive"],
            "Polarity": ["5.0", "5.0"],
        }
    )
    clean_reviews = [
        "Precioso lugar, excelente atención",
        "Precioso lugar, excelente atención",
    ]
    empty_mask = pd.Series([False, False])

    flags, exclusions, details, summary = apply_policy(df, clean_reviews, empty_mask)
    assert flags.loc[0, "status"] == "kept"
    assert flags.loc[1, "status"] == "excluded_duplicate"
    assert bool(flags.loc[0, "label_conflict"]) is True
    assert summary["conflict_label_groups"] == 1


# FASE 5.4: Verificaciones de Invarianza Separadas e Idempotencia (DATA-02)

def test_invariance_checks_separated_title_and_review():
    raw_titles = ["¡Excelente hotel!", "No me gustó nada el servicio"]
    clean_titles = ["¡Excelente hotel!", "No me gustó nada el servicio"]
    raw_reviews = ["El lugar es muy lindo, no hay quejas.", "Pésimo lugar, nunca volvería."]
    clean_reviews = ["El lugar es muy lindo, no hay quejas.", "Pésimo lugar, nunca volvería."]

    summary = run_invariance_checks(
        raw_reviews=raw_reviews,
        clean_reviews=clean_reviews,
        raw_titles=raw_titles,
        clean_titles=clean_titles,
        title_utf8_fixed=[False, False],
        review_utf8_fixed=[False, False],
        title_semicolon_fixed=[False, False],
        review_semicolon_fixed=[False, False],
    )
    assert summary["negations"]["passed"] is True
    assert summary["accents"]["passed"] is True
    assert "title_invariance" in summary
    assert summary["title_invariance"]["passed"] is True


def test_invariance_checks_fails_on_negation_destruction():
    import pytest
    raw_reviews = ["El hotel no tiene alberca y nunca abre."]
    # Reseña alterada donde se eliminaron negaciones
    corrupt_clean = ["El hotel tiene alberca y siempre abre."]

    with pytest.raises(AssertionError, match="las negaciones disminuyeron"):
        run_invariance_checks(
            raw_reviews=raw_reviews,
            clean_reviews=corrupt_clean,
            fixed_utf8_flags=[False],
            fixed_semi_flags=[False],
        )


def test_cleaning_idempotence():
    vocab = {"niño": 100, "año": 100, "español": 100}
    text_sample = "Gran experiencia en el a;o pasado con el ni;o en el hotel."
    first_pass = clean_text(text_sample, vocab)
    second_pass = clean_text(first_pass, vocab)
    assert first_pass == second_pass
    assert "año" in first_pass
    assert "niño" in first_pass


# FASE 5.5: Verificaciones Exhaustivas de Invarianza (DATA-02)

def test_invariance_length_mismatch_raises_value_error():
    import pytest
    with pytest.raises(ValueError, match="Discrepancia en longitud"):
        run_invariance_checks(
            raw_reviews=["Reseña 1", "Reseña 2"],
            clean_reviews=["Reseña 1"],
        )


def test_invariance_title_negation_destruction_fails():
    import pytest
    with pytest.raises(AssertionError, match="las negaciones disminuyeron en título"):
        run_invariance_checks(
            raw_reviews=["Lugar aceptable."],
            clean_reviews=["Lugar aceptable."],
            raw_titles=["No volvería nunca"],
            clean_titles=["Volvería siempre"],
            title_utf8_fixed=[False],
            review_utf8_fixed=[False],
            title_semicolon_fixed=[False],
            review_semicolon_fixed=[False],
        )


def test_invariance_title_excessive_loss_fails():
    import pytest
    with pytest.raises(AssertionError, match="título sin mojibake perdió"):
        run_invariance_checks(
            raw_reviews=["Reseña intacta."],
            clean_reviews=["Reseña intacta."],
            raw_titles=["Título muy largo y descriptivo con bastante texto"],
            clean_titles=["Título corto"],
            title_utf8_fixed=[False],
            review_utf8_fixed=[False],
            title_semicolon_fixed=[False],
            review_semicolon_fixed=[False],
        )


def test_invariance_distinguishes_suspicious_from_repaired():
    # Comprueba que un texto sospechoso con ';' no reparado por falta de vocabulario
    # no se compute como reparación efectiva
    raw = ["Estuvo bueno;pero caro."]
    clean = ["Estuvo bueno;pero caro."]
    summary = run_invariance_checks(
        raw_reviews=raw,
        clean_reviews=clean,
        fixed_utf8_flags=[False],
        fixed_semi_flags=[False],
    )
    diag = summary["diagnosis_vs_effective_modifications"]
    assert diag["reviews_detected_suspicious"] == 1
    assert diag["reviews_effectively_modified"] == 0
    assert diag["rows_with_effective_repairs"] == 0
    assert diag["lexical_substitutions_semicolon_to_nn"] == 0
