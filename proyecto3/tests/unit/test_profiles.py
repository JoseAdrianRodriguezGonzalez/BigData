import json
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from pipeline.feature_extraction.aspect_extractor import (
    AspectExtractor,
    extract_snippet,
)
from pipeline.destination_profiles.profile_builder import (
    CANONICAL_DESTINATION_MAP,
    ProfileBuilder,
    compute_destination_id,
    compute_destinations_hash,
    compute_evidence_hash,
    compute_features_hash,
    compute_profiles_hash,
)
from pipeline.preprocessing.documents.town_map import OFFICIAL_TOWN_NAMES
from pipeline.embeddings.check_embeddings import check_destination_embeddings_contract
from backend.infrastructure.profile_repository import LocalProfileRepository
from backend.infrastructure.profiles_loader import (
    load_into_repository,
    load_profiles_data,
    validate_profile_schemas,
)
from pipeline.indexing.schema import (
    DestinationProfile,
    ProfileEvidence,
    ProfileFeature,
)
from backend.infrastructure.two_stage_retriever import (
    TwoStageProfileRetriever,
)
from backend.infrastructure.mongo_profile_repo import MongoProfileRepository
from pipeline.indexing.backends.numpy_store import NumpyVectorStore

# 1. Extractor de Aspectos: Variantes, Negaciones, Ambigüedad y Falsos Positivos


def test_aspect_extractor_basic_and_variants():
    # Verifica extracción insensible a mayúsculas, acentos y variantes léxicas
    extractor = AspectExtractor()
    t1 = "La playita y el mar son espectaculares en un clima CÁLIDO."
    matches = extractor.extract_from_text(t1)
    feat_ids = {m.feature_id for m in matches if m.assertion == "affirmed"}

    assert "paisaje:playa" in feat_ids
    assert "clima:calido" in feat_ids

    for m in matches:
        assert m.extraction_method == "rule_vocabulary_v1"
        assert m.assertion == "affirmed"
        assert m.is_negated is False


def test_aspect_extractor_negation_scope():
    # Verifica que partículas negativas en ventana previa marquen assertion='negated'
    extractor = AspectExtractor()
    t_neg = "El lugar es bonito pero no hay playa ni mar y no tiene bosque."
    matches_neg = extractor.extract_from_text(t_neg)
    for m in matches_neg:
        assert m.assertion == "negated"
        assert m.is_negated is True

    # Puntuación fuerte acota la negación a la primera oración
    t_punct = "No hay playa. El clima es templado y agradable."
    matches_punct = extractor.extract_from_text(t_punct)
    playa_match = next(m for m in matches_punct if m.feature_id == "paisaje:playa")
    templado_match = next(m for m in matches_punct if m.feature_id == "clima:templado")

    assert playa_match.assertion == "negated"
    assert templado_match.assertion == "affirmed"


def test_aspect_extractor_ambiguous_and_contrastive():
    # Verifica expresiones hipotéticas/dudosas y conectores contrastivos
    extractor = AspectExtractor()

    # Hipotético / dudoso
    t_amb = "El pueblo es pintoresco, sería fabuloso si tuviera playa y mar."
    summaries_amb = extractor.extract_review_features(t_amb)
    assert summaries_amb["paisaje:playa"].assertion == "ambiguous"

    # Conector adversativo corta el alcance de la negación previa
    t_contrast = (
        "En el hotel no hay playa, pero en la tarde fuimos a una playa hermosa."
    )
    summaries_contrast = extractor.extract_review_features(t_contrast)
    assert summaries_contrast["paisaje:playa"].assertion == "ambiguous"
    assertions = [m.assertion for m in summaries_contrast["paisaje:playa"].matches]
    assert "negated" in assertions
    assert "affirmed" in assertions


def test_aspect_extractor_independence_polarity_and_assertion():
    # Demuestra total independencia entre polaridad (valoración 1-5) y afirmación (assertion)
    extractor = AspectExtractor()

    # Reseña con polaridad 1 (muy insatisfecho), pero afirmación de playa
    r1_text = "La playa y el mar son hermosos, pero el hotel fue una estafa y pésimo servicio."
    s1 = extractor.extract_review_features(r1_text)
    assert s1["paisaje:playa"].assertion == "affirmed"

    # Reseña con polaridad 5 (encantado), pero negación explícita de playa
    r2_text = "Todo el servicio fue excelente y pasamos unas vacaciones mágicas, aunque no tiene playa."
    s2 = extractor.extract_review_features(r2_text)
    assert s2["paisaje:playa"].assertion == "negated"


def test_aspect_extractor_no_false_positives():
    # Verifica que palabras que contienen subcadenas no generen falsos positivos
    extractor = AspectExtractor()
    t1 = "Estuvimos en un hotel maravilloso con comida deliciosa."
    matches1 = extractor.extract_from_text(t1)
    playa_matches = [m for m in matches1 if m.feature_id == "paisaje:playa"]
    assert len(playa_matches) == 0

    t2 = "Un postre con pocas calorias."
    matches2 = extractor.extract_from_text(t2)
    calido_matches = [m for m in matches2 if m.feature_id == "clima:calido"]
    assert len(calido_matches) == 0


def test_aspect_extractor_single_count_per_review():
    # Múltiples menciones dentro de la misma reseña se cuentan una sola vez a nivel de documento
    extractor = AspectExtractor()
    text = "Fuimos a la playa en la mañana, caminamos por la playa y vimos el mar toda la tarde."

    raw_matches = extractor.extract_from_text(text)
    assert len(raw_matches) >= 2

    summaries = extractor.extract_review_features(text)
    assert "paisaje:playa" in summaries
    assert summaries["paisaje:playa"].assertion == "affirmed"
    assert len(summaries["paisaje:playa"].matches) >= 2


def test_snippet_length_and_quality():
    # Verifica que el snippet nunca exceda los 200 caracteres y conserve contexto
    long_prefix = "Texto de introducción largo para rellenar caracteres. " * 5
    long_suffix = " Texto de conclusión largo para exceder el límite permitido. " * 5
    full_text = f"{long_prefix}playa hermosa frente al mar{long_suffix}"

    snippet = extract_snippet(
        full_text, start=len(long_prefix), end=len(long_prefix) + 13, max_len=200
    )
    assert len(snippet) <= 200
    assert "playa" in snippet
    assert snippet.startswith("...")
    assert snippet.endswith("...")


# 2. Catálogo Oficial, Claves Compuestas y Criptografía SHA-256


def test_deterministic_destination_ids():
    # Verifica mapeo canónico de los 40 pueblos oficiales
    assert compute_destination_id("Ajijic") == "dest_001"
    assert compute_destination_id("Atlixco") == "dest_002"
    assert compute_destination_id("Zacatlan") == "dest_040"
    assert len(CANONICAL_DESTINATION_MAP) == 40


def test_rejection_of_unknown_destinations():
    # En modo estricto oficial, destinos fuera del catálogo de 40 lanzan ValueError
    df_unknown = pd.DataFrame(
        [
            {
                "doc_id": "d1",
                "town_id": "Atlantis",
                "type": "Hotel",
                "polarity": 5,
                "review": "Playa.",
            }
        ]
    )
    builder = ProfileBuilder(strict_official_towns=True)
    with pytest.raises(ValueError, match="Pueblos no reconocidos en catálogo oficial"):
        builder.build_profiles(df_unknown)

    # Con strict_official_towns=False se permiten pruebas con destinos sintéticos
    builder_relaxed = ProfileBuilder(strict_official_towns=False)
    dest, _, _, _ = builder_relaxed.build_profiles(df_unknown)
    assert len(dest) == 1
    assert dest["town_id"].iloc[0] == "Atlantis"


def test_composite_key_and_no_orphan_references():
    # Verifica que data03_profile_features use (destination_id, feature_id) como clave primaria
    # y que data03_profile_evidence no contenga referencias huérfanas
    rows = [
        {
            "doc_id": "doc_001",
            "town_id": "Tulum",
            "type": "Hotel",
            "polarity": 5,
            "review": "Playa hermosa y comida de mariscos.",
        },
        {
            "doc_id": "doc_002",
            "town_id": "Bacalar",
            "type": "Hotel",
            "polarity": 4,
            "review": "Cenotes cristalinos y descanso.",
        },
    ]
    df = pd.DataFrame(rows)
    builder = ProfileBuilder()
    df_dest, df_feat, df_ev, _ = builder.build_profiles(df)

    composite_keys = list(zip(df_feat["destination_id"], df_feat["feature_id"]))
    assert len(composite_keys) == len(set(composite_keys))

    feat_key_set = set(composite_keys)
    dest_key_set = set(df_dest["destination_id"])

    for _, ev in df_ev.iterrows():
        assert (ev["destination_id"], ev["feature_id"]) in feat_key_set
        assert ev["destination_id"] in dest_key_set
        assert ev["doc_id"] in ["doc_001", "doc_002"]
        assert ev["assertion"] in ("affirmed", "negated", "ambiguous")


def test_profiles_shuffle_invariance_all_four_hashes():
    # Permutar el orden de las filas no altera ninguno de los cuatro hashes canónicos SHA-256
    records = []
    towns = ["Tulum", "Patzcuaro", "Bacalar"]
    for t in towns:
        for j in range(6):
            records.append(
                {
                    "doc_id": f"doc_{t[:3]}_{j:03d}",
                    "town_id": t,
                    "town_name": OFFICIAL_TOWN_NAMES.get(t, t),
                    "region": "Reg",
                    "region_name": "Región",
                    "type": "Hotel" if j % 2 == 0 else "Restaurant",
                    "polarity": int((j % 5) + 1),
                    "review": f"Reseña {j} en {t} con hermosa arquitectura colonial y descanso.",
                    "lang_guess": "es",
                }
            )

    df_a = pd.DataFrame(records)
    df_b = df_a.sample(frac=1.0, random_state=888).reset_index(drop=True)

    builder = ProfileBuilder()
    dest_a, feat_a, ev_a, _ = builder.build_profiles(df_a)
    dest_b, feat_b, ev_b, _ = builder.build_profiles(df_b)

    d_hash_a = compute_destinations_hash(dest_a)
    f_hash_a = compute_features_hash(feat_a)
    e_hash_a = compute_evidence_hash(ev_a)
    p_hash_a = compute_profiles_hash(dest_a, feat_a, ev_a)

    d_hash_b = compute_destinations_hash(dest_b)
    f_hash_b = compute_features_hash(feat_b)
    e_hash_b = compute_evidence_hash(ev_b)
    p_hash_b = compute_profiles_hash(dest_b, feat_b, ev_b)

    assert d_hash_a == d_hash_b
    assert f_hash_a == f_hash_b
    assert e_hash_a == e_hash_b
    assert p_hash_a == p_hash_b
    assert len(p_hash_a) == 64


def test_cryptographic_hash_sensitivity_all_fields():
    # Verifica que cualquier cambio en campos textuales, regiones o profile_text altere los hashes correspondientes
    rows = [
        {
            "doc_id": "d1",
            "town_id": "Tulum",
            "type": "Hotel",
            "polarity": 5,
            "review": "Playa hermosa y mar.",
        }
    ]
    df = pd.DataFrame(rows)
    builder = ProfileBuilder(contract_version="1.2.0")
    dest, feat, ev, _ = builder.build_profiles(df)

    p_hash_base = compute_profiles_hash(dest, feat, ev, contract_version="1.2.0")
    d_hash_base = compute_destinations_hash(dest)

    # 1. Modificar profile_text altera destinations_hash y profiles_hash
    dest_mod_text = dest.copy()
    dest_mod_text.loc[0, "profile_text"] = "Texto de perfil alterado maliciosamente."
    assert compute_destinations_hash(dest_mod_text) != d_hash_base
    assert compute_profiles_hash(dest_mod_text, feat, ev, "1.2.0") != p_hash_base

    # 2. Modificar region o region_name altera destinations_hash
    dest_mod_reg = dest.copy()
    dest_mod_reg.loc[0, "region"] = "OtraRegion"
    assert compute_destinations_hash(dest_mod_reg) != d_hash_base

    dest_mod_regname = dest.copy()
    dest_mod_regname.loc[0, "region_name"] = "Región Alterada"
    assert compute_destinations_hash(dest_mod_regname) != d_hash_base

    # 3. Modificar town_name altera destinations_hash
    dest_mod_name = dest.copy()
    dest_mod_name.loc[0, "town_name"] = "Tulum Pueblo Mágico"
    assert compute_destinations_hash(dest_mod_name) != d_hash_base

    # 4. Modificar una característica altera features_hash y profiles_hash
    feat_mod = feat.copy()
    feat_mod.loc[0, "affirmative_review_count"] = 99
    assert compute_features_hash(feat_mod) != compute_features_hash(feat)
    assert compute_profiles_hash(dest, feat_mod, ev, "1.2.0") != p_hash_base

    # 5. Modificar una evidencia altera evidence_hash y profiles_hash
    ev_mod = ev.copy()
    ev_mod.loc[0, "text_snippet"] = "...snippet alterado..."
    assert compute_evidence_hash(ev_mod) != compute_evidence_hash(ev)
    assert compute_profiles_hash(dest, feat, ev_mod, "1.2.0") != p_hash_base

    # 6. Cambiar la versión del contrato altera profiles_hash global
    assert compute_profiles_hash(dest, feat, ev, "2.0.0") != p_hash_base


def test_delimiter_escaping_in_hashing():
    # Comprueba que textos con caracteres especiales ('|', '\\', saltos de línea) se serialicen sin ambigüedades
    df = pd.DataFrame(
        [
            {
                "doc_id": "d1",
                "town_id": "Tulum",
                "type": "Hotel",
                "polarity": 5,
                "review": "Playa | hermosa || frente al mar \\ arena blanca \n y brisa.",
            }
        ]
    )
    builder = ProfileBuilder()
    dest, feat, ev, _ = builder.build_profiles(df)

    d_h = compute_destinations_hash(dest)
    f_h = compute_features_hash(feat)
    e_h = compute_evidence_hash(ev)
    p_h = compute_profiles_hash(dest, feat, ev)

    for h in [d_h, f_h, e_h, p_h]:
        assert len(h) == 64
        assert all(c in "0123456789abcdef" for c in h)


# 3. Mitigación de Sesgo de Volumen y Semántica de Unknown


def test_bayesian_smoothing_anti_volume_bias():
    # Pueblo pequeño (50 reseñas, 15 menciones = 30%) supera a pueblo grande (1000 reseñas, 20 menciones = 2%)
    rows = []
    for i in range(50):
        text = (
            "Cabaña hermosa en el bosque rodeada de pinos."
            if i < 15
            else "Hotel cómodo y tranquilo."
        )
        rows.append(
            {
                "doc_id": f"tap_{i:04d}",
                "town_id": "Tapalpa",
                "town_name": "Tapalpa",
                "region": "Jalisco",
                "region_name": "Jalisco",
                "type": "Hotel",
                "polarity": 5,
                "review": text,
            }
        )

    for i in range(1000):
        text = (
            "Hicimos caminata en el bosque." if i < 20 else "Sol, arena blanca y playa."
        )
        rows.append(
            {
                "doc_id": f"tul_{i:04d}",
                "town_id": "Tulum",
                "town_name": "Tulum",
                "region": "QuintanaRoo",
                "region_name": "Quintana Roo",
                "type": "Hotel",
                "polarity": 5,
                "review": text,
            }
        )

    df = pd.DataFrame(rows)
    builder = ProfileBuilder(m_smoothing=20.0)
    _, df_feat, _, _ = builder.build_profiles(df)

    tap_bosque = df_feat[
        (df_feat["town_id"] == "Tapalpa") & (df_feat["feature_id"] == "paisaje:bosque")
    ].iloc[0]
    tul_bosque = df_feat[
        (df_feat["town_id"] == "Tulum") & (df_feat["feature_id"] == "paisaje:bosque")
    ].iloc[0]

    assert tap_bosque["affirmative_prevalence"] == pytest.approx(0.30, abs=1e-3)
    assert tul_bosque["affirmative_prevalence"] == pytest.approx(0.02, abs=1e-3)
    assert tap_bosque["adjusted_score"] > tul_bosque["adjusted_score"]
    assert tap_bosque["adjusted_score"] > 0.20
    assert tul_bosque["adjusted_score"] < 0.05


def test_uncertainty_policy_and_null_adjusted_score_for_unknown():
    # Verifica que unknown tenga adjusted_score = null/NaN y preserve bayesian_prior
    rows = []
    # 6 menciones afirmativas de playa -> supported
    for i in range(6):
        rows.append(
            {
                "doc_id": f"p_{i}",
                "town_id": "Sayulita",
                "type": "Hotel",
                "polarity": 5,
                "review": "Playa hermosa y mar.",
            }
        )
    # 2 menciones afirmativas de cenotes -> low_support
    for i in range(2):
        rows.append(
            {
                "doc_id": f"c_{i}",
                "town_id": "Sayulita",
                "type": "Attractive",
                "polarity": 4,
                "review": "Cenote cristalino.",
            }
        )
    # 1 mención negada de desierto -> unknown afirmativo con evidencia negativa
    rows.append(
        {
            "doc_id": "d_01",
            "town_id": "Sayulita",
            "type": "Hotel",
            "polarity": 3,
            "review": "No hay desierto ni dunas en este pueblo verde.",
        }
    )

    df = pd.DataFrame(rows)
    builder = ProfileBuilder()
    _, df_feat, df_ev, _ = builder.build_profiles(df)

    playa_row = df_feat[df_feat["feature_id"] == "paisaje:playa"].iloc[0]
    cenote_row = df_feat[df_feat["feature_id"] == "paisaje:cenotes"].iloc[0]
    desierto_row = df_feat[df_feat["feature_id"] == "paisaje:desierto"].iloc[0]

    assert playa_row["support_status"] == "supported"
    assert not pd.isna(playa_row["adjusted_score"])

    assert cenote_row["support_status"] == "low_support"
    assert not pd.isna(cenote_row["adjusted_score"])

    # Semántica estricta de unknown: adjusted_score es NaN, bayesian_prior existe
    assert desierto_row["support_status"] == "unknown"
    assert pd.isna(desierto_row["adjusted_score"])
    assert desierto_row["bayesian_prior"] >= 0.0
    assert desierto_row["negated_review_count"] == 1

    ev_desierto = df_ev[df_ev["feature_id"] == "paisaje:desierto"]
    assert len(ev_desierto) == 1
    assert ev_desierto["assertion"].iloc[0] == "negated"


def test_representative_evidence_counts():
    # Comprueba que selected_evidence_count coincida con las filas seleccionadas (<= 5)
    rows = [
        {
            "doc_id": f"d_{i:02d}",
            "town_id": "Bacalar",
            "type": "Hotel",
            "polarity": 5,
            "review": f"Cenote azul {i}.",
        }
        for i in range(8)
    ]
    df = pd.DataFrame(rows)
    builder = ProfileBuilder()
    _, feat, ev, _ = builder.build_profiles(df)

    cenote_feat = feat[feat["feature_id"] == "paisaje:cenotes"].iloc[0]
    cenote_ev = ev[ev["feature_id"] == "paisaje:cenotes"]

    assert cenote_feat["affirmative_review_count"] == 8
    assert cenote_feat["selected_evidence_count"] == 5
    assert len(cenote_ev) == 5


# 4. Distribución de Tipos y Detección de Categoría Desconocida


def test_establishment_types_and_unknown_category_detection():
    # Verifica que tipos no oficiales se registren en other_count / other_pct
    rows = [
        {
            "doc_id": "d1",
            "town_id": "Bernal",
            "type": "Hotel",
            "polarity": 5,
            "review": "Hotel.",
        },
        {
            "doc_id": "d2",
            "town_id": "Bernal",
            "type": "Restaurant",
            "polarity": 4,
            "review": "Restaurante.",
        },
        {
            "doc_id": "d3",
            "town_id": "Bernal",
            "type": "Attractive",
            "polarity": 5,
            "review": "Atractivo.",
        },
        {
            "doc_id": "d4",
            "town_id": "Bernal",
            "type": "Nightclub",
            "polarity": 3,
            "review": "Antro.",
        },
    ]
    df = pd.DataFrame(rows)
    builder = ProfileBuilder()
    df_dest, _, _, _ = builder.build_profiles(df)

    r = df_dest.iloc[0]
    assert r["n_reviews"] == 4
    assert r["hotel_count"] == 1
    assert r["restaurant_count"] == 1
    assert r["attractive_count"] == 1
    assert r["other_count"] == 1
    assert r["other_pct"] == 25.0


# 5. Generación Completa con los 40 Pueblos Mágicos (Dataset Sintético Oficial)


def test_40_towns_full_synthetic_generation():
    # Genera un corpus sintético que abarca los 40 Pueblos Mágicos oficiales
    official_towns = sorted(OFFICIAL_TOWN_NAMES.keys())
    assert len(official_towns) == 40

    records = []
    doc_counter = 0
    for town_id in official_towns:
        town_name = OFFICIAL_TOWN_NAMES[town_id]
        for k in range(5):
            doc_counter += 1
            doc_id = f"{doc_counter:016x}"
            doc_type = (
                "Hotel"
                if k % 3 == 0
                else ("Restaurant" if k % 3 == 1 else "Attractive")
            )
            pol = (k % 5) + 1
            rev_text = f"Excelente visita a {town_name}. Gran arquitectura colonial y rica comida tradicional."
            records.append(
                {
                    "doc_id": doc_id,
                    "town_id": town_id,
                    "town_name": town_name,
                    "region": "Chiapas",
                    "region_name": "Chiapas",
                    "type": doc_type,
                    "polarity": pol,
                    "review": rev_text,
                    "lang_guess": "es",
                }
            )

    df_synthetic = pd.DataFrame(records)
    builder = ProfileBuilder(m_smoothing=20.0, contract_version="1.2.0")
    df_dest, df_feat, df_ev, d_json = builder.build_profiles(df_synthetic)

    # 1. Exactamente 40 destinos
    assert len(df_dest) == 40
    assert df_dest["destination_id"].tolist() == [
        f"dest_{i + 1:03d}" for i in range(40)
    ]
    assert df_dest["town_id"].tolist() == official_towns

    # 2. Invariantes de tipos y porcentajes
    for _, r in df_dest.iterrows():
        assert r["n_reviews"] == 5
        assert 1.0 <= r["polarity_mean"] <= 5.0
        assert r["other_count"] == 0
        type_sum = r["hotel_pct"] + r["restaurant_pct"] + r["attractive_pct"]
        assert pytest.approx(type_sum, abs=0.5) == 100.0
        assert len(r["profile_text"]) > 50

    # 3. Hashes criptográficos SHA-256 (64 hex caracteres)
    d_hash = compute_destinations_hash(df_dest)
    f_hash = compute_features_hash(df_feat)
    e_hash = compute_evidence_hash(df_ev)
    p_hash = compute_profiles_hash(df_dest, df_feat, df_ev, contract_version="1.2.0")

    for h in [d_hash, f_hash, e_hash, p_hash]:
        assert len(h) == 64
        assert all(c in "0123456789abcdef" for c in h)

    # 4. Persistencia y verificación de lectura
    with tempfile.TemporaryDirectory() as tmpdir:
        p_dest = Path(tmpdir) / "data03_destinations.parquet"
        p_feat = Path(tmpdir) / "data03_profile_features.parquet"
        p_ev = Path(tmpdir) / "data03_profile_evidence.parquet"
        p_json = Path(tmpdir) / "data03_destinations.json"

        builder.save_artifacts(
            df_dest,
            df_feat,
            df_ev,
            d_json,
            destinations_path=p_dest,
            features_path=p_feat,
            evidence_path=p_ev,
            json_path=p_json,
        )

        assert p_dest.exists()
        assert p_feat.exists()
        assert p_ev.exists()
        assert p_json.exists()

        df_read = pd.read_parquet(p_dest)
        assert len(df_read) == 40
        assert compute_destinations_hash(df_read) == d_hash


# 5. Persistencia Estructurada (ProfileRepository y LocalProfileRepository)


def test_profile_repository_crud_and_idempotence():
    repo = LocalProfileRepository(validate_foreign_keys=True)
    assert repo.count() == {"destinations": 0, "features": 0, "evidence": 0}

    # 1. Inserción de destinos
    dest1 = DestinationProfile(
        destination_id="dest_001",
        town_id="Ajijic",
        town_name="Ajijic",
        region="Jalisco",
        region_name="Jalisco",
        n_reviews=100,
        polarity_mean=4.5,
        polarity_std=0.5,
        pol_1_pct=0.0,
        pol_2_pct=0.0,
        pol_3_pct=10.0,
        pol_4_pct=30.0,
        pol_5_pct=60.0,
        hotel_count=40,
        hotel_pct=40.0,
        restaurant_count=40,
        restaurant_pct=40.0,
        attractive_count=20,
        attractive_pct=20.0,
        profile_text="Ajijic es un pueblo a orillas del lago de Chapala.",
    )
    dest2 = DestinationProfile(
        destination_id="dest_002",
        town_id="Alamos",
        town_name="Álamos",
        region="Sonora",
        region_name="Sonora",
        n_reviews=50,
        polarity_mean=4.2,
        polarity_std=0.6,
        pol_1_pct=2.0,
        pol_2_pct=2.0,
        pol_3_pct=16.0,
        pol_4_pct=40.0,
        pol_5_pct=40.0,
        hotel_count=20,
        hotel_pct=40.0,
        restaurant_count=20,
        restaurant_pct=40.0,
        attractive_count=10,
        attractive_pct=20.0,
        profile_text="Álamos es la ciudad de los portales en Sonora.",
    )

    repo.upsert_destinations([dest1, dest2])
    assert repo.count()["destinations"] == 2
    assert repo.get_destination("dest_001") == dest1
    assert len(repo.list_destinations()) == 2

    # Actualización idempotente
    dest1_updated = DestinationProfile(
        destination_id="dest_001",
        town_id="Ajijic",
        town_name="Ajijic",
        region="Jalisco",
        region_name="Jalisco",
        n_reviews=110,  # actualizado
        polarity_mean=4.6,
        polarity_std=0.4,
        pol_1_pct=0.0,
        pol_2_pct=0.0,
        pol_3_pct=10.0,
        pol_4_pct=30.0,
        pol_5_pct=60.0,
        hotel_count=45,
        hotel_pct=40.9,
        restaurant_count=45,
        restaurant_pct=40.9,
        attractive_count=20,
        attractive_pct=18.2,
        profile_text="Ajijic es un pueblo a orillas del lago de Chapala actualizado.",
    )
    repo.upsert_destinations([dest1_updated])
    assert repo.count()["destinations"] == 2
    assert repo.get_destination("dest_001").n_reviews == 110

    # 2. Inserción de características
    feat1 = ProfileFeature(
        destination_id="dest_001",
        town_id="Ajijic",
        feature_id="clima:templado",
        feature_category="clima",
        feature_value="templado",
        extraction_method="rule_vocabulary_v1",
        affirmative_review_count=30,
        negated_review_count=0,
        ambiguous_review_count=1,
        selected_evidence_count=5,
        affirmative_prevalence=0.2727,
        negated_prevalence=0.0,
        bayesian_prior=0.15,
        adjusted_score=0.25,
        support_status="supported",
    )
    feat2 = ProfileFeature(
        destination_id="dest_001",
        town_id="Ajijic",
        feature_id="paisaje:playa",
        feature_category="paisaje",
        feature_value="playa",
        extraction_method="rule_vocabulary_v1",
        affirmative_review_count=0,
        negated_review_count=5,
        ambiguous_review_count=0,
        selected_evidence_count=5,
        affirmative_prevalence=0.0,
        negated_prevalence=0.0455,
        bayesian_prior=0.05,
        adjusted_score=None,  # unknown -> null
        support_status="unknown",
    )
    repo.upsert_features([feat1, feat2])
    assert repo.count()["features"] == 2

    feats_all = repo.get_features("dest_001")
    assert len(feats_all) == 2
    feats_clima = repo.get_features("dest_001", category="clima")
    assert len(feats_clima) == 1
    assert feats_clima[0].feature_value == "templado"

    # 3. Inserción de evidencias
    ev1 = ProfileEvidence(
        destination_id="dest_001",
        feature_id="clima:templado",
        doc_id="doc_001",
        town_id="Ajijic",
        polarity=5,
        assertion="affirmed",
        matched_terms="clima templado",
        text_snippet="Un clima templado muy agradable para descansar.",
        source_language="es",
    )
    ev2 = ProfileEvidence(
        destination_id="dest_001",
        feature_id="paisaje:playa",
        doc_id="doc_002",
        town_id="Ajijic",
        polarity=4,
        assertion="negated",
        matched_terms="sin playa",
        text_snippet="Es un lago hermoso, sin playa marítima pero excelente.",
        source_language="es",
    )
    repo.upsert_evidences([ev1, ev2])
    assert repo.count()["evidence"] == 2

    evs_all = repo.get_evidences("dest_001")
    assert len(evs_all) == 2
    evs_clima = repo.get_evidences("dest_001", feature_id="clima:templado")
    assert len(evs_clima) == 1
    assert evs_clima[0].doc_id == "doc_001"

    evs_by_doc = repo.get_evidences_by_doc_ids(["doc_001", "doc_002", "doc_999"])
    assert len(evs_by_doc) == 2


def test_profile_repository_foreign_key_validation():
    repo = LocalProfileRepository(validate_foreign_keys=True)
    dest = DestinationProfile(
        destination_id="dest_001",
        town_id="Ajijic",
        town_name="Ajijic",
        region="Jalisco",
        region_name="Jalisco",
        n_reviews=10,
        polarity_mean=4.0,
        polarity_std=0.0,
        pol_1_pct=0.0,
        pol_2_pct=0.0,
        pol_3_pct=0.0,
        pol_4_pct=100.0,
        pol_5_pct=0.0,
        hotel_count=10,
        hotel_pct=100.0,
        restaurant_count=0,
        restaurant_pct=0.0,
        attractive_count=0,
        attractive_pct=0.0,
        profile_text="Ajijic",
    )
    repo.upsert_destinations([dest])

    # Inserción con destination_id huérfano debe fallar
    feat_orphan = ProfileFeature(
        destination_id="dest_999",  # no existe
        town_id="Desconocido",
        feature_id="clima:calido",
        feature_category="clima",
        feature_value="calido",
        extraction_method="rule_vocabulary_v1",
        affirmative_review_count=1,
        negated_review_count=0,
        ambiguous_review_count=0,
        selected_evidence_count=1,
        affirmative_prevalence=0.1,
        negated_prevalence=0.0,
        bayesian_prior=0.1,
        adjusted_score=0.1,
        support_status="low_support",
    )
    with pytest.raises(ValueError, match="Violación de clave foránea"):
        repo.upsert_features([feat_orphan])

    # Inserción de evidencia con característica huérfana debe fallar
    ev_orphan = ProfileEvidence(
        destination_id="dest_001",
        feature_id="clima:inexistente",  # no existe
        doc_id="doc_1",
        town_id="Ajijic",
        polarity=5,
        assertion="affirmed",
        matched_terms="calor",
        text_snippet="Mucho calor.",
    )
    with pytest.raises(ValueError, match="Violación de clave foránea"):
        repo.upsert_evidences([ev_orphan])


def test_profile_repository_save_and_load():
    repo = LocalProfileRepository()
    dest = DestinationProfile(
        destination_id="dest_001",
        town_id="Ajijic",
        town_name="Ajijic",
        region="Jalisco",
        region_name="Jalisco",
        n_reviews=5,
        polarity_mean=5.0,
        polarity_std=0.0,
        pol_1_pct=0.0,
        pol_2_pct=0.0,
        pol_3_pct=0.0,
        pol_4_pct=0.0,
        pol_5_pct=100.0,
        hotel_count=5,
        hotel_pct=100.0,
        restaurant_count=0,
        restaurant_pct=0.0,
        attractive_count=0,
        attractive_pct=0.0,
        profile_text="Ajijic",
    )
    feat = ProfileFeature(
        destination_id="dest_001",
        town_id="Ajijic",
        feature_id="clima:fresco",
        feature_category="clima",
        feature_value="fresco",
        extraction_method="rule_vocabulary_v1",
        affirmative_review_count=5,
        negated_review_count=0,
        ambiguous_review_count=0,
        selected_evidence_count=2,
        affirmative_prevalence=1.0,
        negated_prevalence=0.0,
        bayesian_prior=0.2,
        adjusted_score=0.8,
        support_status="supported",
    )
    ev = ProfileEvidence(
        destination_id="dest_001",
        feature_id="clima:fresco",
        doc_id="d01",
        town_id="Ajijic",
        polarity=5,
        assertion="affirmed",
        matched_terms="fresco",
        text_snippet="Un clima muy fresco.",
    )

    repo.upsert_destinations([dest])
    repo.upsert_features([feat])
    repo.upsert_evidences([ev])

    with tempfile.TemporaryDirectory() as tmpdir:
        repo.save(tmpdir)

        repo_loaded = LocalProfileRepository()
        repo_loaded.load(tmpdir)

        assert repo_loaded.count() == repo.count()
        loaded_dest = repo_loaded.get_destination("dest_001")
        assert loaded_dest.town_id == "Ajijic"
        loaded_feat = repo_loaded.get_features("dest_001")[0]
        assert loaded_feat.feature_id == "clima:fresco"
        loaded_ev = repo_loaded.get_evidences("dest_001")[0]
        assert loaded_ev.doc_id == "d01"


# 6. Cargador y Validador de Perfiles (profiles_loader.py)


def test_profiles_loader_full_and_validations():
    # 1. Generar conjunto sintético de 40 destinos
    official_towns = sorted(OFFICIAL_TOWN_NAMES.keys())[:40]
    records = []
    for t_id in official_towns:
        records.append(
            {
                "doc_id": f"d_{t_id}",
                "town_id": t_id,
                "town_name": OFFICIAL_TOWN_NAMES[t_id],
                "region": "Chiapas",
                "region_name": "Chiapas",
                "type": "Hotel",
                "polarity": 5,
                "review": "Excelente playa con clima calido.",
                "lang_guess": "es",
            }
        )
    df_syn = pd.DataFrame(records)
    builder = ProfileBuilder(strict_official_towns=True)
    df_dest, df_feat, df_ev, d_json = builder.build_profiles(df_syn)

    with tempfile.TemporaryDirectory() as tmpdir:
        p_dest = Path(tmpdir) / "data03_destinations.parquet"
        p_feat = Path(tmpdir) / "data03_profile_features.parquet"
        p_ev = Path(tmpdir) / "data03_profile_evidence.parquet"
        p_json = Path(tmpdir) / "data03_destinations.json"

        builder.save_artifacts(
            df_dest,
            df_feat,
            df_ev,
            d_json,
            destinations_path=p_dest,
            features_path=p_feat,
            evidence_path=p_ev,
            json_path=p_json,
        )

        # Carga válida completa
        dests, feats, evs, meta = load_profiles_data(
            p_dest, p_feat, p_ev, expected_count=40, validate_hashes=True
        )
        assert len(dests) == 40
        assert len(feats) > 0
        assert len(evs) > 0
        assert "hashes" in meta
        assert len(meta["hashes"]["destinations_hash"]) == 64

        # Cargar directamente en repositorio
        repo = load_into_repository(p_dest, p_feat, p_ev, expected_count=40)
        assert repo.count()["destinations"] == 40

        # Validación 1: Volumen incorrecto (se esperaban 41)
        with pytest.raises(ValueError, match="Volumen de destinos incorrecto"):
            load_profiles_data(p_dest, p_feat, p_ev, expected_count=41)

        # Validación 2: destination_id duplicado
        df_corrupt_dest = df_dest.copy()
        df_corrupt_dest.loc[1, "destination_id"] = df_corrupt_dest.loc[
            0, "destination_id"
        ]
        p_dest_dup = Path(tmpdir) / "dest_dup.parquet"
        df_corrupt_dest.to_parquet(p_dest_dup, index=False)
        with pytest.raises(ValueError, match="duplicados"):
            load_profiles_data(p_dest_dup, p_feat, p_ev, expected_count=40)

        # Validación 3: Destino desconocido fuera de catálogo oficial
        df_unknown_dest = df_dest.copy()
        df_unknown_dest.loc[0, "town_id"] = "PuebloDesconocido"
        p_dest_unk = Path(tmpdir) / "dest_unk.parquet"
        df_unknown_dest.to_parquet(p_dest_unk, index=False)
        with pytest.raises(
            ValueError, match="Destinos desconocidos fuera del catálogo"
        ):
            load_profiles_data(p_dest_unk, p_feat, p_ev, strict_official_towns=True)

        # Validación 4: Característica huérfana
        df_orphan_feat = df_feat.copy()
        df_orphan_feat.loc[0, "destination_id"] = "dest_999"
        p_feat_orphan = Path(tmpdir) / "feat_orphan.parquet"
        df_orphan_feat.to_parquet(p_feat_orphan, index=False)
        with pytest.raises(ValueError, match="Características huérfanas"):
            load_profiles_data(p_dest, p_feat_orphan, p_ev, expected_count=40)

        # Validación 5: Evidencia huérfana
        df_orphan_ev = df_ev.copy()
        df_orphan_ev.loc[0, "feature_id"] = "categoria:falsa"
        p_ev_orphan = Path(tmpdir) / "ev_orphan.parquet"
        df_orphan_ev.to_parquet(p_ev_orphan, index=False)
        with pytest.raises(ValueError, match="Evidencias huérfanas"):
            load_profiles_data(p_dest, p_feat, p_ev_orphan, expected_count=40)

        # Validación 6: Snippet excesivamente largo (> 200 caracteres)
        df_long_ev = df_ev.copy()
        df_long_ev.loc[0, "text_snippet"] = "a" * 250
        p_ev_long = Path(tmpdir) / "ev_long.parquet"
        df_long_ev.to_parquet(p_ev_long, index=False)
        with pytest.raises(ValueError, match="superior a 200 caracteres"):
            load_profiles_data(p_dest, p_feat, p_ev_long, expected_count=40)

        # Validación 7: Violación de política de incertidumbre (unknown con adjusted_score no nulo)
        df_corrupt_unknown = df_feat.copy()
        unk_idx = df_corrupt_unknown[
            df_corrupt_unknown["support_status"] == "unknown"
        ].index
        if len(unk_idx) > 0:
            df_corrupt_unknown.loc[unk_idx[0], "adjusted_score"] = 0.5
            p_feat_unk_score = Path(tmpdir) / "feat_unk_score.parquet"
            df_corrupt_unknown.to_parquet(p_feat_unk_score, index=False)
            with pytest.raises(ValueError, match="Violación de incertidumbre"):
                load_profiles_data(p_dest, p_feat_unk_score, p_ev, expected_count=40)


# 7. Contrato de Embeddings de Destinos (check_embeddings.py)


def test_destination_embeddings_contract():
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        vec_file = tmp_path / "town_vectors.npy"
        meta_file = tmp_path / "meta.json"
        dest_file = tmp_path / "data03_destinations.parquet"

        # Crear 40 destinos sintéticos
        official_towns = sorted(OFFICIAL_TOWN_NAMES.keys())[:40]
        records = [
            {
                "doc_id": f"d_{t}",
                "town_id": t,
                "town_name": OFFICIAL_TOWN_NAMES[t],
                "region": "Sonora",
                "region_name": "Sonora",
                "type": "Hotel",
                "polarity": 5,
                "review": "Playa calida.",
            }
            for t in official_towns
        ]
        builder = ProfileBuilder(strict_official_towns=True)
        df_dest, _, _, _ = builder.build_profiles(pd.DataFrame(records))
        df_dest.to_parquet(dest_file, index=False)
        dest_hash = compute_destinations_hash(df_dest)

        # Crear 40 vectores normalizados dim 16
        np.random.seed(42)
        raw_vecs = np.random.randn(40, 16).astype(np.float32)
        norms = np.linalg.norm(raw_vecs, axis=1, keepdims=True)
        norm_vecs = raw_vecs / norms
        np.save(vec_file, norm_vecs)

        meta = {
            "model_name": "test_town_model",
            "dim": 16,
            "normalized": True,
            "metric": "cosine",
            "destinations_hash": dest_hash,
            "destination_ids": df_dest["destination_id"].tolist(),
            "n_vectors": 40,
            "created_at": "2026-11-01T14:00:00",
            "standin": True,
            "notes": "Vectores sintéticos de prueba para contrato",
        }
        with open(meta_file, "w", encoding="utf-8") as f:
            json.dump(meta, f)

        # Sin allow_standin=True debe rechazar standin=True
        assert (
            check_destination_embeddings_contract(tmp_path, destinations_path=dest_file, allow_standin=False)
            is False
        )

        # Con allow_standin=True debe aprobar validación exitosa
        assert (
            check_destination_embeddings_contract(tmp_path, destinations_path=dest_file, allow_standin=True)
            is True
        )

        # Falla: falta meta.json
        meta_file.unlink()
        assert (
            check_destination_embeddings_contract(tmp_path, destinations_path=dest_file, allow_standin=True)
            is False
        )

        # Falla: dimensión incorrecta
        meta["dim"] = 32
        with open(meta_file, "w", encoding="utf-8") as f:
            json.dump(meta, f)
        assert (
            check_destination_embeddings_contract(tmp_path, destinations_path=dest_file, allow_standin=True)
            is False
        )


# 8. Recuperación en Dos Etapas (TwoStageProfileRetriever)


def test_two_stage_retriever_decoupled_and_end_to_end():
    repo = LocalProfileRepository()
    dest = DestinationProfile(
        destination_id="dest_001",
        town_id="Ajijic",
        town_name="Ajijic",
        region="Jalisco",
        region_name="Jalisco",
        n_reviews=5,
        polarity_mean=5.0,
        polarity_std=0.0,
        pol_1_pct=0.0,
        pol_2_pct=0.0,
        pol_3_pct=0.0,
        pol_4_pct=0.0,
        pol_5_pct=100.0,
        hotel_count=5,
        hotel_pct=100.0,
        restaurant_count=0,
        restaurant_pct=0.0,
        attractive_count=0,
        attractive_pct=0.0,
        profile_text="Ajijic lago",
    )
    feat = ProfileFeature(
        destination_id="dest_001",
        town_id="Ajijic",
        feature_id="paisaje:lago",
        feature_category="paisaje",
        feature_value="lago",
        extraction_method="rule_vocabulary_v1",
        affirmative_review_count=5,
        negated_review_count=0,
        ambiguous_review_count=0,
        selected_evidence_count=1,
        affirmative_prevalence=1.0,
        negated_prevalence=0.0,
        bayesian_prior=0.1,
        adjusted_score=0.9,
        support_status="supported",
    )
    ev = ProfileEvidence(
        destination_id="dest_001",
        feature_id="paisaje:lago",
        doc_id="doc_ajijic_1",
        town_id="Ajijic",
        polarity=5,
        assertion="affirmed",
        matched_terms="lago",
        text_snippet="Hermoso lago en Ajijic.",
    )
    repo.upsert_destinations([dest])
    repo.upsert_features([feat])
    repo.upsert_evidences([ev])

    df_docs = pd.DataFrame(
        [
            {
                "doc_id": "doc_ajijic_1",
                "town_id": "Ajijic",
                "review": "Hermoso lago en Ajijic para descansar.",
                "title": "Excelente",
                "polarity": 5,
            }
        ]
    )

    # 1. Recuperación estructurada pura (desacoplada, sin store vectorial)
    retriever_decoupled = TwoStageProfileRetriever(
        profile_repo=repo, docs_df_or_path=df_docs
    )
    res_struct = retriever_decoupled.retrieve_structured_profile(
        "dest_001", include_evidences=True, include_full_reviews=True
    )
    assert res_struct.destination.destination_id == "dest_001"
    assert len(res_struct.features) == 1
    assert len(res_struct.evidences) == 1
    assert len(res_struct.full_reviews) == 1
    assert res_struct.full_reviews[0]["doc_id"] == "doc_ajijic_1"

    # Etapa 1 arroja error explicativo si no hay store vectorial de destinos
    query_vec = np.ones((16,), dtype=np.float32)
    with pytest.raises(RuntimeError, match="Embeddings de destinos no disponibles"):
        retriever_decoupled.retrieve_destinations(query_vec, k=1)

    # 2. Recuperación completa de dos etapas con store vectorial de prueba
    vec_store = NumpyVectorStore()
    vec_store.create(dim=16, metric="cosine")
    dest_vec = np.ones((1, 16), dtype=np.float32)
    vec_store.upsert(ids=["dest_001"], vectors=dest_vec)

    retriever_full = TwoStageProfileRetriever(
        profile_repo=repo,
        destination_vector_store=vec_store,
        docs_df_or_path=df_docs,
    )
    results = retriever_full.retrieve_two_stage(
        query_vec, k=1, include_evidences=True, include_full_reviews=True
    )
    assert len(results) == 1
    r = results[0]
    assert r.hit is not None
    assert r.hit.destination_id == "dest_001"
    assert r.hit.score == pytest.approx(1.0, abs=1e-4)
    assert r.destination.town_name == "Ajijic"
    assert len(r.features) == 1
    assert len(r.evidences) == 1
    assert len(r.full_reviews) == 1


# 9. Persistencia MongoDB Mock (MongoProfileRepository)


def test_mongo_profile_repository_mock():
    # Verifica inicialización de colecciones, índices y llamadas bulk_write con mocks
    repo = MongoProfileRepository(uri="mongodb://localhost:27017")

    mock_client = MagicMock()
    mock_db = MagicMock()
    mock_col_dest = MagicMock()
    mock_col_feat = MagicMock()
    mock_col_ev = MagicMock()

    mock_col_dest.count_documents.return_value = 0
    mock_col_feat.count_documents.return_value = 0
    mock_col_ev.count_documents.return_value = 0

    repo._client = mock_client
    repo._db = mock_db
    repo._col_dest = mock_col_dest
    repo._col_feat = mock_col_feat
    repo._col_ev = mock_col_ev

    # Índices estructurados
    repo.init_indexes()
    assert mock_col_dest.create_index.call_count == 3
    assert mock_col_feat.create_index.call_count == 4
    assert mock_col_ev.create_index.call_count == 5

    # Upsert masivo de destinos
    dest = DestinationProfile(
        destination_id="dest_001",
        town_id="Ajijic",
        town_name="Ajijic",
        region="Jalisco",
        region_name="Jalisco",
        n_reviews=5,
        polarity_mean=5.0,
        polarity_std=0.0,
        pol_1_pct=0.0,
        pol_2_pct=0.0,
        pol_3_pct=0.0,
        pol_4_pct=0.0,
        pol_5_pct=100.0,
        hotel_count=5,
        hotel_pct=100.0,
        restaurant_count=0,
        restaurant_pct=0.0,
        attractive_count=0,
        attractive_pct=0.0,
        profile_text="Ajijic",
    )
    repo.upsert_destinations([dest])
    assert mock_col_dest.bulk_write.call_count == 1


# 10. Auditoría de Integridad, Sincronización y Recuperación (FASE 3C.1)


def test_sync_profiles_purges_obsolete_records():
    # Verifica que sync_profiles elimine características y evidencias obsoletas de versiones anteriores
    repo = LocalProfileRepository()
    dest = DestinationProfile(
        destination_id="dest_001",
        town_id="Ajijic",
        town_name="Ajijic",
        region="Jalisco",
        region_name="Jalisco",
        n_reviews=5,
        polarity_mean=5.0,
        polarity_std=0.0,
        pol_1_pct=0.0,
        pol_2_pct=0.0,
        pol_3_pct=0.0,
        pol_4_pct=0.0,
        pol_5_pct=100.0,
        hotel_count=5,
        hotel_pct=100.0,
        restaurant_count=0,
        restaurant_pct=0.0,
        attractive_count=0,
        attractive_pct=0.0,
        profile_text="Ajijic",
    )

    # Versión 1: 3 características
    feats_v1 = [
        ProfileFeature(
            destination_id="dest_001",
            town_id="Ajijic",
            feature_id=f"cat:feat_{i}",
            feature_category="cat",
            feature_value=f"feat_{i}",
            extraction_method="rule_vocabulary_v1",
            affirmative_review_count=1,
            negated_review_count=0,
            ambiguous_review_count=0,
            selected_evidence_count=1,
            affirmative_prevalence=0.2,
            negated_prevalence=0.0,
            bayesian_prior=0.1,
            adjusted_score=0.2,
            support_status="low_support",
        )
        for i in range(3)
    ]
    evs_v1 = [
        ProfileEvidence(
            destination_id="dest_001",
            feature_id=f"cat:feat_{i}",
            doc_id=f"doc_{i}",
            town_id="Ajijic",
            polarity=5,
            assertion="affirmed",
            matched_terms="term",
            text_snippet="snippet",
        )
        for i in range(3)
    ]

    repo.sync_profiles([dest], feats_v1, evs_v1)
    assert repo.count() == {"destinations": 1, "features": 3, "evidence": 3}

    # Versión 2: Solo 1 característica permanece (las otras 2 son obsoletas)
    feats_v2 = [feats_v1[0]]
    evs_v2 = [evs_v1[0]]

    repo.sync_profiles([dest], feats_v2, evs_v2, clean_obsolete=True)
    assert repo.count() == {"destinations": 1, "features": 1, "evidence": 1}
    assert repo.get_features("dest_001")[0].feature_id == "cat:feat_0"
    assert len(repo.get_evidences("dest_001")) == 1


def test_mongo_profile_repo_sync_and_obsolete_purge_mock():
    # Verifica que MongoProfileRepository.sync_profiles ejecute delete_many para purgar registros obsoletos
    repo = MongoProfileRepository(uri="mongodb://localhost:27017")
    mock_client = MagicMock()
    mock_db = MagicMock()
    mock_col_dest = MagicMock()
    mock_col_feat = MagicMock()
    mock_col_ev = MagicMock()

    mock_col_dest.count_documents.return_value = 0
    mock_col_feat.count_documents.return_value = 0
    mock_col_ev.count_documents.return_value = 0

    repo._client = mock_client
    repo._db = mock_db
    repo._col_dest = mock_col_dest
    repo._col_feat = mock_col_feat
    repo._col_ev = mock_col_ev

    dest = DestinationProfile(
        destination_id="dest_001",
        town_id="Ajijic",
        town_name="Ajijic",
        region="Jalisco",
        region_name="Jalisco",
        n_reviews=5,
        polarity_mean=5.0,
        polarity_std=0.0,
        pol_1_pct=0.0,
        pol_2_pct=0.0,
        pol_3_pct=0.0,
        pol_4_pct=0.0,
        pol_5_pct=100.0,
        hotel_count=5,
        hotel_pct=100.0,
        restaurant_count=0,
        restaurant_pct=0.0,
        attractive_count=0,
        attractive_pct=0.0,
        profile_text="Ajijic",
    )
    feat = ProfileFeature(
        destination_id="dest_001",
        town_id="Ajijic",
        feature_id="cat:val",
        feature_category="cat",
        feature_value="val",
        extraction_method="rule_vocabulary_v1",
        affirmative_review_count=1,
        negated_review_count=0,
        ambiguous_review_count=0,
        selected_evidence_count=1,
        affirmative_prevalence=0.2,
        negated_prevalence=0.0,
        bayesian_prior=0.1,
        adjusted_score=0.2,
        support_status="low_support",
    )
    ev = ProfileEvidence(
        destination_id="dest_001",
        feature_id="cat:val",
        doc_id="d1",
        town_id="Ajijic",
        polarity=5,
        assertion="affirmed",
        matched_terms="val",
        text_snippet="val",
    )

    repo.sync_profiles([dest], [feat], [ev], clean_obsolete=True)
    # Comprobar que se invocó delete_many para purgar características y evidencias no deseadas
    assert mock_col_feat.delete_many.call_count >= 1
    assert mock_col_ev.delete_many.call_count >= 1


def test_referential_integrity_cross_town_and_identifier_mismatch():
    # Verifica que se detecten inconsistencias en town_id y referencias cruzadas entre destinos y docs
    dest = pd.DataFrame(
        [
            {
                "destination_id": "dest_001",
                "town_id": "Ajijic",
                "town_name": "Ajijic",
                "region": "Jalisco",
                "region_name": "Jalisco",
                "n_reviews": 1,
                "polarity_mean": 5.0,
                "polarity_std": 0.0,
                "pol_1_pct": 0.0,
                "pol_2_pct": 0.0,
                "pol_3_pct": 0.0,
                "pol_4_pct": 0.0,
                "pol_5_pct": 100.0,
                "hotel_count": 1,
                "hotel_pct": 100.0,
                "restaurant_count": 0,
                "restaurant_pct": 0.0,
                "attractive_count": 0,
                "attractive_pct": 0.0,
                "other_count": 0,
                "other_pct": 0.0,
                "profile_text": "Ajijic",
                "contract_version": "1.3.0",
            }
        ]
    )

    # 1. Característica con town_id discrepante con respecto a destination_id
    feat_bad_town = pd.DataFrame(
        [
            {
                "destination_id": "dest_001",
                "town_id": "Tulum",  # Inconsistente con dest_001 (Ajijic)
                "feature_id": "cat:val",
                "feature_category": "cat",
                "feature_value": "val",
                "extraction_method": "rule_vocabulary_v1",
                "affirmative_review_count": 1,
                "negated_review_count": 0,
                "ambiguous_review_count": 0,
                "selected_evidence_count": 1,
                "affirmative_prevalence": 1.0,
                "negated_prevalence": 0.0,
                "bayesian_prior": 0.1,
                "adjusted_score": 0.5,
                "support_status": "supported",
            }
        ]
    )
    ev_good = pd.DataFrame(
        [
            {
                "destination_id": "dest_001",
                "feature_id": "cat:val",
                "doc_id": "d001",
                "town_id": "Ajijic",
                "polarity": 5,
                "assertion": "affirmed",
                "matched_terms": "val",
                "text_snippet": "val",
                "source_language": "es",
            }
        ]
    )

    with pytest.raises(ValueError, match="Inconsistencia en característica"):
        validate_profile_schemas(dest, feat_bad_town, ev_good, expected_count=1)

    # 2. Evidencia con referencia cruzada errónea contra data03_docs
    feat_good = feat_bad_town.copy()
    feat_good["town_id"] = "Ajijic"

    with tempfile.TemporaryDirectory() as tmpdir:
        docs_file = Path(tmpdir) / "data03_docs.parquet"
        # doc_001 pertenece en realidad a Patzcuaro, pero la evidencia lo asignó a Ajijic
        df_docs = pd.DataFrame(
            [
                {
                    "doc_id": "d001",
                    "town_id": "Patzcuaro",
                    "review": "Texto en Patzcuaro",
                }
            ]
        )
        df_docs.to_parquet(docs_file, index=False)

        with pytest.raises(ValueError, match="Inconsistencia cruzada"):
            validate_profile_schemas(
                dest, feat_good, ev_good, expected_count=1, docs_path=docs_file
            )


def test_two_stage_retriever_get_full_reviews_pyarrow_order_and_missing():
    # Verifica que get_full_reviews lea Parquet vía PyArrow preservando orden y detectando ausentes
    with tempfile.TemporaryDirectory() as tmpdir:
        docs_file = Path(tmpdir) / "test_docs.parquet"
        rows = [
            {
                "doc_id": f"doc_{i:03d}",
                "town_id": "Ajijic",
                "town_name": "Ajijic",
                "region": "Jalisco",
                "type": "Hotel",
                "type_es": "Hotel",
                "polarity": 5,
                "title": f"Titulo {i}",
                "review": f"Reseña detallada {i}",
                "embedding_text": f"Reseña detallada {i}",
                "lang_guess": "es",
            }
            for i in range(10)
        ]
        pd.DataFrame(rows).to_parquet(docs_file, index=False)

        repo = LocalProfileRepository()
        retriever = TwoStageProfileRetriever(
            profile_repo=repo, docs_df_or_path=docs_file
        )

        # Solicitar en orden arbitrario incluyendo IDs inexistentes
        requested_ids = ["doc_007", "doc_002", "doc_999", "doc_000"]
        found, missing = retriever.get_full_reviews(requested_ids)

        assert len(found) == 3
        assert [r["doc_id"] for r in found] == ["doc_007", "doc_002", "doc_000"]
        assert missing == ["doc_999"]
        assert found[0]["review"] == "Reseña detallada 7"


# 11. Versionado de Perfiles, Garantías de Consistencia y Recuperación (FASE 3C.2)


def test_local_snapshot_manifest_and_atomic_publication():
    # Verifica que LocalProfileRepository.save cree manifest.json y permita carga atómica
    repo = LocalProfileRepository()
    dest = DestinationProfile(
        destination_id="dest_001",
        town_id="Ajijic",
        town_name="Ajijic",
        region="Jalisco",
        region_name="Jalisco",
        n_reviews=5,
        polarity_mean=5.0,
        polarity_std=0.0,
        pol_1_pct=0.0,
        pol_2_pct=0.0,
        pol_3_pct=0.0,
        pol_4_pct=0.0,
        pol_5_pct=100.0,
        hotel_count=5,
        hotel_pct=100.0,
        restaurant_count=0,
        restaurant_pct=0.0,
        attractive_count=0,
        attractive_pct=0.0,
        profile_text="Ajijic",
    )
    feat = ProfileFeature(
        destination_id="dest_001",
        town_id="Ajijic",
        feature_id="clima:fresco",
        feature_category="clima",
        feature_value="fresco",
        extraction_method="rule_vocabulary_v1",
        affirmative_review_count=5,
        negated_review_count=0,
        ambiguous_review_count=0,
        selected_evidence_count=1,
        affirmative_prevalence=1.0,
        negated_prevalence=0.0,
        bayesian_prior=0.2,
        adjusted_score=0.8,
        support_status="supported",
    )
    ev = ProfileEvidence(
        destination_id="dest_001",
        feature_id="clima:fresco",
        doc_id="d01",
        town_id="Ajijic",
        polarity=5,
        assertion="affirmed",
        matched_terms="fresco",
        text_snippet="Un clima muy fresco.",
    )
    repo.upsert_destinations([dest])
    repo.upsert_features([feat])
    repo.upsert_evidences([ev])

    with tempfile.TemporaryDirectory() as tmpdir:
        repo.save(tmpdir, profile_build_id="build_test_v1")

        manifest_file = Path(tmpdir) / "manifest.json"
        assert manifest_file.exists()

        import json

        with open(manifest_file, "r", encoding="utf-8") as f:
            manifest = json.load(f)

        assert manifest["profile_build_id"] == "build_test_v1"
        assert manifest["counts"]["destinations"] == 1
        assert manifest["counts"]["features"] == 1
        assert manifest["counts"]["evidence"] == 1
        assert "data03_destinations.parquet" in manifest["file_sha256"]

        # Cargar con comprobación estricta de manifiesto
        repo_load = LocalProfileRepository()
        repo_load.load(tmpdir, require_manifest=True)
        assert repo_load.active_profile_build_id == "build_test_v1"
        assert repo_load.count() == {"destinations": 1, "features": 1, "evidence": 1}


def test_local_snapshot_failure_recovery_incomplete_staging():
    # Verifica que un fallo durante el staging no altere ni corrompa el snapshot activo previo
    with tempfile.TemporaryDirectory() as tmpdir:
        repo = LocalProfileRepository()
        dest_v1 = DestinationProfile(
            destination_id="dest_001",
            town_id="Ajijic",
            town_name="Ajijic",
            region="Jalisco",
            region_name="Jalisco",
            n_reviews=5,
            polarity_mean=5.0,
            polarity_std=0.0,
            pol_1_pct=0.0,
            pol_2_pct=0.0,
            pol_3_pct=0.0,
            pol_4_pct=0.0,
            pol_5_pct=100.0,
            hotel_count=5,
            hotel_pct=100.0,
            restaurant_count=0,
            restaurant_pct=0.0,
            attractive_count=0,
            attractive_pct=0.0,
            profile_text="Ajijic",
        )
        repo.upsert_destinations([dest_v1])
        repo.save(tmpdir, profile_build_id="build_v1")

        # Intentar guardar una versión 2 corrupta (forzando un fallo antes de commit)
        repo_v2 = LocalProfileRepository()
        dest_v2 = DestinationProfile(
            destination_id="dest_002",
            town_id="Tulum",
            town_name="Tulum",
            region="QuintanaRoo",
            region_name="Quintana Roo",
            n_reviews=10,
            polarity_mean=4.5,
            polarity_std=0.5,
            pol_1_pct=0.0,
            pol_2_pct=0.0,
            pol_3_pct=0.0,
            pol_4_pct=50.0,
            pol_5_pct=50.0,
            hotel_count=5,
            hotel_pct=50.0,
            restaurant_count=5,
            restaurant_pct=50.0,
            attractive_count=0,
            attractive_pct=0.0,
            profile_text="Tulum",
        )
        repo_v2.upsert_destinations([dest_v2])

        # Parchear temporalmente to_parquet para que falle a mitad del proceso
        with (
            patch.object(
                pd.DataFrame, "to_parquet", side_effect=OSError("Disco sin espacio")
            ),
            pytest.raises(OSError, match="Disco sin espacio"),
        ):
            repo_v2.save(tmpdir, profile_build_id="build_v2_fail")

        # Comprobar que no quedaron directorios staging huérfanos
        staging_dirs = list(Path(tmpdir).glob(".staging_*"))
        assert len(staging_dirs) == 0

        # Comprobar que el snapshot v1 original sigue 100% íntegro y legible
        repo_verify = LocalProfileRepository()
        repo_verify.load(tmpdir, require_manifest=True)
        assert repo_verify.active_profile_build_id == "build_v1"
        assert repo_verify.get_destination("dest_001") is not None
        assert repo_verify.get_destination("dest_002") is None


def test_local_snapshot_detection_mixed_or_corrupted_parquet():
    # Verifica que se detecten alteraciones o mezcla accidental de archivos parquet mediante manifest.json
    with tempfile.TemporaryDirectory() as tmpdir:
        repo = LocalProfileRepository()
        dest = DestinationProfile(
            destination_id="dest_001",
            town_id="Ajijic",
            town_name="Ajijic",
            region="Jalisco",
            region_name="Jalisco",
            n_reviews=5,
            polarity_mean=5.0,
            polarity_std=0.0,
            pol_1_pct=0.0,
            pol_2_pct=0.0,
            pol_3_pct=0.0,
            pol_4_pct=0.0,
            pol_5_pct=100.0,
            hotel_count=5,
            hotel_pct=100.0,
            restaurant_count=0,
            restaurant_pct=0.0,
            attractive_count=0,
            attractive_pct=0.0,
            profile_text="Ajijic",
        )
        repo.upsert_destinations([dest])
        repo.save(tmpdir, profile_build_id="build_v1")

        # Alterar manualmente el contenido del archivo de destinos para simular mezcla accidental
        dest_file = Path(tmpdir) / "data03_destinations.parquet"
        dest_tampered = pd.DataFrame(
            [dest.to_dict(), dest.to_dict()]
        )  # 2 filas en vez de 1
        dest_tampered.to_parquet(dest_file, index=False)

        # Cargar debe fallar con error descriptivo de corrupción
        repo_verify = LocalProfileRepository()
        with pytest.raises(
            ValueError, match="Corrupción detectada en snapshot|Discrepancia"
        ):
            repo_verify.load(tmpdir, require_manifest=True)


def test_two_stage_retriever_sqlite_auxiliary_index():
    # Verifica que TwoStageProfileRetriever soporte índices auxiliares SQLite de ultra baja latencia
    with tempfile.TemporaryDirectory() as tmpdir:
        import sqlite3

        db_path = Path(tmpdir) / "reviews_idx.sqlite"
        conn = sqlite3.connect(str(db_path))
        cur = conn.cursor()
        cur.execute(
            "CREATE TABLE reviews ("
            "doc_id TEXT PRIMARY KEY, "
            "town_id TEXT, "
            "town_name TEXT, "
            "region TEXT, "
            "type TEXT, "
            "type_es TEXT, "
            "polarity INTEGER, "
            "title TEXT, "
            "review TEXT, "
            "embedding_text TEXT, "
            "lang_guess TEXT"
            ")"
        )
        for i in range(5):
            cur.execute(
                "INSERT INTO reviews VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    f"doc_{i:03d}",
                    "Ajijic",
                    "Ajijic",
                    "Jalisco",
                    "Hotel",
                    "Hotel",
                    5,
                    f"Titulo {i}",
                    f"Texto {i}",
                    f"Texto {i}",
                    "es",
                ),
            )
        conn.commit()
        conn.close()

        repo = LocalProfileRepository()
        retriever = TwoStageProfileRetriever(profile_repo=repo, sqlite_path=db_path)

        # Solicitar en orden con missing
        found, missing = retriever.get_full_reviews(["doc_004", "doc_001", "doc_999"])
        assert len(found) == 2
        assert [r["doc_id"] for r in found] == ["doc_004", "doc_001"]
        assert missing == ["doc_999"]
        assert found[0]["review"] == "Texto 4"


def test_mongo_versioning_publish_and_control_atomic_mock():
    # Verifica la secuencia de publicación versionada en MongoProfileRepository con control document
    repo = MongoProfileRepository(uri="mongodb://localhost:27017")
    mock_client = MagicMock()
    mock_db = MagicMock()
    mock_col_dest = MagicMock()
    mock_col_feat = MagicMock()
    mock_col_ev = MagicMock()
    mock_col_ctrl = MagicMock()

    mock_col_dest.count_documents.return_value = 1
    mock_col_feat.count_documents.return_value = 1
    mock_col_ev.count_documents.return_value = 1
    mock_col_dest.distinct.return_value = ["dest_001"]
    mock_col_feat.distinct.return_value = ["build_v1#dest_001#cat:val"]

    repo._client = mock_client
    repo._db = mock_db
    repo._col_dest = mock_col_dest
    repo._col_feat = mock_col_feat
    repo._col_ev = mock_col_ev
    repo._col_control = mock_col_ctrl

    dest = DestinationProfile(
        destination_id="dest_001",
        town_id="Ajijic",
        town_name="Ajijic",
        region="Jalisco",
        region_name="Jalisco",
        n_reviews=5,
        polarity_mean=5.0,
        polarity_std=0.0,
        pol_1_pct=0.0,
        pol_2_pct=0.0,
        pol_3_pct=0.0,
        pol_4_pct=0.0,
        pol_5_pct=100.0,
        hotel_count=5,
        hotel_pct=100.0,
        restaurant_count=0,
        restaurant_pct=0.0,
        attractive_count=0,
        attractive_pct=0.0,
        profile_text="Ajijic",
    )
    feat = ProfileFeature(
        destination_id="dest_001",
        town_id="Ajijic",
        feature_id="cat:val",
        feature_category="cat",
        feature_value="val",
        extraction_method="rule_vocabulary_v1",
        affirmative_review_count=1,
        negated_review_count=0,
        ambiguous_review_count=0,
        selected_evidence_count=1,
        affirmative_prevalence=0.2,
        negated_prevalence=0.0,
        bayesian_prior=0.1,
        adjusted_score=0.2,
        support_status="low_support",
    )
    ev = ProfileEvidence(
        destination_id="dest_001",
        feature_id="cat:val",
        doc_id="d1",
        town_id="Ajijic",
        polarity=5,
        assertion="affirmed",
        matched_terms="val",
        text_snippet="val",
    )

    res = repo.publish_version(
        profile_build_id="build_v1",
        destinations=[dest],
        features=[feat],
        evidences=[ev],
    )

    assert res["status"] == "published"
    assert res["active_profile_build_id"] == "build_v1"
    # Comprobar actualización atómica de profile_control
    mock_col_ctrl.replace_one.assert_called_once()
    control_arg = mock_col_ctrl.replace_one.call_args[0]
    assert control_arg[0] == {"_id": "active_profile_version"}
    assert control_arg[1]["active_profile_build_id"] == "build_v1"


def test_mongo_versioning_failure_during_validation_leaves_active_untouched():
    # Verifica que si la validación falla (ej. clave foránea huérfana), no se actualice el documento de control
    repo = MongoProfileRepository(uri="mongodb://localhost:27017")
    mock_col_dest = MagicMock()
    mock_col_feat = MagicMock()
    mock_col_ev = MagicMock()
    mock_col_ctrl = MagicMock()

    mock_col_dest.count_documents.return_value = 1
    mock_col_feat.count_documents.return_value = 1
    mock_col_ev.count_documents.return_value = 0

    repo._db = MagicMock()
    repo._col_dest = mock_col_dest
    repo._col_feat = mock_col_feat
    repo._col_ev = mock_col_ev
    repo._col_control = mock_col_ctrl

    repo._active_build_id = "build_active_v1"

    dest = DestinationProfile(
        destination_id="dest_001",
        town_id="Ajijic",
        town_name="Ajijic",
        region="Jalisco",
        region_name="Jalisco",
        n_reviews=5,
        polarity_mean=5.0,
        polarity_std=0.0,
        pol_1_pct=0.0,
        pol_2_pct=0.0,
        pol_3_pct=0.0,
        pol_4_pct=0.0,
        pol_5_pct=100.0,
        hotel_count=5,
        hotel_pct=100.0,
        restaurant_count=0,
        restaurant_pct=0.0,
        attractive_count=0,
        attractive_pct=0.0,
        profile_text="Ajijic",
    )
    # Característica huérfana referenciando destino inexistente 'dest_unknown'
    feat_orphan = ProfileFeature(
        destination_id="dest_unknown",
        town_id="Ajijic",
        feature_id="cat:val",
        feature_category="cat",
        feature_value="val",
        extraction_method="rule_vocabulary_v1",
        affirmative_review_count=1,
        negated_review_count=0,
        ambiguous_review_count=0,
        selected_evidence_count=0,
        affirmative_prevalence=0.2,
        negated_prevalence=0.0,
        bayesian_prior=0.1,
        adjusted_score=0.2,
        support_status="low_support",
    )

    with pytest.raises(ValueError, match="Violación .* en Mongo|Violación referencial"):
        repo.publish_version(
            profile_build_id="build_v2_broken",
            destinations=[dest],
            features=[feat_orphan],
            evidences=[],
        )

    # Documento de control NUNCA debe haberse llamado
    mock_col_ctrl.replace_one.assert_not_called()
    assert repo.get_active_build_id() == "build_active_v1"


def test_mongo_versioning_failure_after_activation_during_cleanup():
    # Verifica que si la limpieza de versiones antiguas falla, la versión nueva continúe activa y se reporte warning
    repo = MongoProfileRepository(uri="mongodb://localhost:27017")
    mock_col_dest = MagicMock()
    mock_col_feat = MagicMock()
    mock_col_ev = MagicMock()
    mock_col_ctrl = MagicMock()

    mock_col_dest.count_documents.return_value = 1
    mock_col_feat.count_documents.return_value = 0
    mock_col_ev.count_documents.return_value = 0

    repo._db = MagicMock()
    repo._col_dest = mock_col_dest
    repo._col_feat = mock_col_feat
    repo._col_ev = mock_col_ev
    repo._col_control = mock_col_ctrl

    dest = DestinationProfile(
        destination_id="dest_001",
        town_id="Ajijic",
        town_name="Ajijic",
        region="Jalisco",
        region_name="Jalisco",
        n_reviews=5,
        polarity_mean=5.0,
        polarity_std=0.0,
        pol_1_pct=0.0,
        pol_2_pct=0.0,
        pol_3_pct=0.0,
        pol_4_pct=0.0,
        pol_5_pct=100.0,
        hotel_count=5,
        hotel_pct=100.0,
        restaurant_count=0,
        restaurant_pct=0.0,
        attractive_count=0,
        attractive_pct=0.0,
        profile_text="Ajijic",
    )

    # Simular fallo en delete_many durante cleanup
    mock_col_feat.delete_many.side_effect = RuntimeError(
        "Fallo de red en borrado secundario"
    )

    res = repo.publish_version(
        profile_build_id="build_v3_clean_err",
        destinations=[dest],
        features=[],
        evidences=[],
    )

    # Debe reportar publicado pero con warning de cleanup
    assert res["status"] == "published"
    assert res["active_profile_build_id"] == "build_v3_clean_err"
    assert "Fallo de red" in res["cleanup_warning"]
    assert repo.get_active_build_id() == "build_v3_clean_err"


def test_mongo_versioning_idempotent_rerun():
    # Verifica que re-ejecutar la publicación del mismo build_id sea seguro e idempotente
    repo = MongoProfileRepository(uri="mongodb://localhost:27017")
    mock_col_dest = MagicMock()
    mock_col_feat = MagicMock()
    mock_col_ev = MagicMock()
    mock_col_ctrl = MagicMock()

    mock_col_dest.count_documents.return_value = 1
    mock_col_feat.count_documents.return_value = 0
    mock_col_ev.count_documents.return_value = 0

    repo._db = MagicMock()
    repo._col_dest = mock_col_dest
    repo._col_feat = mock_col_feat
    repo._col_ev = mock_col_ev
    repo._col_control = mock_col_ctrl

    dest = DestinationProfile(
        destination_id="dest_001",
        town_id="Ajijic",
        town_name="Ajijic",
        region="Jalisco",
        region_name="Jalisco",
        n_reviews=5,
        polarity_mean=5.0,
        polarity_std=0.0,
        pol_1_pct=0.0,
        pol_2_pct=0.0,
        pol_3_pct=0.0,
        pol_4_pct=0.0,
        pol_5_pct=100.0,
        hotel_count=5,
        hotel_pct=100.0,
        restaurant_count=0,
        restaurant_pct=0.0,
        attractive_count=0,
        attractive_pct=0.0,
        profile_text="Ajijic",
    )

    # Ejecución 1
    res1 = repo.publish_version(
        profile_build_id="build_stable",
        destinations=[dest],
        features=[],
        evidences=[],
    )
    # Ejecución 2 (re-run idéntico)
    res2 = repo.publish_version(
        profile_build_id="build_stable",
        destinations=[dest],
        features=[],
        evidences=[],
    )

    assert res1["status"] == "published"
    assert res2["status"] == "published"
    assert res1["active_profile_build_id"] == res2["active_profile_build_id"]


def test_mongo_versioning_fewer_features_and_reader_pinned_isolation():
    # Verifica que publicar una versión con menos características no filtre registros obsoletos y que el pineo funcione
    repo = MongoProfileRepository(uri="mongodb://localhost:27017")
    mock_col_dest = MagicMock()
    mock_col_feat = MagicMock()
    mock_col_ev = MagicMock()
    mock_col_ctrl = MagicMock()

    repo._db = MagicMock()
    repo._col_dest = mock_col_dest
    repo._col_feat = mock_col_feat
    repo._col_ev = mock_col_ev
    repo._col_control = mock_col_ctrl

    # Simular comportamiento de cursor según query en mock_col_feat
    def mock_find(query, *args, **kwargs):
        cursor_mock = MagicMock()
        b_id = query.get("profile_build_id")
        if b_id == "build_v1":
            cursor_mock.sort.return_value = [
                {
                    "_id": "build_v1#dest_001#f1",
                    "destination_id": "dest_001",
                    "town_id": "Ajijic",
                    "feature_id": "f1",
                    "feature_category": "c",
                    "feature_value": "v1",
                    "extraction_method": "rule_vocabulary_v1",
                    "affirmative_review_count": 1,
                    "negated_review_count": 0,
                    "ambiguous_review_count": 0,
                    "selected_evidence_count": 0,
                    "affirmative_prevalence": 0.5,
                    "negated_prevalence": 0.0,
                    "bayesian_prior": 0.1,
                    "adjusted_score": 0.5,
                    "support_status": "supported",
                },
                {
                    "_id": "build_v1#dest_001#f2",
                    "destination_id": "dest_001",
                    "town_id": "Ajijic",
                    "feature_id": "f2",
                    "feature_category": "c",
                    "feature_value": "v2",
                    "extraction_method": "rule_vocabulary_v1",
                    "affirmative_review_count": 1,
                    "negated_review_count": 0,
                    "ambiguous_review_count": 0,
                    "selected_evidence_count": 0,
                    "affirmative_prevalence": 0.5,
                    "negated_prevalence": 0.0,
                    "bayesian_prior": 0.1,
                    "adjusted_score": 0.5,
                    "support_status": "supported",
                },
            ]
        elif b_id == "build_v2":
            # build_v2 tiene únicamente f1 (menos características)
            cursor_mock.sort.return_value = [
                {
                    "_id": "build_v2#dest_001#f1",
                    "destination_id": "dest_001",
                    "town_id": "Ajijic",
                    "feature_id": "f1",
                    "feature_category": "c",
                    "feature_value": "v1",
                    "extraction_method": "rule_vocabulary_v1",
                    "affirmative_review_count": 1,
                    "negated_review_count": 0,
                    "ambiguous_review_count": 0,
                    "selected_evidence_count": 0,
                    "affirmative_prevalence": 0.5,
                    "negated_prevalence": 0.0,
                    "bayesian_prior": 0.1,
                    "adjusted_score": 0.5,
                    "support_status": "supported",
                }
            ]
        else:
            cursor_mock.sort.return_value = []
        return cursor_mock

    mock_col_feat.find.side_effect = mock_find

    # 1. Lector pinea build_v1
    repo.set_pinned_build_id("build_v1")
    feats_v1 = repo.get_features("dest_001")
    assert len(feats_v1) == 2

    # 2. Sistema activa build_v2
    repo.set_pinned_build_id(None)
    repo._active_build_id = "build_v2"
    feats_v2 = repo.get_features("dest_001")
    assert len(feats_v2) == 1
    assert feats_v2[0].feature_id == "f1"


# FASE 5.4: Extracción Título + Reseña sin Doble Conteo y Manejo de Ausentes

def test_aspect_extractor_title_and_review_no_double_count():
    extractor = AspectExtractor()

    # Caso 1: Aspecto presente solo en el título
    s1 = extractor.extract_review_features(text="El servicio fue rápido y amable.", title="Hermosa playa y mar cristalino")
    assert "paisaje:playa" in s1
    assert s1["paisaje:playa"].assertion == "affirmed"
    assert "playa" in s1["paisaje:playa"].primary_term

    # Caso 2: Aspecto presente solo en la reseña
    s2 = extractor.extract_review_features(text="Disfrutamos de la playa y el sol.", title="Gran fin de semana")
    assert "paisaje:playa" in s2
    assert s2["paisaje:playa"].assertion == "affirmed"

    # Caso 3: Aspecto presente simultáneamente en título y reseña -> 1 solo registro de resumen
    s3 = extractor.extract_review_features(text="La playa estaba limpia y hermosa.", title="Hotel frente a la playa")
    assert "paisaje:playa" in s3
    assert s3["paisaje:playa"].assertion == "affirmed"
    # matches debe contener las dos menciones pero el resumen para el documento es único
    assert len(s3["paisaje:playa"].matches) >= 2


def test_two_stage_retriever_missing_doc_ids():
    from pipeline.indexing.schema import DestinationProfile, ProfileFeature, ProfileEvidence
    from backend.infrastructure.two_stage_retriever import TwoStageProfileRetriever
    from backend.infrastructure.profile_repository import LocalProfileRepository

    repo = LocalProfileRepository()
    dest = DestinationProfile(
        destination_id="dest_001",
        town_id="Tulum",
        town_name="Tulum",
        region="QuintanaRoo",
        region_name="Quintana Roo",
        n_reviews=100,
        polarity_mean=4.5,
        polarity_std=0.5,
        pol_1_pct=0.0,
        pol_2_pct=0.0,
        pol_3_pct=0.0,
        pol_4_pct=50.0,
        pol_5_pct=50.0,
        hotel_count=50,
        hotel_pct=50.0,
        restaurant_count=50,
        restaurant_pct=50.0,
        attractive_count=0,
        attractive_pct=0.0,
        other_count=0,
        other_pct=0.0,
        profile_text="Perfil de Tulum",
        contract_version="1.2.0",
    )
    repo.upsert_destinations([dest])

    feat = ProfileFeature(
        destination_id="dest_001",
        town_id="Tulum",
        feature_id="paisaje:playa",
        feature_category="paisaje",
        feature_value="playa",
        extraction_method="rule_vocabulary_v1",
        affirmative_review_count=10,
        negated_review_count=0,
        ambiguous_review_count=0,
        selected_evidence_count=1,
        affirmative_prevalence=0.1,
        negated_prevalence=0.0,
        bayesian_prior=0.05,
        adjusted_score=0.85,
        support_status="supported",
    )
    repo.upsert_features([feat])

    ev = ProfileEvidence(
        destination_id="dest_001",
        feature_id="paisaje:playa",
        doc_id="doc_inexistente_123",
        town_id="Tulum",
        polarity=5,
        assertion="affirmed",
        matched_terms="playa",
        text_snippet="Hermosa playa",
        source_language="es",
    )
    repo.upsert_evidences([ev])

    # DataFrame vacío para simular ausencia física de la reseña
    docs_empty = pd.DataFrame(columns=["doc_id", "town_id", "town_name", "region", "type", "type_es", "polarity", "title", "review", "embedding_text", "lang_guess"])
    retriever = TwoStageProfileRetriever(profile_repo=repo, destination_vector_store=None, docs_df_or_path=docs_empty)

    # 1. Sin raise_on_missing_reviews: captura missing_doc_ids sin lanzar excepción
    res = retriever.retrieve_structured_profile("dest_001", include_full_reviews=True, raise_on_missing_reviews=False)
    assert len(res.full_reviews) == 0
    assert "doc_inexistente_123" in res.missing_doc_ids

    # 2. Con raise_on_missing_reviews=True: lanza KeyError explicativo
    with pytest.raises(KeyError, match="No se encontraron reseñas completas"):
        retriever.retrieve_structured_profile("dest_001", include_full_reviews=True, raise_on_missing_reviews=True)
