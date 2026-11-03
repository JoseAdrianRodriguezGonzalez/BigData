import pytest
import pandas as pd
import numpy as np

from pipeline.preprocessing.documents.town_map import OFFICIAL_TOWN_NAMES, OFFICIAL_TOWN_REGIONS, REGION_MAP_ES
from pipeline.preprocessing.documents.text_builder import build_embedding_text
from pipeline.preprocessing.documents.keys import compute_doc_id, generate_doc_ids
from pipeline.preprocessing.documents.chunker import chunk_text
from pipeline.preprocessing.documents.validate import validate_docs
from pipeline.preprocessing.documents.config import TYPE_MAP


def test_official_town_names_count():
    # Verifica que existan exactamente los 40 pueblos mágicos en el mapeo
    assert len(OFFICIAL_TOWN_NAMES) == 40
    for town_id, town_name in OFFICIAL_TOWN_NAMES.items():
        assert len(town_id) > 0
        assert len(town_name) > 0
        # Verificar que pueblos compuestos lleven mayúsculas y acentos correctos
        if "Patzcuaro" in town_id:
            assert town_name == "Pátzcuaro"
        if "Teotihuacan" in town_id:
            assert town_name == "Teotihuacán"


def test_type_map_es():
    # Verifica la traducción de categorías turísticas al español
    assert TYPE_MAP["Hotel"] == "Hotel"
    assert TYPE_MAP["Restaurant"] == "Restaurante"
    assert TYPE_MAP["Attractive"] == "Atractivo"


def test_region_map_es():
    # Verifica el mapeo explícito de las 19 regiones a nombres legibles en español
    assert len(REGION_MAP_ES) == 19
    assert REGION_MAP_ES["Baja_CaliforniaSur"] == "Baja California Sur"
    assert REGION_MAP_ES["QuintanaRoo"] == "Quintana Roo"
    assert REGION_MAP_ES["Estado_de_Mexico"] == "Estado de México"
    assert REGION_MAP_ES["San_Luis_Potosi"] == "San Luis Potosí"
    assert REGION_MAP_ES["Yucatan"] == "Yucatán"


def test_text_builder_branches():
    # 1. Rama missing_title
    t1, b1 = build_embedding_text("", "Una reseña sin título.")
    assert t1 == "Una reseña sin título."
    assert b1 == "missing_title"

    # 2. Rama title_is_prefix
    t2, b2 = build_embedding_text(
        "Excelente hotel", "Excelente hotel con gran servicio."
    )
    assert t2 == "Excelente hotel con gran servicio."
    assert b2 == "title_is_prefix"

    # Insensible a mayúsculas
    t2b, b2b = build_embedding_text(
        "EXCELENTE HOTEL", "Excelente hotel con gran servicio."
    )
    assert t2b == "Excelente hotel con gran servicio."
    assert b2b == "title_is_prefix"

    # 3. Rama title_ends_punct
    t3, b3 = build_embedding_text("¡Hermoso lugar!", "Nos encantó la comida.")
    assert t3 == "¡Hermoso lugar! Nos encantó la comida."
    assert b3 == "title_ends_punct"

    t3b, b3b = build_embedding_text("Increíble...", "Volveremos pronto.")
    assert t3b == "Increíble... Volveremos pronto."
    assert b3b == "title_ends_punct"

    # 4. Rama default_joined
    t4, b4 = build_embedding_text("Buen servicio", "La comida estuvo deliciosa.")
    assert t4 == "Buen servicio. La comida estuvo deliciosa."
    assert b4 == "default_joined"


def test_compute_doc_id_stability_and_invariance():
    # Verifica determinismo y estabilidad del hash SHA-1 de 16 hex
    id1 = compute_doc_id("Tulum", "Hotel", "Excelente experiencia en la playa.")
    id2 = compute_doc_id("Tulum", "Hotel", "Excelente experiencia en la playa.")
    assert id1 == id2
    assert len(id1) == 16
    assert all(c in "0123456789abcdef" for c in id1)

    # Sensible a cambios en campos clave
    id_diff_town = compute_doc_id(
        "Bacalar", "Hotel", "Excelente experiencia en la playa."
    )
    assert id1 != id_diff_town

    id_diff_type = compute_doc_id(
        "Tulum", "Restaurant", "Excelente experiencia en la playa."
    )
    assert id1 != id_diff_type


def test_generate_doc_ids_order_invariance():
    # Invarianza al reordenar filas
    df_sample = pd.DataFrame(
        {
            "Town": ["Tulum", "Bacalar", "Valladolid"],
            "Type": ["Hotel", "Restaurant", "Attractive"],
            "review_clean": ["Reseña A", "Reseña B", "Reseña C"],
        }
    )

    ids_orig, _ = generate_doc_ids(df_sample)

    # Reordenar filas
    df_reordered = df_sample.iloc[[2, 0, 1]].reset_index(drop=True)
    ids_reord, _ = generate_doc_ids(df_reordered)

    # Cada fila debe conservar exactamente el mismo doc_id
    assert ids_reord.iloc[1] == ids_orig.iloc[0]  # Tulum
    assert ids_reord.iloc[2] == ids_orig.iloc[1]  # Bacalar
    assert ids_reord.iloc[0] == ids_orig.iloc[2]  # Valladolid


def test_chunk_text():
    # Texto corto (<= max_words)
    short_text = "Uno dos tres cuatro cinco."
    c_short = chunk_text(short_text, max_words=10, overlap_words=2)
    assert len(c_short) == 1
    assert c_short[0] == short_text

    # Texto largo con solapamiento
    words = [f"palabra_{i}" for i in range(50)]
    long_text = " ".join(words)
    chunks = chunk_text(long_text, max_words=20, overlap_words=5)
    assert len(chunks) > 1
    # Verificar solapamiento: fin del chunk 0 debe aparecer al inicio del chunk 1
    ch0_words = chunks[0].split()
    ch1_words = chunks[1].split()
    assert ch0_words[-5:] == ch1_words[:5]


def test_validate_docs_passes_on_valid_data():
    # Crea un DataFrame mínimo válido
    df_valid = pd.DataFrame(
        {
            "vector_row": np.arange(40, dtype=np.int64),
            "doc_id": [f"{i:016x}" for i in range(40)],
            "raw_row": np.arange(40, dtype=np.int64),
"town_id": list(OFFICIAL_TOWN_NAMES.keys()),
            "town_name": list(OFFICIAL_TOWN_NAMES.values()),
            "region": [OFFICIAL_TOWN_REGIONS[t] for t in OFFICIAL_TOWN_NAMES.keys()],
            "region_name": [REGION_MAP_ES[OFFICIAL_TOWN_REGIONS[t]] for t in OFFICIAL_TOWN_NAMES.keys()],
            "type": ["Hotel"] * 40,
            "type_es": ["Hotel"] * 40,
            "polarity": np.array([5] * 40, dtype=np.int8),
            "title": ["Título"] * 40,
            "title_orig": ["Título"] * 40,
            "review": ["Reseña"] * 40,
            "review_orig": ["Reseña"] * 40,
            "translated": np.array([False] * 40, dtype=bool),
            "embedding_text": ["Título. Reseña"] * 40,
            "n_chars": [14] * 40,
            "n_words": [2] * 40,
            "title_missing": [False] * 40,
            "review_short": [False] * 40,
            "label_conflict": [False] * 40,
            "lang_guess": ["es"] * 40,
        }
    )

    # Debe pasar sin lanzar excepciones
    validate_docs(df_valid, expected_count=40)


def test_validate_docs_fails_on_corrupt_data():
    df_valid = pd.DataFrame(
        {
            "vector_row": np.arange(40, dtype=np.int64),
            "doc_id": [f"{i:016x}" for i in range(40)],
            "raw_row": np.arange(40, dtype=np.int64),
"town_id": list(OFFICIAL_TOWN_NAMES.keys()),
            "town_name": list(OFFICIAL_TOWN_NAMES.values()),
            "region": [OFFICIAL_TOWN_REGIONS[t] for t in OFFICIAL_TOWN_NAMES.keys()],
            "region_name": [REGION_MAP_ES[OFFICIAL_TOWN_REGIONS[t]] for t in OFFICIAL_TOWN_NAMES.keys()],
            "type": ["Hotel"] * 40,
            "type_es": ["Hotel"] * 40,
            "polarity": np.array([5] * 40, dtype=np.int8),
            "title": ["Título"] * 40,
            "title_orig": ["Título"] * 40,
            "review": ["Reseña"] * 40,
            "review_orig": ["Reseña"] * 40,
            "translated": np.array([False] * 40, dtype=bool),
            "embedding_text": ["Título. Reseña"] * 40,
            "n_chars": [14] * 40,
            "n_words": [2] * 40,
            "title_missing": [False] * 40,
            "review_short": [False] * 40,
            "label_conflict": [False] * 40,
            "lang_guess": ["es"] * 40,
        }
    )

    # 1. Falla por columna faltante
    df_missing_col = df_valid.drop(columns=["polarity"])
    with pytest.raises(ValueError, match="Faltan columnas requeridas"):
        validate_docs(df_missing_col, expected_count=40)

    # 2. Falla por nulos
    df_null = df_valid.copy()
    df_null.loc[0, "town_name"] = None
    with pytest.raises(ValueError, match="Valores nulos prohibidos"):
        validate_docs(df_null, expected_count=40)

    # 3. Falla por doc_id duplicado
    df_dup_id = df_valid.copy()
    df_dup_id.loc[1, "doc_id"] = df_dup_id.loc[0, "doc_id"]
    with pytest.raises(ValueError, match="Invariante de unicidad violado"):
        validate_docs(df_dup_id, expected_count=40)

    # 4. Falla por polaridad fuera de rango
    df_bad_pol = df_valid.copy()
    df_bad_pol.loc[0, "polarity"] = np.int8(6)
    with pytest.raises(ValueError, match="Valores de polaridad fuera de rango"):
        validate_docs(df_bad_pol, expected_count=40)

    # 5. Falla por inconsistencia entre region y region_name
    df_bad_reg = df_valid.copy()
    df_bad_reg.loc[0, "region_name"] = "RegionFalsa"
    with pytest.raises(ValueError, match="Inconsistencia entre region y region_name"):
        validate_docs(df_bad_reg, expected_count=40)

    # 6. Falla por raw_row no estrictamente creciente
    df_bad_raw = df_valid.copy()
    df_bad_raw.loc[1, "raw_row"] = df_bad_raw.loc[0, "raw_row"]
    with pytest.raises(ValueError, match="raw_row debe ser estrictamente creciente"):
        validate_docs(df_bad_raw, expected_count=40)

    # 7. Falla por raw_row no entero
    df_bad_raw_type = df_valid.copy()
    df_bad_raw_type["raw_row"] = df_bad_raw_type["raw_row"].astype(str)
    with pytest.raises(ValueError, match="raw_row debe ser de tipo entero"):
        validate_docs(df_bad_raw_type, expected_count=40)

    # 8. Falla por polaridad no int8
    df_bad_pol_type = df_valid.copy()
    df_bad_pol_type["polarity"] = df_bad_pol_type["polarity"].astype(np.int64)
    with pytest.raises(
        ValueError, match="Tipo de polaridad debe ser estrictamente int8"
    ):
        validate_docs(df_bad_pol_type, expected_count=40)

    # 9. Falla por tipo booleano no estricto
    df_bad_bool = df_valid.copy()
    df_bad_bool["translated"] = df_bad_bool["translated"].astype(int)
    with pytest.raises(ValueError, match="debe ser booleana"):
        validate_docs(df_bad_bool, expected_count=40)

    # 10. Falla por inconsistencia en n_chars
    df_bad_chars = df_valid.copy()
    df_bad_chars.loc[0, "n_chars"] = 999
    with pytest.raises(ValueError, match="Inconsistencia en n_chars"):
        validate_docs(df_bad_chars, expected_count=40)

    # 11. Falla por inconsistencia en n_words
    df_bad_words = df_valid.copy()
    df_bad_words.loc[0, "n_words"] = 999
    with pytest.raises(ValueError, match="Inconsistencia en n_words"):
        validate_docs(df_bad_words, expected_count=40)

    # 12. Falla por review vacía
    df_bad_review = df_valid.copy()
    df_bad_review.loc[0, "review"] = "   "
    with pytest.raises(ValueError, match="Campo review vacío"):
        validate_docs(df_bad_review, expected_count=40)

    # 13. Falla por embedding_text vacío
    df_bad_emb = df_valid.copy()
    df_bad_emb.loc[0, "embedding_text"] = ""
    df_bad_emb.loc[0, "n_chars"] = 0
    df_bad_emb.loc[0, "n_words"] = 0
    with pytest.raises(ValueError, match="embedding_text vacío"):
        validate_docs(df_bad_emb, expected_count=40)

    # 14. Falla por inconsistencia entre title y title_missing
    df_bad_title_miss = df_valid.copy()
    df_bad_title_miss.loc[0, "title"] = "Hay un título"
    df_bad_title_miss.loc[0, "title_missing"] = True
    with pytest.raises(ValueError, match="Inconsistencia en title_missing"):
        validate_docs(df_bad_title_miss, expected_count=40)

    # 15. Falla por lang_guess fuera del dominio oficial ('es', 'en')
    df_bad_lang = df_valid.copy()
    df_bad_lang.loc[0, "lang_guess"] = "fr"
    with pytest.raises(ValueError, match="fuera del dominio oficial"):
        validate_docs(df_bad_lang, expected_count=40)


def test_translations_integration_and_invariance():
    # Verifica invarianza de docs_hash y consistencia de textos traducidos
    from pipeline.preprocessing.documents.config import OUTPUT_DOCS_PATH
    import hashlib
    import re

    if not OUTPUT_DOCS_PATH.exists():
        pytest.skip("data03_docs.parquet no generado")

    df = pd.read_parquet(OUTPUT_DOCS_PATH)
    assert len(df) == 207834

    # 1. Total traducidas exactamente 261
    assert df["translated"].sum() == 261
    assert (df["lang_guess"] == "en").sum() == 261
    assert (df["lang_guess"] == "es").sum() == 207573

    # 2. Invarianza estricta de docs_hash
    computed_docs_hash = hashlib.sha1(
        "".join(df["doc_id"].tolist()).encode("utf-8")
    ).hexdigest()
    assert computed_docs_hash == "b3da599c3de2b08fd4685638ba7352431b3cb987"

    # 3. texts_hash refleja textos en espanol
    computed_texts_hash = hashlib.sha1(
        "".join(df["embedding_text"].tolist()).encode("utf-8")
    ).hexdigest()
    assert computed_texts_hash == "6589c2d83b4135fef5a59a00e059fc3c918b526f"

    # 4. translated == True implica modificacion textual
    tr_subset = df[df["translated"]]
    modified_count = (tr_subset["review"] != tr_subset["review_orig"]).sum()
    assert modified_count == len(tr_subset)

    # 5. Resenas traducidas no tienen palabras exclusivas inglesas dominantes
    word_pat = re.compile(r"\b[a-zA-ZáéíóúÁÉÍÓÚüÜñÑ']+\b")
    func_en = {"the", "and", "with", "this", "that"}
    func_es = {"el", "la", "los", "las", "de", "en", "y", "que", "con"}
    for _, row in tr_subset.iterrows():
        tokens = [w.lower() for w in word_pat.findall(row["review"])]
        c_en = sum(1 for w in tokens if w in func_en)
        c_es = sum(1 for w in tokens if w in func_es)
        # El espanol debe superar o igualar al ingles en las resenas traducidas
        assert c_es >= c_en or c_en == 0


# FASE 5.4: Validación Geográfica y Extracción Documental (DATA-03)

def test_official_town_regions_mapping():
    assert len(OFFICIAL_TOWN_REGIONS) == 40
    # Comprobar correspondencia biunívoca con OFFICIAL_TOWN_NAMES
    assert set(OFFICIAL_TOWN_REGIONS.keys()) == set(OFFICIAL_TOWN_NAMES.keys())
    # Comprobar que todas las regiones mapeadas existan en REGION_MAP_ES
    for town_id, region in OFFICIAL_TOWN_REGIONS.items():
        assert region in REGION_MAP_ES
        assert len(region) > 0


def test_build_town_map_catalog_lookup():
    from pipeline.preprocessing.documents.town_map import build_town_map
    # Crear un DataFrame donde un pueblo tiene reseñas con región errónea en minoría
    df_records = []
    for t in sorted(OFFICIAL_TOWN_NAMES.keys()):
        df_records.append({"Town": t, "Region": OFFICIAL_TOWN_REGIONS[t]})
    # Agregar una fila conflictiva con región falsa para Ajijic
    df_records.append({"Town": "Ajijic", "Region": "Sonora"})
    df = pd.DataFrame(df_records)

    df_map = build_town_map(df)
    assert len(df_map) == 40
    ajijic_row = df_map[df_map["town_id"] == "Ajijic"].iloc[0]
    # Debe resolver hacia Jalisco por catálogo canónico y reportar ambigüedad
    assert ajijic_row["region"] == "Jalisco"
    assert bool(ajijic_row["region_ambiguous"]) is True


# FASE 5.5: Verificación de Integridad de los 8 Artefactos de DATA-03

def test_validate_data03_artifacts_for_skip_missing_file():
    from pathlib import Path
    import tempfile
    from pipeline.run_all import validate_data03_artifacts_for_skip

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_p = Path(tmpdir)
        # Si no existen los archivos obligatorios, debe retornar False
        assert validate_data03_artifacts_for_skip(
            docs_path=tmp_p / "docs.parquet",
            stats_path=tmp_p / "stats.parquet",
            town_map_path=tmp_p / "town_map.csv",
            dest_path=tmp_p / "dest.parquet",
            features_path=tmp_p / "feat.parquet",
            evidence_path=tmp_p / "ev.parquet",
            json_path=tmp_p / "dest.json",
            manifest_path=tmp_p / "manifest.json",
        ) is False


def test_validate_data03_artifacts_for_skip_corrupt_manifest():
    from pathlib import Path
    import tempfile
    from pipeline.run_all import validate_data03_artifacts_for_skip

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_p = Path(tmpdir)
        for f in ["docs.parquet", "stats.parquet", "town_map.csv", "dest.parquet", "feat.parquet", "ev.parquet", "dest.json"]:
            (tmp_p / f).write_text("dummy", encoding="utf-8")

        man_p = tmp_p / "manifest.json"
        man_p.write_text("{corrupt json", encoding="utf-8")

        assert validate_data03_artifacts_for_skip(
            docs_path=tmp_p / "docs.parquet",
            stats_path=tmp_p / "stats.parquet",
            town_map_path=tmp_p / "town_map.csv",
            dest_path=tmp_p / "dest.parquet",
            features_path=tmp_p / "feat.parquet",
            evidence_path=tmp_p / "ev.parquet",
            json_path=tmp_p / "dest.json",
            manifest_path=man_p,
        ) is False


def test_validate_data03_artifacts_for_skip_ontology_mismatch():
    import json
    from pathlib import Path
    import tempfile
    from pipeline.run_all import validate_data03_artifacts_for_skip

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_p = Path(tmpdir)
        for f in ["docs.parquet", "stats.parquet", "town_map.csv", "dest.parquet", "feat.parquet", "ev.parquet", "dest.json"]:
            (tmp_p / f).write_text("dummy", encoding="utf-8")

        man_p = tmp_p / "manifest.json"
        manifest_payload = {
            "profile_build_id": "test_id",
            "contract_version": "1.3.0",
            "ontology_version": "1.1.0", # Versión incorrecta
            "ontology_file_sha256": "fake_hash",
            "counts": {"destinations": 40, "features": 1360, "evidence": 100},
            "hashes": {},
        }
        man_p.write_text(json.dumps(manifest_payload), encoding="utf-8")

        assert validate_data03_artifacts_for_skip(
            docs_path=tmp_p / "docs.parquet",
            stats_path=tmp_p / "stats.parquet",
            town_map_path=tmp_p / "town_map.csv",
            dest_path=tmp_p / "dest.parquet",
            features_path=tmp_p / "feat.parquet",
            evidence_path=tmp_p / "ev.parquet",
            json_path=tmp_p / "dest.json",
            manifest_path=man_p,
        ) is False



def test_validate_data03_artifacts_for_skip_corrupt_parquet():
    import json
    from pathlib import Path
    import tempfile
    from pipeline.run_all import validate_data03_artifacts_for_skip
    from pipeline.feature_extraction.ontology_loader import DEFAULT_ONTOLOGY_PATH
    import hashlib

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_p = Path(tmpdir)
        for f in ["docs.parquet", "stats.parquet", "town_map.csv", "dest.parquet", "feat.parquet", "ev.parquet", "dest.json"]:
            (tmp_p / f).write_bytes(b"corrupted parquet data")

        ont_hash = hashlib.sha256(DEFAULT_ONTOLOGY_PATH.read_bytes()).hexdigest()
        man_p = tmp_p / "manifest.json"
        manifest_payload = {
            "profile_build_id": "test_id",
            "contract_version": "1.2.0",
            "ontology_version": "1.2.0",
            "ontology_file_sha256": ont_hash,
            "counts": {"destinations": 40, "features": 1360, "evidence": 100},
            "hashes": {},
        }
        man_p.write_text(json.dumps(manifest_payload), encoding="utf-8")

        assert validate_data03_artifacts_for_skip(
            docs_path=tmp_p / "docs.parquet",
            stats_path=tmp_p / "stats.parquet",
            town_map_path=tmp_p / "town_map.csv",
            dest_path=tmp_p / "dest.parquet",
            features_path=tmp_p / "feat.parquet",
            evidence_path=tmp_p / "ev.parquet",
            json_path=tmp_p / "dest.json",
            manifest_path=man_p,
        ) is False


def test_validate_data03_artifacts_for_skip_wrong_dest_count():
    import json
    from pathlib import Path
    import tempfile
    import pandas as pd
    from pipeline.run_all import validate_data03_artifacts_for_skip
    from pipeline.feature_extraction.ontology_loader import DEFAULT_ONTOLOGY_PATH
    import hashlib

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_p = Path(tmpdir)
        for f in ["docs.parquet", "stats.parquet", "town_map.csv", "feat.parquet", "ev.parquet", "dest.json"]:
            (tmp_p / f).write_text("dummy", encoding="utf-8")

        # destinations with only 39 rows
        df_39 = pd.DataFrame({"destination_id": [f"dest_{i:03d}" for i in range(39)]})
        dest_p = tmp_p / "dest.parquet"
        df_39.to_parquet(dest_p)
        pd.DataFrame().to_parquet(tmp_p / "feat.parquet")
        pd.DataFrame().to_parquet(tmp_p / "ev.parquet")

        ont_hash = hashlib.sha256(DEFAULT_ONTOLOGY_PATH.read_bytes()).hexdigest()
        man_p = tmp_p / "manifest.json"
        manifest_payload = {
            "profile_build_id": "test_id",
            "contract_version": "1.2.0",
            "ontology_version": "1.2.0",
            "ontology_file_sha256": ont_hash,
            "counts": {"destinations": 39, "features": 0, "evidence": 0},
            "hashes": {},
        }
        man_p.write_text(json.dumps(manifest_payload), encoding="utf-8")

        assert validate_data03_artifacts_for_skip(
            docs_path=tmp_p / "docs.parquet",
            stats_path=tmp_p / "stats.parquet",
            town_map_path=tmp_p / "town_map.csv",
            dest_path=dest_p,
            features_path=tmp_p / "feat.parquet",
            evidence_path=tmp_p / "ev.parquet",
            json_path=tmp_p / "dest.json",
            manifest_path=man_p,
        ) is False
