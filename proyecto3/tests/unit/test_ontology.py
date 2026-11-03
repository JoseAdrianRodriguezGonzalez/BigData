import json
from pathlib import Path
import pytest

from pipeline.feature_extraction.aspect_extractor import (
    DEFAULT_TAXONOMY,
    AspectExtractor,
)
from pipeline.feature_extraction.ontology_loader import (
    DestinationOntology,
    load_ontology,
)

OFFICIAL_34_FEATURE_IDS = {
    # clima (4)
    "clima:calido",
    "clima:tropical",
    "clima:templado",
    "clima:frio",
    # paisaje (7)
    "paisaje:costa",
    "paisaje:playa",
    "paisaje:selva",
    "paisaje:cenotes",
    "paisaje:montana",
    "paisaje:bosque",
    "paisaje:desierto",
    # actividades (7)
    "actividades:aventura",
    "actividades:ecoturismo",
    "actividades:descanso",
    "actividades:wellness",
    "actividades:arqueologia",
    "actividades:historia",
    "actividades:vida_nocturna",
    # gastronomia (4)
    "gastronomia:mariscos",
    "gastronomia:comida_tradicional",
    "gastronomia:bebidas",
    "gastronomia:cafe",
    # arquitectura (4)
    "arquitectura:colonial",
    "arquitectura:prehispanica",
    "arquitectura:rustica",
    "arquitectura:minera",
    # tranquilidad (3)
    "tranquilidad:ambiente_apacible",
    "tranquilidad:concurrido",
    "tranquilidad:fiesta",
    # accesibilidad (5)
    "accesibilidad:caminable",
    "accesibilidad:centrico",
    "accesibilidad:lejano",
    "accesibilidad:vehiculo_necesario",
    "accesibilidad:ferry",
}


def test_ontology_load_and_metadata():
    # Verifica que la ontología se cargue correctamente con sus metadatos normativos
    ont = load_ontology()
    assert ont.ontology_version in ("1.0.0", "1.1.0", "1.2.0")
    assert "Ontología Semántica de Perfiles" in ont.metadata["ontology_name"]
    assert ont.metadata["target_corpus"]["official_destinations_count"] == 40
    assert ont.metadata["target_corpus"]["total_clean_reviews_count"] == 207834

    # Secciones requeridas presentes
    assert len(ont.entities) >= 3
    assert "Destination" in ont.entities
    assert "Review" in ont.entities
    assert "Evidence" in ont.entities
    assert "Feature" in ont.entities

    assert len(ont.categories) == 7
    assert len(ont.concepts) == 34
    assert len(ont.candidate_extensions) >= 1
    assert len(ont.relations) >= 5
    assert len(ont.assertion_taxonomy) == 3
    assert len(ont.epistemic_policy) == 3


def test_ontology_concept_identifier_uniqueness_and_stability():
    # Verifica que los identificadores de conceptos sean únicos y pertenezcan a categorías válidas
    ont = load_ontology()
    errors = ont.validate()
    assert errors == [], f"Errores en validación de ontología: {errors}"

    feature_ids = set()
    concept_ids = set()
    for c in ont.list_concepts(status=None):
        f_id = c["feature_id"]
        c_id = c["concept_id"]

        assert f_id not in feature_ids, f"feature_id duplicado: {f_id}"
        assert c_id not in concept_ids, f"concept_id duplicado: {c_id}"
        assert c["category"] in ont.categories, f"Categoría desconocida en: {f_id}"
        assert len(c["synonyms"]) >= 1, f"Sinónimos vacíos en: {f_id}"
        assert c.get("canonical_label"), f"Falta canonical_label en: {f_id}"

        feature_ids.add(f_id)
        concept_ids.add(c_id)


def test_ontology_bidirectional_compatibility_with_aspect_extractor():
    # Verifica que la ontología exporte exactamente la taxonomía utilizada por AspectExtractor
    ont = load_ontology()
    exported_tax = ont.to_aspect_extractor_taxonomy(include_triggers=True)

    assert set(exported_tax.keys()) == set(DEFAULT_TAXONOMY.keys())

    for cat, feats in DEFAULT_TAXONOMY.items():
        assert cat in exported_tax
        for feat_name, syns in feats.items():
            assert feat_name in exported_tax[cat], (
                f"Falta {cat}:{feat_name} en ontología exportada"
            )
            assert exported_tax[cat][feat_name] == syns, (
                f"Discrepancia en términos de {cat}:{feat_name}"
            )

    # Comprobar que el extractor instanciado con la ontología funcione de manera idéntica
    ext_default = AspectExtractor()
    ext_ontology = AspectExtractor(taxonomy=exported_tax)

    text = "El hotel colonial tiene una playa hermosa y cenotes cristalinos, pero no hay vida nocturna."
    matches_def = ext_default.extract_from_text(text)
    matches_ont = ext_ontology.extract_from_text(text)

    assert len(matches_def) == len(matches_ont)
    for m_def, m_ont in zip(matches_def, matches_ont):
        assert m_def.feature_id == m_ont.feature_id
        assert m_def.assertion == m_ont.assertion
        assert m_def.matched_term == m_ont.matched_term


def test_ontology_validation_detects_duplicate_and_unknown_categories():
    # Verifica que el validador reporte errores ante conceptos duplicados o categorías inexistentes
    ont = load_ontology()
    bad_data = dict(ont._raw_data)
    bad_data["concepts"] = dict(ont.concepts)

    # Inyectar concepto con categoría desconocida
    bad_data["concepts"]["clima:alienigena"] = {
        "concept_id": "ont:clima:alienigena",
        "feature_id": "clima:alienigena",
        "category": "categoria_fantasma",
        "canonical_label": "Alienígena",
        "canonical_name": "Alienígena",
        "definition": "Inexistente",
        "synonyms": ["alienigena"],
        "lexical_triggers": [],
        "context_requirements": [],
        "exclusions": [],
        "parent_concept": None,
        "related_concepts": [],
        "compatible_extraction_methods": ["rule_vocabulary_v1"],
        "validation_status": "core_production",
    }

    bad_ont = DestinationOntology(bad_data)
    errors = bad_ont.validate()
    assert any("categoría desconocida" in e for e in errors)


def test_ontology_validation_detects_cycles_in_parent_concept():
    # Verifica que el validador detecte y rechace ciclos en la relación jerárquica BROADER_THAN
    ont = load_ontology()
    bad_data = dict(ont._raw_data)
    bad_data["concepts"] = dict(ont.concepts)

    # Crear ciclo A -> B -> A
    bad_data["concepts"]["clima:calido"]["parent_concept"] = "clima:tropical"
    bad_data["concepts"]["clima:tropical"]["parent_concept"] = "clima:calido"

    bad_ont = DestinationOntology(bad_data)
    errors = bad_ont.validate()
    assert any("Ciclo jerárquico detectado" in e for e in errors)


def test_ontology_compatibility_matrix():
    # Comprueba que la matriz de compatibilidad cubra exactamente los 34 conceptos de producción
    ont = load_ontology()
    matrix = ont.get_compatibility_matrix()

    assert len(matrix) == 34
    for row in matrix:
        assert row["feature_id"].startswith(row["category"] + ":")
        assert row["concept_id"] == f"ont:{row['feature_id']}"
        assert row["canonical_label"] != ""
        assert row["equivalence"] == "Identidad Exacta 1:1"
        assert "retrocompatible" in row["action_needed"]


def test_ontology_evidence_semantics_with_aspect_matches():
    # Evalúa los ejemplos clave de afirmación, negación, ambigüedad e independencia de polaridad
    ext = AspectExtractor(taxonomy=load_ontology().to_aspect_extractor_taxonomy())

    # 1. Afirmación clara
    m1 = ext.extract_from_text("Hay playas hermosas frente al mar.")
    assert any(
        m.feature_id == "paisaje:playa" and m.assertion == "affirmed" for m in m1
    )

    # 2. Negación explícita
    m2 = ext.extract_from_text("No hay playas cerca del centro.")
    assert any(m.feature_id == "paisaje:playa" and m.assertion == "negated" for m in m2)

    # 3. Contexto ambiguo / hipotético
    m3 = ext.extract_from_text("Sería genial si tuviera una playa de arena blanca.")
    assert any(
        m.feature_id == "paisaje:playa" and m.assertion == "ambiguous" for m in m3
    )

    # 4. Desacoplamiento de polaridad y afirmación
    m4 = ext.extract_from_text(
        "El hotel es pésimo y el servicio fatal, pero la playa es maravillosa."
    )
    playa_match = next(m for m in m4 if m.feature_id == "paisaje:playa")
    assert playa_match.assertion == "affirmed"


def test_ontology_synonyms_vs_lexical_triggers():
    # Verifica la rigurosa separación entre sinónimos semánticamente equivalentes y disparadores contextuales
    ont = load_ontology()

    # 1. clima:tropical
    c_trop = ont.get_concept("clima:tropical")
    assert "tropical" in c_trop["synonyms"]
    assert "selva" not in c_trop["synonyms"]  # "selva" no es sinónimo de clima tropical
    assert "selva tropical" in c_trop["lexical_triggers"]

    # 2. gastronomia:mariscos
    c_mar = ont.get_concept("gastronomia:mariscos")
    assert "mariscos" in c_mar["synonyms"]
    assert "pescado" in c_mar["synonyms"]
    assert "pescadores" not in c_mar["synonyms"]  # "pescadores" es oficio, no alimento
    assert "pescadores" in c_mar["lexical_triggers"]

    # 3. arquitectura:colonial
    c_col = ont.get_concept("arquitectura:colonial")
    assert "colonial" in c_col["synonyms"]
    assert "virreinal" in c_col["synonyms"]
    assert (
        "quiosco" not in c_col["synonyms"]
    )  # "quiosco" solo no prueba arquitectura colonial
    assert "quiosco" in c_col["lexical_triggers"]


def test_ontology_polysemic_terms():
    # Verifica el manejo y discriminación contextual de términos polisémicos
    ext = AspectExtractor()

    # 'vino': sustantivo enológico vs verbo conjugado de 'venir'
    # "vino a las 5" no debe disparar gastronomia:bebidas
    m_verb = ext.extract_from_text("El guía vino de visita a las cinco de la tarde.")
    assert not any(m.feature_id == "gastronomia:bebidas" for m in m_verb)

    # "cata de vinos" sí debe disparar gastronomia:bebidas
    m_wine = ext.extract_from_text("Disfrutamos de una cata de vino en los viñedos.")
    assert any(
        m.feature_id == "gastronomia:bebidas" and m.assertion == "affirmed"
        for m in m_wine
    )

    # 'cafe': infusión/cultivo vs color
    m_color = ext.extract_from_text("Compré unos zapatos color cafe en el mercado.")
    assert not any(m.feature_id == "gastronomia:cafe" for m in m_color)

    m_drink = ext.extract_from_text(
        "Tomamos un delicioso cafe de especialidad en la cafeteria."
    )
    assert any(
        m.feature_id == "gastronomia:cafe" and m.assertion == "affirmed"
        for m in m_drink
    )


def test_ontology_insufficient_indicators():
    # Verifica que indicadores ambiguos aislados sin contexto requerido sean descartados
    ext = AspectExtractor()

    # 1. clima:frio y neblina (la neblina sola no demuestra temperaturas bajas sin términos térmicos)
    text_neblina_sola = "Había mucha neblina por la mañana antes de salir."
    m_frio_insuf = ext.extract_from_text(text_neblina_sola)
    assert not any(m.feature_id == "clima:frio" for m in m_frio_insuf)

    text_neblina_con_frio = "Había mucha neblina y hacía un frío tremendo."
    m_frio_suf = ext.extract_from_text(text_neblina_con_frio)
    assert any(
        m.feature_id == "clima:frio" and m.assertion == "affirmed" for m in m_frio_suf
    )

    # 2. paisaje:playa y mar (la mención al mar no basta para afirmar playa recreativa)
    text_mar_solo = "Vimos el mar desde el mirador de la carretera."
    m_playa_insuf = ext.extract_from_text(text_mar_solo)
    assert not any(m.feature_id == "paisaje:playa" for m in m_playa_insuf)

    text_playa_mar = "Pasamos la tarde en la playa disfrutando del mar y la arena."
    m_playa_suf = ext.extract_from_text(text_playa_mar)
    assert any(
        m.feature_id == "paisaje:playa" and m.assertion == "affirmed"
        for m in m_playa_suf
    )

    # 3. gastronomia:mariscos y pescadores (pescadores solos no prueban gastronomía de mariscos)
    text_pescadores_solos = "Vimos a los pescadores en el muelle reparando redes."
    m_mariscos_insuf = ext.extract_from_text(text_pescadores_solos)
    assert not any(m.feature_id == "gastronomia:mariscos" for m in m_mariscos_insuf)

    text_pescadores_comida = "Comimos mariscos frescos traídos por los pescadores."
    m_mariscos_suf = ext.extract_from_text(text_pescadores_comida)
    assert any(
        m.feature_id == "gastronomia:mariscos" and m.assertion == "affirmed"
        for m in m_mariscos_suf
    )


def test_ontology_exclusion_rules():
    # Verifica que las reglas de exclusión contextural impidan falsos positivos
    ext = AspectExtractor()

    # 1. tranquilidad:fiesta - quejas de ruido no son ambiente festivo
    text_ruido = "El ruido de la fiesta no dejaba descansar a los huéspedes."
    m_fiesta_ruido = ext.extract_from_text(text_ruido)
    assert not any(m.feature_id == "tranquilidad:fiesta" for m in m_fiesta_ruido)

    text_fiesta_real = "Disfrutamos de un ambiente festivo con feria y mariachis."
    m_fiesta_ok = ext.extract_from_text(text_fiesta_real)
    assert any(
        m.feature_id == "tranquilidad:fiesta" and m.assertion == "affirmed"
        for m in m_fiesta_ok
    )

    # 2. arquitectura:colonial - quiosco de periódicos no es patrimonio colonial
    text_quiosco_periodicos = "Compré un periódico en el quiosco de revistas."
    m_quiosco_falso = ext.extract_from_text(text_quiosco_periodicos)
    assert not any(m.feature_id == "arquitectura:colonial" for m in m_quiosco_falso)

    text_quiosco_colonial = "La plaza colonial tiene un hermoso quiosco virreinal."
    m_quiosco_ok = ext.extract_from_text(text_quiosco_colonial)
    assert any(
        m.feature_id == "arquitectura:colonial" and m.assertion == "affirmed"
        for m in m_quiosco_ok
    )

    # 3. accesibilidad:ferry - paseos turísticos en lancha no son transporte acuático de acceso
    text_tour_lancha = "Hicimos un paseo en lancha por el lago."
    m_ferry_falso = ext.extract_from_text(text_tour_lancha)
    assert not any(m.feature_id == "accesibilidad:ferry" for m in m_ferry_falso)

    text_ferry_transporte = "Tomamos el ferry para cruzar a la isla desde la terminal."
    m_ferry_ok = ext.extract_from_text(text_ferry_transporte)
    assert any(
        m.feature_id == "accesibilidad:ferry" and m.assertion == "affirmed"
        for m in m_ferry_ok
    )


def test_ontology_hierarchical_relations():
    # Verifica que BROADER_THAN tenga dirección semántica correcta, no confunda inclusión con asociación y sea acíclica
    ont = load_ontology()

    # clima:calido BROADER_THAN clima:tropical
    c_trop = ont.get_concept("clima:tropical")
    assert c_trop["parent_concept"] == "clima:calido"
    assert (
        "clima:calido" not in c_trop["related_concepts"]
    )  # No mezclar jerarquía con asociación

    # paisaje:costa BROADER_THAN paisaje:playa
    c_playa = ont.get_concept("paisaje:playa")
    assert c_playa["parent_concept"] == "paisaje:costa"
    assert "paisaje:costa" not in c_playa["related_concepts"]

    # actividades:descanso BROADER_THAN actividades:wellness
    c_well = ont.get_concept("actividades:wellness")
    assert c_well["parent_concept"] == "actividades:descanso"
    assert "actividades:descanso" not in c_well["related_concepts"]


def test_ontology_symmetric_relations():
    # Verifica que todas las relaciones RELATED_TO sean 100% simétricas en el catálogo
    ont = load_ontology()
    concepts = ont.concepts

    asymmetries = []
    for cid, c in concepts.items():
        for rel in c.get("related_concepts", []):
            target = concepts.get(rel)
            assert target is not None, (
                f"Relación a concepto inexistente: {cid} -> {rel}"
            )
            if cid not in target.get("related_concepts", []):
                asymmetries.append((cid, rel))

    assert asymmetries == [], f"Asimetrías encontradas en RELATED_TO: {asymmetries}"

    # Comprobar que el validador detecta y rechaza una asimetría introducida artificialmente
    bad_data = dict(ont._raw_data)
    bad_data["concepts"] = dict(ont.concepts)
    bad_data["concepts"]["clima:calido"] = dict(ont.concepts["clima:calido"])
    bad_data["concepts"]["clima:calido"]["related_concepts"] = [
        "actividades:vida_nocturna"
    ]

    bad_ont = DestinationOntology(bad_data)
    errors = bad_ont.validate()
    assert any("Asimetría en RELATED_TO" in e for e in errors)


def test_ontology_json_is_single_source_of_truth_integration(tmp_path):
    # Demuestra que modificar destination_ontology.json altera dinámicamente AspectExtractor sin editar código
    ont = load_ontology()
    custom_data = dict(ont._raw_data)
    custom_data["concepts"] = {k: dict(v) for k, v in ont.concepts.items()}

    # Inyectar un indicador exclusivo en 'gastronomia:cafe' dentro del JSON
    test_marker = "termino_prueba_ssot_cafe_999"
    custom_data["concepts"]["gastronomia:cafe"]["synonyms"] = list(
        ont.concepts["gastronomia:cafe"]["synonyms"]
    ) + [test_marker]

    custom_json_path = tmp_path / "custom_ontology.json"
    with open(custom_json_path, "w", encoding="utf-8") as f:
        json.dump(custom_data, f, ensure_ascii=False)

    # 1. El extractor estándar NO reconoce el marcador
    ext_default = AspectExtractor()
    m_default = ext_default.extract_from_text(
        f"El pueblo ofrece un {test_marker} inigualable."
    )
    assert not any(m.feature_id == "gastronomia:cafe" for m in m_default)

    # 2. El extractor alimentado desde la ontología dinámica SÍ reconoce el marcador inmediatamente
    ext_ssot = AspectExtractor(ontology_path=custom_json_path)
    m_ssot = ext_ssot.extract_from_text(
        f"El pueblo ofrece un {test_marker} inigualable."
    )
    assert any(
        m.feature_id == "gastronomia:cafe"
        and m.matched_term == test_marker
        and m.assertion == "affirmed"
        for m in m_ssot
    )


def test_ontology_preservation_of_all_34_identifiers():
    # Verifica que se conserven exactamente los 34 feature_id oficiales del contrato
    ont = load_ontology()
    current_ids = {c["feature_id"] for c in ont.list_concepts(status="core_production")}

    assert current_ids == OFFICIAL_34_FEATURE_IDS
    assert len(current_ids) == 34


def test_ontology_extraction_determinism():
    # Verifica el determinismo estricto de las coincidencias y aserciones
    ext = AspectExtractor()
    sample_text = (
        "El pueblo colonial tiene un clima calido y una playa con mar azul. "
        "No hay vida nocturna y el quiosco de revistas estaba cerrado."
    )

    runs = [ext.extract_from_text(sample_text) for _ in range(10)]
    first_run = [(m.feature_id, m.matched_term, m.assertion) for m in runs[0]]

    for run in runs[1:]:
        run_data = [(m.feature_id, m.matched_term, m.assertion) for m in run]
        assert run_data == first_run


# Pruebas obligatorias de modo estricto y Fuente Única de Verdad (FASE 5)


def test_strict_ontology_default_valid():
    # 1. JSON predeterminado existente y válido
    ont = load_ontology(strict=True, allow_fallback=False)
    assert ont.ontology_version in ("1.1.0", "1.2.0")
    assert len(ont.categories) == 7
    core = [
        c
        for c in ont.concepts.values()
        if c.get("validation_status") == "core_production"
    ]
    assert len(core) == 34
    assert hasattr(ont, "file_sha256") and len(ont.file_sha256) == 64


def test_strict_ontology_explicit_missing_path_raises_error(tmp_path):
    # 2. JSON explícitamente inexistente con modo estricto lanza FileNotFoundError
    non_existent = tmp_path / "does_not_exist_ontology.json"
    with pytest.raises(FileNotFoundError, match="Archivo de ontología no encontrado"):
        load_ontology(path=non_existent, strict=True, allow_fallback=False)


def test_strict_ontology_missing_default_raises_error(monkeypatch, tmp_path):
    # 3. JSON predeterminado inexistente con modo estricto lanza FileNotFoundError
    import pipeline.feature_extraction.ontology_loader as ont_loader

    missing_default = tmp_path / "ghost_ontology.json"
    monkeypatch.setattr(ont_loader, "DEFAULT_ONTOLOGY_PATH", missing_default)

    with pytest.raises(FileNotFoundError, match="Archivo de ontología no encontrado"):
        ont_loader.load_ontology(path=None, strict=True, allow_fallback=False)


def test_strict_ontology_malformed_json_raises_error(tmp_path):
    # 4. JSON malformado lanza ValueError explícito
    bad_json_file = tmp_path / "malformed_ontology.json"
    bad_json_file.write_text("{ this is not valid json : [", encoding="utf-8")

    with pytest.raises(ValueError, match="Archivo de ontología malformado"):
        load_ontology(path=bad_json_file, strict=True, allow_fallback=False)


def test_strict_ontology_disallowed_version_raises_error(tmp_path):
    # 5. JSON con versión no permitida lanza ValueError
    import json

    orig_path = (
        Path(__file__).resolve().parent.parent.parent
        / "pipeline"
        / "feature_extraction"
        / "destination_ontology.json"
    )
    data = json.loads(orig_path.read_text(encoding="utf-8"))
    data["ontology_metadata"]["ontology_version"] = "2.0.0"

    bad_ver_file = tmp_path / "bad_ver_ontology.json"
    bad_ver_file.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(
        ValueError, match="no permitida en producción; se requiere '1.2.0'"
    ):
        load_ontology(path=bad_ver_file, strict=True, allow_fallback=False)


def test_strict_ontology_missing_categories_or_concepts_raises_error(tmp_path):
    # 6. JSON con categorías o conceptos faltantes lanza ValueError
    import json

    orig_path = (
        Path(__file__).resolve().parent.parent.parent
        / "pipeline"
        / "feature_extraction"
        / "destination_ontology.json"
    )
    data = json.loads(orig_path.read_text(encoding="utf-8"))
    # Eliminar una categoría activa
    del data["implicit_categories"]["clima"]

    bad_cat_file = tmp_path / "missing_cat_ontology.json"
    bad_cat_file.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(ValueError, match="Discrepancia en categorías activas"):
        load_ontology(path=bad_cat_file, strict=True, allow_fallback=False)


def test_ontology_fallback_only_in_explicit_non_strict_mode(monkeypatch, tmp_path):
    # 7. Fallback permitido ÚNICAMENTE cuando allow_fallback=True explícito
    import pipeline.feature_extraction.ontology_loader as ont_loader

    missing_default = tmp_path / "non_existent.json"
    monkeypatch.setattr(ont_loader, "DEFAULT_ONTOLOGY_PATH", missing_default)

    # Con allow_fallback=True carga el fallback de ontology_data
    ont = ont_loader.load_ontology(path=None, validate=False, allow_fallback=True)
    assert ont.ontology_version in ["1.0.0", "1.1.0"]

    # Con allow_fallback=False (por omisión) DEBE FALLAR
    with pytest.raises(FileNotFoundError):
        ont_loader.load_ontology(path=None, validate=False, allow_fallback=False)


def test_aspect_extractor_fails_when_default_ontology_missing(monkeypatch, tmp_path):
    # 8. LA PRUEBA CRÍTICA: Al simular que falta el JSON predeterminado, AspectExtractor()
    # debe lanzar FileNotFoundError en modo estricto de producción sin caer en fallback.
    import pipeline.feature_extraction.ontology_loader as ont_loader

    missing_default = tmp_path / "absent_destination_ontology.json"
    monkeypatch.setattr(ont_loader, "DEFAULT_ONTOLOGY_PATH", missing_default)

    with pytest.raises(FileNotFoundError, match="Archivo de ontología no encontrado"):
        AspectExtractor()


# FASE 5.4: Verificación Formal de Entidades y Relaciones (Ontología v1.2.0)

def test_ontology_v120_entities_declaration():
    ont = load_ontology()
    required_entities = {"Destination", "Review", "Evidence", "Feature", "FeatureCategory", "Region", "EstablishmentType"}
    for ent in required_entities:
        assert ent in ont.entities, f"Entidad '{ent}' no declarada en entities"
        assert "canonical_name" in ont.entities[ent]
        assert "description" in ont.entities[ent]


def test_ontology_relations_domain_and_range_integrity():
    ont = load_ontology()
    declared_entities = set(ont.entities.keys())
    for rel_name, rel_def in ont.relations.items():
        assert rel_def.get("domain") in declared_entities, f"Dominio de '{rel_name}' no declarado: {rel_def.get('domain')}"
        assert rel_def.get("range") in declared_entities, f"Rango de '{rel_name}' no declarado: {rel_def.get('range')}"


def test_ontology_validation_detects_undeclared_domain_or_range():
    import copy
    ont_data = copy.deepcopy(load_ontology()._raw_data)
    ont_data["relations"]["BAD_REL"] = {
        "relation_id": "rel:BAD_REL",
        "domain": "NonExistentEntity",
        "range": "Feature",
    }
    ont = DestinationOntology(ont_data)
    errors = ont.validate(strict=False)
    assert any("dominio no declarado" in e for e in errors)
