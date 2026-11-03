#Cargador y validador de la Ontología de Perfiles de Pueblos Mágicos
import hashlib
import json
from pathlib import Path
from typing import Any

DEFAULT_ONTOLOGY_PATH = Path(__file__).resolve().parent / "destination_ontology.json"


class DestinationOntology:
    # Representación en memoria de la Ontología de Destinos Turísticos (Pueblos Mágicos)

    def __init__(self, data: dict[str, Any]) -> None:
        self._raw_data = data
        self.metadata = data.get("ontology_metadata", {})
        self.ontology_version = self.metadata.get("ontology_version", "1.0.0")
        self.entities = data.get("entities", {})
        self.explicit_features = data.get("explicit_features", {})
        self.categories = data.get("implicit_categories", {})
        self.concepts = data.get("concepts", {})
        self.candidate_extensions = data.get("candidate_extensions", {})
        self.relations = data.get("relations", {})
        self.assertion_taxonomy = data.get("assertion_taxonomy", {})
        self.epistemic_policy = data.get("epistemic_uncertainty_policy", {})

        # Índices rápidos en memoria
        self._concept_by_feature_id: dict[str, dict[str, Any]] = {}
        self._concept_by_concept_id: dict[str, dict[str, Any]] = {}
        self._build_indexes()

    def _build_indexes(self) -> None:
        # Indexar todos los conceptos activos y extensiones candidatas
        for store in (self.concepts, self.candidate_extensions):
            for k, c in store.items():
                f_id = c.get("feature_id", k)
                c_id = c.get("concept_id", f"ont:{f_id}")
                self._concept_by_feature_id[f_id] = c
                self._concept_by_concept_id[c_id] = c

    def get_concept(self, identifier: str) -> dict[str, Any] | None:
        # Recupera un concepto por feature_id (ej. 'clima:calido') o concept_id ('ont:clima:calido')
        if identifier in self._concept_by_feature_id:
            return self._concept_by_feature_id[identifier]
        return self._concept_by_concept_id.get(identifier)

    def list_concepts(
        self,
        category: str | None = None,
        status: str | None = "core_production",
    ) -> list[dict[str, Any]]:
        # Lista conceptos filtrados opcionalmente por categoría semántica o estado de validación
        results = []
        all_concepts = list(self.concepts.values())
        if status != "core_production":
            all_concepts.extend(self.candidate_extensions.values())

        for c in all_concepts:
            if category is not None and c.get("category") != category:
                continue
            if status is not None and c.get("validation_status") != status:
                continue
            results.append(c)
        return sorted(
            results, key=lambda x: (x.get("category", ""), x.get("feature_id", ""))
        )

    def to_aspect_extractor_taxonomy(
        self, include_triggers: bool = True
    ) -> dict[str, dict[str, list[str]]]:
        # Exporta la ontología al formato exacto de diccionario consumible por AspectExtractor
        tax: dict[str, dict[str, list[str]]] = {}
        for cat in self.categories:
            for f_id, c in self.concepts.items():
                if (
                    c.get("category") == cat
                    and c.get("validation_status") == "core_production"
                ):
                    feature_val = f_id.split(":", 1)[1] if ":" in f_id else f_id
                    if cat not in tax:
                        tax[cat] = {}

                    syns = list(c.get("synonyms", []))
                    if include_triggers:
                        triggers = list(c.get("lexical_triggers", []))
                        # Combinar preservando orden y eliminando duplicados exactos
                        tax[cat][feature_val] = list(dict.fromkeys(syns + triggers))
                    else:
                        tax[cat][feature_val] = syns
        return tax

    def get_concept_rules(self, feature_id: str) -> dict[str, Any]:
        # Retorna el conjunto de reglas semánticas, disparadores y exclusiones para un concepto
        c = self.get_concept(feature_id)
        if c is None:
            return {}
        return {
            "canonical_label": c.get(
                "canonical_label", c.get("canonical_name", feature_id)
            ),
            "synonyms": list(c.get("synonyms", [])),
            "lexical_triggers": list(c.get("lexical_triggers", [])),
            "context_requirements": list(c.get("context_requirements", [])),
            "exclusions": list(c.get("exclusions", [])),
            "parent_concept": c.get("parent_concept"),
            "related_concepts": list(c.get("related_concepts", [])),
        }

    def get_all_concept_rules(self) -> dict[str, dict[str, Any]]:
        # Retorna un diccionario de reglas indexado por feature_id para todos los conceptos activos
        rules = {}
        for f_id, c in self.concepts.items():
            if c.get("validation_status") == "core_production":
                rules[f_id] = self.get_concept_rules(f_id)
        return rules

    def get_compatibility_matrix(self) -> list[dict[str, str]]:
        # Genera la matriz formal de equivalencias y compatibilidad histórica
        rows = []
        for c in self.list_concepts(status="core_production"):
            rows.append(
                {
                    "feature_id": c["feature_id"],
                    "concept_id": c["concept_id"],
                    "category": c["category"],
                    "canonical_label": c.get(
                        "canonical_label", c.get("canonical_name", "")
                    ),
                    "canonical_name": c.get("canonical_name", ""),
                    "equivalence": "Identidad Exacta 1:1",
                    "action_needed": "Ninguna (100% retrocompatible)",
                }
            )
        return rows

    def validate(self, strict: bool = False) -> list[str]:
        # Ejecuta validaciones formales de integridad semántica, unicidad y relaciones acíclicas
        errors: list[str] = []

        # 1. Metadatos obligatorios
        if not self.ontology_version:
            errors.append("Falta 'ontology_version' en los metadatos de la ontología.")

        # 2. Categorías válidas
        cat_ids = set(self.categories.keys())
        if not cat_ids:
            errors.append("No se definieron categorías implícitas.")

        # 3. Unicidad de feature_id y concept_id
        seen_f_ids = set()
        seen_c_ids = set()
        all_concepts = list(self.concepts.values()) + list(
            self.candidate_extensions.values()
        )

        for c in all_concepts:
            f_id = c.get("feature_id")
            c_id = c.get("concept_id")

            if not f_id:
                errors.append(f"Concepto sin 'feature_id': {c}")
            elif f_id in seen_f_ids:
                errors.append(f"feature_id duplicado: '{f_id}'")
            else:
                seen_f_ids.add(f_id)

            if not c_id:
                errors.append(f"Concepto sin 'concept_id': {c}")
            elif c_id in seen_c_ids:
                errors.append(f"concept_id duplicado: '{c_id}'")
            else:
                seen_c_ids.add(c_id)

            # Validar categoría
            cat = c.get("category")
            if cat not in cat_ids:
                errors.append(f"Concepto '{f_id}' tiene categoría desconocida: '{cat}'")

            # Validar etiqueta canónica
            c_label = c.get("canonical_label") or c.get("canonical_name")
            if not c_label or not isinstance(c_label, str):
                errors.append(f"Concepto '{f_id}' carece de 'canonical_label' válido.")

            # Validar sinónimos no vacíos
            syns = c.get("synonyms", [])
            if not syns or not isinstance(syns, list):
                errors.append(f"Concepto '{f_id}' carece de lista de sinónimos válida.")

            # Validar disparadores léxicos, requerimientos y exclusiones
            triggers = c.get("lexical_triggers", [])
            if not isinstance(triggers, list):
                errors.append(
                    f"Concepto '{f_id}' tiene 'lexical_triggers' inválido (debe ser lista)."
                )

            reqs = c.get("context_requirements", [])
            if not isinstance(reqs, list):
                errors.append(
                    f"Concepto '{f_id}' tiene 'context_requirements' inválido (debe ser lista)."
                )

            excls = c.get("exclusions", [])
            if not isinstance(excls, list):
                errors.append(
                    f"Concepto '{f_id}' tiene 'exclusions' inválido (debe ser lista)."
                )

        # 4. Validar existencia y aciclicidad de conceptos padre (BROADER_THAN)
        for c in all_concepts:
            f_id = c.get("feature_id")
            parent = c.get("parent_concept")
            if parent is not None:
                if parent not in seen_f_ids and parent not in seen_c_ids:
                    errors.append(
                        f"Concepto '{f_id}' referencia parent_concept inexistente: '{parent}'"
                    )

                # Validar que parent_concept no esté mezclado en related_concepts (no confundir inclusión con asociación)
                if parent in c.get("related_concepts", []):
                    errors.append(
                        f"Concepto '{f_id}' declara '{parent}' simultáneamente como parent_concept y related_concept."
                    )

                # Detección de ciclos jerárquicos (A -> B -> A)
                visited = {f_id}
                curr = parent
                while curr is not None:
                    curr_obj = self.get_concept(curr)
                    if curr_obj is None:
                        break
                    next_p = curr_obj.get("parent_concept")
                    if next_p in visited:
                        errors.append(
                            f"Ciclo jerárquico detectado en parent_concept: '{f_id}' -> '{next_p}'"
                        )
                        break
                    visited.add(curr)
                    curr = next_p

        # 5. Validar relaciones conexas (RELATED_TO): existencia y simetría
        for c in all_concepts:
            f_id = c.get("feature_id")
            c_id = c.get("concept_id")
            for rel in c.get("related_concepts", []):
                rel_obj = self.get_concept(rel)
                if rel_obj is None:
                    errors.append(
                        f"Concepto '{f_id}' referencia related_concept inexistente: '{rel}'"
                    )
                else:
                    # Validar simetría estricta: rel debe tener a f_id (o c_id) en su related_concepts
                    rel_targets = rel_obj.get("related_concepts", [])
                    if f_id not in rel_targets and c_id not in rel_targets:
                        errors.append(
                            f"Asimetría en RELATED_TO: '{f_id}' relaciona a '{rel}', "
                            f"pero '{rel}' no relaciona de vuelta a '{f_id}'."
                        )

        # 5b. Validar integridad de relaciones formales (dominio y rango en entities declaradas)
        for rel_name, rel_meta in self.relations.items():
            dom = rel_meta.get("domain")
            rng = rel_meta.get("range")
            if dom not in self.entities:
                errors.append(
                    f"Relación '{rel_name}' especifica dominio no declarado en entities: '{dom}'"
                )
            if rng not in self.entities:
                errors.append(
                    f"Relación '{rel_name}' especifica rango no declarado en entities: '{rng}'"
                )

        # 6. Validaciones de modo estricto para producción
        if strict:
            if self.ontology_version != "1.2.0":
                errors.append(
                    f"Versión de ontología '{self.ontology_version}' no permitida en producción; se requiere '1.2.0'."
                )
            expected_categories = {
                "clima",
                "paisaje",
                "actividades",
                "gastronomia",
                "arquitectura",
                "tranquilidad",
                "accesibilidad",
            }
            if set(self.categories.keys()) != expected_categories:
                errors.append(
                    f"Discrepancia en categorías activas. Esperadas: {expected_categories}, "
                    f"encontradas: {set(self.categories.keys())}"
                )
            core_concepts = [
                c
                for c in self.concepts.values()
                if c.get("validation_status") == "core_production"
            ]
            if len(core_concepts) != 34:
                errors.append(
                    f"Se esperaban 34 conceptos activos de producción, pero se encontraron {len(core_concepts)}."
                )
            candidates = list(self.candidate_extensions.values())
            if len(candidates) != 3:
                errors.append(
                    f"Se esperaban 3 extensiones candidatas, encontradas {len(candidates)}."
                )
            for cand in candidates:
                if cand.get("validation_status") == "core_production":
                    errors.append(
                        f"Concepto candidato '{cand.get('feature_id')}' no debe tener status 'core_production'."
                    )

        return errors


def load_ontology(
    path: Path | str | None = None,
    validate: bool = True,
    strict: bool = True,
    allow_fallback: bool = False,
) -> DestinationOntology:
    # Carga la ontología desde disco, valida formalmente sus restricciones y retorna la instancia
    target_path = Path(path) if path is not None else DEFAULT_ONTOLOGY_PATH
    if not target_path.exists():
        if allow_fallback and path is None:
            try:
                import copy
                from pipeline.feature_extraction.ontology_data import ONTOLOGY_DATA

                ontology = DestinationOntology(copy.deepcopy(ONTOLOGY_DATA))
                if validate:
                    errors = ontology.validate(strict=strict)
                    if errors:
                        raise ValueError(
                            f"Fallo de validación en ontología ({len(errors)} errores):\n"
                            + "\n".join(errors)
                        )
                return ontology
            except ImportError:
                pass
        raise FileNotFoundError(
            f"Archivo de ontología no encontrado en: {target_path}. "
            "En producción se requiere el JSON oficial como Fuente Única de Verdad."
        )

    try:
        with open(target_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except json.JSONDecodeError as err:
        raise ValueError(
            f"Archivo de ontología malformado ({target_path}): {err}"
        ) from err

    ontology = DestinationOntology(data)
    ontology.file_sha256 = hashlib.sha256(target_path.read_bytes()).hexdigest()

    if validate:
        errors = ontology.validate(strict=strict)
        if errors:
            raise ValueError(
                f"Fallo de validación en ontología ({len(errors)} errores):\n"
                + "\n".join(errors)
            )

    return ontology
