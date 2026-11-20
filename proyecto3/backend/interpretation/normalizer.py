"""#175: grafo validado → REC-01 real, sin reinterpretar silenciosamente la consulta."""
import re

from backend.interpretation.query_graph import validate_graph
from backend.interpretation.clause_graph import clause_graph_to_v1, validate_clause_graph
from backend.interpretation.scoped_graph import scoped_graph_to_v1, validate_scoped_graph
from backend.interpretation.minimal import minimal_to_v1, validate_minimal
from backend.interpretation.generic_graph import validate_generic_graph
from backend.interpretation.text import comparison_key
from backend.recommendation.preferences import SCHEMA_VERSION, validate_preferences
from pipeline.feature_extraction.ontology_loader import load_ontology
from pipeline.preprocessing.documents.town_map import (
    OFFICIAL_TOWN_NAMES, OFFICIAL_TOWN_REGIONS, REGION_MAP_ES,
)


def _key(text):
    return comparison_key(text, accent_insensitive=True)


def _contains(text, phrase):
    return bool(re.search(r"(?<!\w)" + re.escape(_key(phrase)) + r"(?!\w)", _key(text)))


class PreferenceNormalizer:
    """Equivalencias exactas completas; ni stemming ni búsqueda por bolsa de palabras.

    Se usan sinónimos activos, no triggers aislados ni extensiones candidatas.
    Los requisitos de contexto y exclusiones del concepto se conservan.
    """

    def __init__(self):
        ontology = load_ontology(validate=True, strict=True, allow_fallback=False)
        self.concepts = {c["feature_id"]: c for c in ontology.list_concepts()}
        self.aliases = {}
        for fid, concept in self.concepts.items():
            aliases = [*concept.get("synonyms", []), concept.get("canonical_label", "")]
            for alias in aliases:
                if alias:
                    self.aliases.setdefault(_key(alias), set()).add(fid)
        self.destinations = {}
        # La misma regla de IDs que usa el validador REC y DATA: town_id ordenado.
        for index, town_id in enumerate(sorted(OFFICIAL_TOWN_NAMES), 1):
            for name in (town_id, OFFICIAL_TOWN_NAMES[town_id]):
                self.destinations[_key(name)] = f"dest_{index:03d}"
        self.regions = {_key(k): k for k in set(OFFICIAL_TOWN_REGIONS.values())}
        self.regions.update({_key(label): code for code, label in REGION_MAP_ES.items()})

    def _resolve_feature(self, node):
        candidates = []
        for fid in self.aliases.get(_key(node["text"]), set()):
            concept = self.concepts[fid]
            evidence = node["evidence"]
            if any(_contains(evidence, x) for x in concept.get("exclusions", [])):
                continue
            requirements = concept.get("context_requirements", [])
            # La ontología tiene contextos singulares (playa, museo), pero también
            # sinónimos explícitos plurales (playas, museos). Aceptar esos contextos
            # en plural sin modificar el original ni aplicar stemming general.
            if requirements and not any(_contains(evidence, form) for x in requirements
                                        for form in (x, x + "s", x + "es")):
                continue
            # "cálida" puede describir agua/comida: no suponer clima sin ancla.
            if concept["category"] == "clima" and not any(_contains(evidence, x) for x in ("clima", "temperatura", "temperaturas")):
                continue
            candidates.append(fid)
        return candidates[0] if len(candidates) == 1 else None

    def normalize(self, query: str, graph) -> dict:
        checked = validate_graph(graph, query)
        if not checked["valid"]:
            return {"status": "invalid", "contract": None, "validation": None,
                    "errors": checked["errors"], "warnings": [], "trace": []}
        nodes = {n["id"]: n for n in checked["graph"]["nodes"]}
        contract = {"schema_version": SCHEMA_VERSION, "original_query": query,
                    "preferences": [], "locations": [], "excluded_destinations": [], "unresolved": [],
                    "unsupported_conditions": []}
        warnings, trace = [], []
        unresolved_seen = set()
        force_clarification = False

        def unresolved(text, reason):
            identity = (text, reason)
            if identity not in unresolved_seen:
                contract["unresolved"].append({"original_text": text, "reason": reason})
                unresolved_seen.add(identity)

        for node in nodes.values():
            trace.append({"node_id": node["id"], "kind": node["kind"], "span": node["span"]})
            if node["kind"] == "unresolved":
                unresolved(node["evidence"], "Expresión no resuelta por el extractor")
                continue
            if node["kind"] not in {"want", "avoid", "location", "exclude"}:
                continue
            modifiers = [e for e in graph["edges"] if e["relation"] == "modifies" and e["target"] == node["id"]]
            kinds = {nodes[e["source"]]["kind"] for e in modifiers}
            if {"mandatory", "flexible"} <= kinds:
                unresolved(node["evidence"], "Obligatoriedad y flexibilidad incompatibles")
                force_clarification = True
                continue
            requirement = "mandatory" if "mandatory" in kinds else "flexible"
            for edge in modifiers:
                if nodes[edge["source"]]["kind"] == "priority":
                    unresolved(edge["evidence"], "Prioridad conservada: no existe una escala de pesos acordada")
                    warnings.append("Prioridad sin ponderación numérica; peso por defecto 1.0")
            relations = [e for e in graph["edges"] if e["source"] == node["id"] and e["relation"] in {"near", "in"}]
            if relations:
                if requirement == "mandatory":
                    force_clarification = True
                for edge in relations:
                    unresolved(edge["evidence"], f"Relación {edge['relation']} no representable en REC-01 v{SCHEMA_VERSION}")
                # También preservar las señales que afectan a la condición compuesta.
                for edge in modifiers:
                    unresolved(edge["evidence"], "Modificador de una condición relacional no representable")
                continue
            if node["kind"] == "exclude":
                destination_id = self.destinations.get(_key(node["text"]))
                if destination_id is None:
                    unresolved(node["evidence"], "Destino fuera del catálogo oficial")
                else:
                    contract["excluded_destinations"].append({"destination_id": destination_id, "original_text": node["text"]})
                continue
            if node["kind"] == "location":
                region = self.regions.get(_key(node["text"]))
                if region is None:
                    unresolved(node["evidence"], "Ubicación no representable como región oficial; no se amplía un pueblo a todo su estado")
                    if "mandatory" in kinds:
                        force_clarification = True
                    for edge in modifiers:
                        unresolved(edge["evidence"], "Modificador de ubicación no representable")
                else:
                    # Pedir una región es filtro obligatorio por defecto, salvo flexibilidad explícita.
                    contract["locations"].append({"region": region, "requirement": "flexible" if "flexible" in kinds else "mandatory",
                                                  "original_text": node["text"]})
                continue
            fid = self._resolve_feature(node)
            if fid is None:
                unresolved(node["evidence"], "Sin equivalencia única y contextual en conceptos activos")
                if requirement == "mandatory":
                    force_clarification = True
                for edge in modifiers:
                    unresolved(edge["evidence"], "Modificador de característica no representable")
                continue
            category, attribute = fid.split(":", 1)
            contract["preferences"].append({"id": f"p{len(contract['preferences']) + 1}",
                "category": category, "attribute": attribute,
                "polarity": "positive" if node["kind"] == "want" else "negative",
                "requirement": requirement, "weight": 1.0, "original_text": node["evidence"]})
            trace[-1]["feature_id"] = fid
        if len({x["region"] for x in contract["locations"] if x["requirement"] == "mandatory"}) > 1:
            force_clarification = True
            warnings.append("Varias regiones obligatorias sin alternativa explícita")
        validation = validate_preferences(contract)
        # Se conserva el resultado normalizado del validador (deduplicación incluida),
        # separado de su envoltura status/errors/warnings.
        if validation["status"] != "invalid":
            for key in ("preferences", "locations", "excluded_destinations", "unresolved", "unsupported_conditions"):
                contract[key] = validation[key]
        return {"status": "needs_clarification" if force_clarification else validation["status"],
                "contract": contract, "validation": validation, "errors": validation.get("errors", []),
                "warnings": warnings + validation.get("warnings", []), "trace": trace}

    def normalize_clause_graph(self, query: str, graph) -> dict:
        """Normaliza V2 mediante la proyección V1 ya validada por REC-01."""
        checked = validate_clause_graph(graph, query)
        if not checked["valid"]:
            return {"status": "invalid", "contract": None, "validation": None,
                    "errors": checked["errors"], "warnings": [], "trace": []}
        result = self.normalize(query, clause_graph_to_v1(checked["graph"]))
        result["clause_graph"] = checked["graph"]
        return result

    def normalize_scoped_graph(self, query: str, graph) -> dict:
        """Normaliza V1.1 tras comprobar que no se mezclaron cláusulas."""
        checked = validate_scoped_graph(graph, query)
        if not checked["valid"]:
            return {"status": "invalid", "contract": None, "validation": None,
                    "errors": checked["errors"], "warnings": [], "trace": []}
        result = self.normalize(query, scoped_graph_to_v1(checked["graph"]))
        result["scoped_graph"] = checked["graph"]
        return result

    def normalize_minimal(self, query: str, data) -> dict:
        graph, errors = minimal_to_v1(data, query)
        if graph is None:
            return {"status": "invalid", "contract": None, "validation": None,
                    "errors": errors, "warnings": [], "trace": []}
        result = self.normalize(query, graph)
        result["minimal"] = data
        return result

    def normalize_generic_graph(self, query: str, graph) -> dict:
        """Proyecta solo cláusulas independientes y conserva relaciones V3 completas."""
        checked = validate_generic_graph(graph, query)
        if not checked["valid"]:
            return {"status": "invalid", "contract": None, "validation": None,
                    "errors": checked["errors"], "warnings": [], "trace": []}
        graph = checked["graph"]
        nodes = {item["id"]: item for item in graph["nodes"]}
        clauses = {item["id"]: item for item in graph["clauses"]}
        related_clauses = {item["clause"] for item in graph["relations"]}
        projection = {"nodes": [], "edges": []}
        projected_targets = {}

        def add(kind, node):
            node_id = f"n{len(projection['nodes'])}"
            projection["nodes"].append({"id": node_id, "kind": kind,
                                        "text": node["text"], "occurrence": node["occurrence"],
                                        "evidence": node["evidence"]})
            return node_id

        for clause in graph["clauses"]:
            node = nodes[clause["target"]]
            if clause["id"] in related_clauses:
                # La cláusula se conserva como condición entendida, no como ambigüedad.
                continue
            kind = "exclude" if clause["intent"] == "exclude" else ("location" if node["kind"] == "location" else clause["intent"])
            projected_targets[clause["id"]] = add(kind, node)
        for node in graph["nodes"]:
            if node["kind"] == "unresolved":
                add("unresolved", node)
        modifiers = {item["id"]: item for item in graph["modifiers"]}
        for link in graph["qualifies"]:
            target = projected_targets.get(link["clause"])
            modifier = modifiers[link["modifier"]]
            if target is None:
                add("unresolved", {"text": link["evidence"], "occurrence": 0,
                                   "evidence": link["evidence"]})
                continue
            source = add(modifier["kind"], modifier)
            projection["edges"].append({"source": source, "target": target,
                                        "relation": "modifies", "evidence": link["evidence"]})
        result = self.normalize(query, projection)
        if result["contract"] is not None:
            modifiers = {item["id"]: item for item in graph["modifiers"]}
            qualifications: dict[str, list[dict]] = {}
            for item in graph["qualifies"]:
                qualifications.setdefault(item["clause"], []).append(item)
            for relation in graph["relations"]:
                clause = clauses[relation["clause"]]
                kinds = {
                    modifiers[item["modifier"]]["kind"]
                    for item in qualifications.get(clause["id"], [])
                }
                # Mandatory wins conservatively if the graph contains conflicting qualifiers.
                requirement = "mandatory" if "mandatory" in kinds else "flexible"
                contract = result["contract"]
                contract["unsupported_conditions"].append({
                    "original_text": relation["evidence"],
                    "reason": f"Relación '{relation['predicate']}' comprendida, pero no soportada por REC",
                    "intent": clause["intent"],
                    "requirement": requirement,
                })
            validation = validate_preferences(result["contract"])
            result["validation"] = validation
            result["status"] = ("needs_clarification" if result["status"] == "needs_clarification"
                                 else validation["status"])
            result["errors"] = validation["errors"]
            result["warnings"] = result["warnings"] + [
                warning for warning in validation["warnings"] if warning not in result["warnings"]
            ]
        result["generic_graph"] = graph
        return result
