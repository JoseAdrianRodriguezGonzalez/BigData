#Extractor de características implícitas (aspectos) por reglas y vocabularios
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class AspectMatch:
    # Representa una coincidencia de aspecto detectada en una reseña
    feature_id: str
    feature_category: str
    feature_value: str
    assertion: str  # "affirmed", "negated", "ambiguous"
    matched_term: str
    text_snippet: str
    is_negated: bool = False
    extraction_method: str = "rule_vocabulary_v1"


@dataclass
class ReviewFeatureSummary:
    # Resumen de un aspecto a nivel de reseña individual
    feature_id: str
    feature_category: str
    feature_value: str
    assertion: str  # "affirmed", "negated", "ambiguous"
    primary_term: str
    primary_snippet: str
    matches: list[AspectMatch]


# Taxonomía estática de respaldo en caso de entorno aislado sin acceso a disco
_FALLBACK_TAXONOMY: dict[str, dict[str, list[str]]] = {
    "clima": {
        "calido": [
            "calido",
            "cálido",
            "caluroso",
            "caliente",
            "calor",
            "bochorno",
            "bochornoso",
            "clima calido",
            "clima cálido",
            "soleado",
            "alta temperatura",
            "altas temperaturas",
        ],
        "tropical": [
            "tropical",
            "tropico",
            "trópico",
            "clima tropical",
            "subtropical",
            "selva tropical",
            "ambiente tropical",
        ],
        "templado": [
            "templado",
            "clima templado",
            "fresco",
            "clima fresco",
            "agradable clima",
            "clima agradable",
            "temperatura agradable",
            "tiempo fresco",
        ],
        "frio": [
            "frio",
            "frío",
            "helado",
            "gelido",
            "gélido",
            "baja temperatura",
            "temperaturas bajas",
            "clima frio",
            "clima frío",
            "heladas",
            "neblina",
            "neblinoso",
            "niebla",
        ],
    },
    "paisaje": {
        "costa": [
            "costa",
            "costero",
            "costera",
            "litoral",
            "bahia",
            "bahía",
            "costas",
            "maritimo",
            "marítimo",
            "frente maritimo",
            "frente marítimo",
            "zona costera",
        ],
        "playa": [
            "playa",
            "playas",
            "playita",
            "playitas",
            "arena blanca",
            "orilla del mar",
            "frente a la playa",
            "mar",
            "frente al mar",
        ],
        "selva": [
            "selva",
            "selvatico",
            "selvático",
            "jungla",
            "vegetacion exuberante",
            "vegetación exuberante",
            "selvas",
            "flora tropical",
            "vegetacion densa",
            "vegetación densa",
        ],
        "cenotes": [
            "cenote",
            "cenotes",
            "ojos de agua",
            "ojo de agua",
            "cenote abierto",
            "cenote cerrado",
            "caverna inundada",
            "rio subterraneo",
            "río subterráneo",
        ],
        "montana": [
            "montana",
            "montaña",
            "montanas",
            "montañas",
            "sierra",
            "cerro",
            "cerros",
            "cordillera",
            "peña",
            "picacho",
            "cumbre",
            "mirador montañoso",
            "paisaje montañoso",
        ],
        "bosque": [
            "bosque",
            "bosques",
            "boscoso",
            "zona boscosa",
            "pinos",
            "encinos",
            "oyameles",
            "arboles",
            "árboles",
        ],
        "desierto": [
            "desierto",
            "semidesierto",
            "arido",
            "árido",
            "zona desertica",
            "zona desértica",
            "dunas",
            "cactaceas",
            "cactáceas",
        ],
    },
    "actividades": {
        "aventura": [
            "aventura",
            "turismo de aventura",
            "deportes extremos",
            "tirolesa",
            "rappel",
            "rafting",
            "canonismo",
            "cañonismo",
            "escalada",
            "cuatrimotos",
            "kayak",
        ],
        "ecoturismo": [
            "ecoturismo",
            "turismo ecologico",
            "turismo ecológico",
            "senderismo",
            "senderos",
            "naturaleza",
            "avistamiento de aves",
            "flora y fauna",
        ],
        "descanso": [
            "descanso",
            "descansar",
            "relajacion",
            "relajación",
            "relajante",
            "sosiego",
            "desconectar",
            "tranquilidad",
            "paz",
        ],
        "wellness": [
            "wellness",
            "bienestar",
            "turismo de salud",
            "spa",
            "temazcal",
            "temazcales",
            "masajes",
            "meditacion",
            "meditación",
            "yoga",
            "aguas termales",
        ],
        "arqueologia": [
            "arqueologia",
            "arqueología",
            "arqueologico",
            "arqueológico",
            "zona arqueologica",
            "zona arqueológica",
            "piramides",
            "pirámides",
            "ruinas",
        ],
        "historia": [
            "historia",
            "historico",
            "histórico",
            "museo",
            "museos",
            "recorrido historico",
            "recorrido histórico",
            "leyendas",
            "independencia",
            "revolucion",
            "revolución",
        ],
        "vida_nocturna": [
            "vida nocturna",
            "ambiente nocturno",
            "antros",
            "bares",
            "noche de fiesta",
            "cocteles",
            "musica en vivo",
            "música en vivo",
        ],
    },
    "gastronomia": {
        "mariscos": [
            "mariscos",
            "pescado",
            "camarones",
            "ceviche",
            "pulpo",
            "aguachile",
            "pescados",
            "pescadores",
            "coctel de camaron",
            "coctel de camarón",
        ],
        "comida_tradicional": [
            "comida tradicional",
            "gastronomia tradicional",
            "gastronomía tradicional",
            "cocina tipica",
            "cocina típica",
            "platillos tipicos",
            "platillos típicos",
            "mole",
            "moles",
            "antojitos",
            "barbacoa",
            "tamales",
            "enchiladas",
            "carnitas",
        ],
        "bebidas": [
            "bebidas tradicionales",
            "bebidas tipicas",
            "bebidas típicas",
            "mezcal",
            "mezcales",
            "tequila",
            "pulque",
            "vino",
            "vinos",
            "vinedos",
            "viñedos",
            "cata",
        ],
        "cafe": [
            "cafe",
            "café",
            "cafeteria",
            "cafetería",
            "cafetales",
            "finca cafetalera",
            "cosecha de cafe",
            "cosecha de café",
            "grano de cafe",
            "grano de café",
        ],
    },
    "arquitectura": {
        "colonial": [
            "colonial",
            "arquitectura colonial",
            "virreinal",
            "casonas coloniales",
            "iglesia colonial",
            "estilo colonial",
            "convento",
            "calles empedradas",
            "quiosco",
        ],
        "prehispanica": [
            "prehispanica",
            "prehispánica",
            "arquitectura prehispanica",
            "arquitectura prehispánica",
            "construcciones indigenas",
            "construcciones indígenas",
            "mesoamericano",
            "mayas",
            "teotihuacano",
        ],
        "rustica": [
            "rustica",
            "rústica",
            "rustico",
            "rústico",
            "arquitectura vernacula",
            "arquitectura vernácula",
            "adobe",
            "teja",
            "cabañas de madera",
            "madera y piedra",
        ],
        "minera": [
            "arquitectura minera",
            "pueblo minero",
            "antiguo mineral",
            "minera",
            "minero",
            "minas",
            "mina historica",
            "mina histórica",
            "tiros de mina",
            "hacienda de beneficio",
        ],
    },
    "tranquilidad": {
        "ambiente_apacible": [
            "apacible",
            "silencioso",
            "calma",
            "serenidad",
            "sin prisas",
            "pueblo tranquilo",
            "ambiente tranquilo",
            "paz mental",
            "remanso de paz",
            "sin ruido",
        ],
        "concurrido": [
            "concurrido",
            "concurrida",
            "multitud",
            "lleno de gente",
            "muy visitado",
            "bullicioso",
            "aglomeracion",
            "aglomeración",
            "saturado",
            "mucha gente",
        ],
        "fiesta": [
            "ambiente festivo",
            "festividad",
            "feria",
            "carnaval",
            "celebracion",
            "celebración",
            "fiestas patronales",
            "fiesta",
            "mariachi",
        ],
    },
    "accesibilidad": {
        "caminable": [
            "caminable",
            "recorrer a pie",
            "calles peatonales",
            "peatonal",
            "todo queda cerca",
            "a pie",
        ],
        "centrico": [
            "centrico",
            "céntrico",
            "en el centro",
            "cerca del centro",
            "cerca de la plaza",
            "zocalo",
            "zócalo",
            "plaza central",
        ],
        "lejano": [
            "lejano",
            "alejado",
            "dificil acceso",
            "difícil acceso",
            "distante",
            "retirado",
            "terraceria",
            "terracería",
            "camino de terraceria",
            "camino de terracería",
        ],
        "vehiculo_necesario": [
            "carro necesario",
            "coche indispensable",
            "vehiculo necesario",
            "vehículo necesario",
            "transporte particular",
            "necesitas coche",
            "necesitas carro",
            "llevar auto",
            "solo en auto",
            "sólo en auto",
        ],
        "ferry": [
            "ferry",
            "ferris",
            "transbordador",
            "transbordadores",
            "lancha",
            "lanchas",
            "barco",
            "barcos",
            "embarcacion",
            "embarcación",
            "embarcaciones",
        ],
    },
}


def load_default_taxonomy(
    ontology_path: Path | str | None = None,
    strict: bool = True,
) -> tuple[dict[str, dict[str, list[str]]], dict[str, dict[str, Any]]]:
    # Carga dinámicamente la taxonomía y reglas desde destination_ontology.json (Fuente Única de Verdad)
    if strict:
        from pipeline.feature_extraction.ontology_loader import load_ontology

        ont = load_ontology(
            path=ontology_path, validate=True, strict=True, allow_fallback=False
        )
        tax = ont.to_aspect_extractor_taxonomy(include_triggers=True)
        rules = ont.get_all_concept_rules()
        return tax, rules
    else:
        try:
            from pipeline.feature_extraction.ontology_loader import load_ontology

            ont = load_ontology(path=ontology_path, validate=False, allow_fallback=True)
            tax = ont.to_aspect_extractor_taxonomy(include_triggers=True)
            rules = ont.get_all_concept_rules()
            return tax, rules
        except Exception:
            return _FALLBACK_TAXONOMY, {}


_INITIAL_TAXONOMY, _INITIAL_RULES = load_default_taxonomy(strict=False)
DEFAULT_TAXONOMY: dict[str, dict[str, list[str]]] = _INITIAL_TAXONOMY

# Partículas de negación en español con ventana contextual de hasta 4 palabras
NEGATION_PATTERNS = [
    r"\bno\b",
    r"\bnunca\b",
    r"\bjam[aá]s\b",
    r"\bsin\b",
    r"\btampoco\b",
    r"\bcero\b",
    r"\bnada\s+de\b",
    r"\blejos\s+de\b",
    r"\bcarece\s+de\b",
    r"\bno\s+hay\b",
    r"\bni\s+un\b",
    r"\bning[uú]n\b",
    r"\bninguna\b",
]
NEGATION_REGEX = re.compile("|".join(NEGATION_PATTERNS), re.IGNORECASE)

# Patrones de ambigüedad / hipotéticos que no permiten afirmar ni negar con certeza
AMBIGUOUS_PATTERNS = [
    r"\bsi\s+tuviera\b",
    r"\bsi\s+hubiera\b",
    r"\bojal[aá]\b",
    r"\bquiz[aá]s?\b",
    r"\btal\s+vez\b",
    r"\bpodr[ií]a\s+tener\b",
    r"\bpens[eé]\s+que\s+hab[ií]a\b",
    r"\bno\s+s[eé]\s+si\b",
    r"\bparec[ií]a\b",
    r"\bsupongo\s+que\b",
]
AMBIGUOUS_REGEX = re.compile("|".join(AMBIGUOUS_PATTERNS), re.IGNORECASE)

# Conectores adversativos que acotan o revierten el alcance de una negación previa
CONTRASTIVE_PATTERNS = [
    r"\bpero\b",
    r"\baunque\b",
    r"\bsin\s+embargo\b",
    r"\bno\s+obstante\b",
    r"\bsino\s+que\b",
]
CONTRASTIVE_REGEX = re.compile("|".join(CONTRASTIVE_PATTERNS), re.IGNORECASE)


def _strip_accents(s: str) -> str:
    # Elimina acentos para permitir comparaciones insensibles a variantes ortográficas
    return "".join(
        c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn"
    )


def extract_snippet(text: str, start: int, end: int, max_len: int = 200) -> str:
    # Genera un snippet centrado en la coincidencia respetando un máximo de 200 caracteres
    if len(text) <= max_len:
        return text

    match_len = end - start
    remaining = max_len - match_len - 6  # 6 caracteres para '...' a ambos lados
    if remaining <= 0:
        return text[start:end][:max_len]

    half = remaining // 2
    prefix_start = max(0, start - half)
    suffix_end = min(len(text), end + half)

    # Ajustar para no cortar palabras abruptamente si es posible
    if prefix_start > 0:
        space_idx = text.find(" ", prefix_start, start)
        if space_idx != -1 and space_idx - prefix_start < 15:
            prefix_start = space_idx + 1

    if suffix_end < len(text):
        space_idx = text.rfind(" ", end, suffix_end)
        if space_idx != -1 and suffix_end - space_idx < 15:
            suffix_end = space_idx

    snippet = text[prefix_start:suffix_end].strip()
    if prefix_start > 0:
        snippet = "..." + snippet
    if suffix_end < len(text):
        snippet = snippet + "..."

    # Garantizar límite duro estricto <= max_len
    if len(snippet) > max_len:
        snippet = snippet[: max_len - 3] + "..."
    return snippet


class AspectExtractor:
    # Extractor extensible basado en reglas y vocabularios léxicos
    def __init__(
        self,
        taxonomy: dict[str, dict[str, list[str]]] | None = None,
        rules: dict[str, dict[str, Any]] | None = None,
        method_name: str = "rule_vocabulary_v1",
        ontology_path: Path | str | None = None,
    ):
        if taxonomy is None:
            # Fuente Única de Verdad: recargar dinámicamente desde destination_ontology.json (strict=True en producción)
            self.taxonomy, loaded_rules = load_default_taxonomy(
                ontology_path=ontology_path, strict=True
            )
            self.rules = rules if rules is not None else loaded_rules
        else:
            self.taxonomy = taxonomy
            self.rules = rules or {}

        self.method_name = method_name
        self._compiled_patterns = self._compile_taxonomy()

    def _compile_taxonomy(self) -> list[tuple[str, str, str, re.Pattern]]:
        # Precompila expresiones regulares por cada término de la taxonomía
        compiled = []
        for category, features in self.taxonomy.items():
            for feature_val, terms in features.items():
                feature_id = f"{category}:{feature_val}"
                # Ordenar términos de mayor a menor longitud para priorizar frases compuestas
                sorted_terms = sorted(terms, key=len, reverse=True)
                for term in sorted_terms:
                    # Coincidencia con frontera de palabra para evitar subcadenas espurias
                    pat_str = r"\b" + re.escape(term) + r"\b"
                    pat = re.compile(pat_str, re.IGNORECASE)
                    compiled.append((feature_id, category, feature_val, pat))
        return compiled

    def extract_from_text(self, text: str) -> list[AspectMatch]:
        # Extrae todas las menciones de aspectos en un texto detectando negaciones y reglas ontológicas
        if not text or not isinstance(text, str):
            return []

        text_lower = text.lower()
        matches = []
        for feature_id, category, feature_val, pattern in self._compiled_patterns:
            concept_rule = self.rules.get(feature_id, {})
            exclusions = concept_rule.get("exclusions", [])
            reqs = concept_rule.get("context_requirements", [])
            triggers = {t.lower() for t in concept_rule.get("lexical_triggers", [])}
            synonyms = {s.lower() for s in concept_rule.get("synonyms", [])}

            for m in pattern.finditer(text):
                start, end = m.span()
                matched_term = m.group()
                matched_lower = matched_term.lower()

                # Ventana de contexto amplia (~60 caracteres antes y después) para reglas semánticas
                c_start = max(0, start - 60)
                c_end = min(len(text), end + 60)
                context_window = text[c_start:c_end].lower()

                # 1. Reglas de exclusión: evitan falsos positivos contextuales (ej. 'quiosco de revistas', 'ruido de fiesta')
                if exclusions and any(
                    re.search(r"\b" + re.escape(excl.lower()) + r"\b", context_window)
                    for excl in exclusions
                ):
                    continue

                # 2. Indicadores insuficientes: si es un trigger que no es sinónimo exacto y requiere contexto
                is_trigger = matched_lower in triggers or matched_term in triggers
                is_synonym = matched_lower in synonyms or matched_term in synonyms
                if reqs and is_trigger and not is_synonym:
                    # Comprobar con frontera de palabra si al menos un término requerido está presente en el texto
                    has_req = any(
                        re.search(r"\b" + re.escape(req.lower()) + r"\b", text_lower)
                        for req in reqs
                    )
                    if not has_req:
                        # Indicador insuficiente sin el contexto requerido
                        continue

                # Ventana previa para detectar negaciones y ambigüedades
                window_start = max(0, start - 100)
                preceding_window = text[window_start:start]

                # 1. Limitar el análisis a la última cláusula.
                # La coma también funciona como separador para evitar que una
                # negación afecte a una idea posterior.
                clause_boundaries = [
                    preceding_window.rfind("."),
                    preceding_window.rfind(","),
                    preceding_window.rfind(";"),
                    preceding_window.rfind("!"),
                    preceding_window.rfind("?"),
                    preceding_window.rfind(":"),
                    preceding_window.rfind("\n"),
                ]

                last_boundary = max(clause_boundaries)

                if last_boundary != -1:
                    preceding_window = preceding_window[last_boundary + 1:]

                # 2. Limitar también el alcance de conectores causales o consecutivos.
                # Ejemplo: "No hay ruido, así que se puede descansar".
                CAUSAL_REGEX = re.compile(
                    r"\b(?:así\s+que|por\s+eso|por\s+lo\s+tanto|"
                    r"por\s+consiguiente|entonces|de\s+modo\s+que|"
                    r"de\s+manera\s+que)\b",
                    re.IGNORECASE,
                )

                causal_matches = list(CAUSAL_REGEX.finditer(preceding_window))

                if causal_matches:
                    preceding_window = preceding_window[causal_matches[-1].end():]

                # 3. Considerar únicamente las cinco palabras anteriores a la característica.
                # Esto permite detectar expresiones como:
                # "no es tranquilo", "nunca está limpio", "no hay mucha gente".
                preceding_words = re.findall(
                    r"\b[\wáéíóúüñ]+\b",
                    preceding_window.lower()
                )

                local_context = " ".join(preceding_words[-5:])

                # 4. Determinar la afirmación.
                # La ambigüedad tiene prioridad sobre la negación.
                if AMBIGUOUS_REGEX.search(local_context):
                    assertion = "ambiguous"
                elif NEGATION_REGEX.search(local_context):
                    assertion = "negated"
                else:
                    assertion = "affirmed"

                is_negated = assertion == "negated"
                snippet = extract_snippet(text, start, end, max_len=200)

                matches.append(
                    AspectMatch(
                        feature_id=feature_id,
                        feature_category=category,
                        feature_value=feature_val,
                        assertion=assertion,
                        matched_term=matched_term,
                        text_snippet=snippet,
                        is_negated=is_negated,
                        extraction_method=self.method_name,
                    )
                )

        return matches

    def extract_review_features(
        self, text: str, title: str | None = None
    ) -> dict[str, ReviewFeatureSummary]:
        # Agrupa todas las menciones a nivel de reseña y título determinando su afirmación dominante sin doble conteo
        raw_matches: list[AspectMatch] = []
        if title and str(title).strip():
            raw_matches.extend(self.extract_from_text(str(title).strip()))
        if text and str(text).strip():
            raw_matches.extend(self.extract_from_text(str(text).strip()))

        grouped: dict[str, list[AspectMatch]] = {}
        for m in raw_matches:
            grouped.setdefault(m.feature_id, []).append(m)

        summaries: dict[str, ReviewFeatureSummary] = {}
        for f_id, matches in grouped.items():
            cat = matches[0].feature_category
            val = matches[0].feature_value
            assertions = [m.assertion for m in matches]

            has_affirmed = "affirmed" in assertions
            has_negated = "negated" in assertions

            if has_affirmed and not has_negated:
                review_assertion = "affirmed"
                primary = next(m for m in matches if m.assertion == "affirmed")
            elif has_negated and not has_affirmed:
                review_assertion = "negated"
                primary = next(m for m in matches if m.assertion == "negated")
            else:
                # Conflicto entre afirmación y negación en el mismo documento, o sólo contexto ambiguo
                review_assertion = "ambiguous"
                primary = matches[0]

            summaries[f_id] = ReviewFeatureSummary(
                feature_id=f_id,
                feature_category=cat,
                feature_value=val,
                assertion=review_assertion,
                primary_term=primary.matched_term,
                primary_snippet=primary.text_snippet,
                matches=matches,
            )
        return summaries

    def extract_document_features(
        self, title: str, review: str
    ) -> dict[str, ReviewFeatureSummary]:
        return self.extract_review_features(text=review, title=title)

    def extract_unique_features_per_review(
        self, text: str
    ) -> dict[str, tuple[bool, str, str, str, str]]:
        # Deduplica características a nivel de reseña manteniendo compatibilidad de tupla de 5 elementos
        summaries = self.extract_review_features(text)
        features: dict[str, tuple[bool, str, str, str, str]] = {}
        for f_id, s in summaries.items():
            is_pos = s.assertion == "affirmed"
            features[f_id] = (
                is_pos,
                s.feature_category,
                s.feature_value,
                s.primary_term,
                s.primary_snippet,
            )
        return features
