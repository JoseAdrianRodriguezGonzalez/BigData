"""Comparaciones normalizadas sin alterar las evidencias del usuario."""
import re
import unicodedata


def comparison_key(text: str, *, accent_insensitive: bool = False) -> str:
    value = unicodedata.normalize("NFC", text).casefold()
    if accent_insensitive:
        value = "".join(c for c in unicodedata.normalize("NFD", value)
                        if unicodedata.category(c) != "Mn")
    return " ".join(value.replace("_", " ").split())


def locate_span(original: str, fragment: str, occurrence: int | None = None) -> dict:
    """Posiciones Python [start:end] del original, nunca de la vista normalizada.

    Sin occurrence se exige una coincidencia única. Admite solo equivalencia de
    espacios y Unicode canónico; no acepta paráfrasis, cambios de caso ni acentos.
    """
    if not isinstance(fragment, str) or not fragment.strip():
        raise ValueError("Fragmento vacío o no textual")
    normalized, starts, ends = _nfc_with_offsets(original)
    normalized_fragment = unicodedata.normalize("NFC", fragment)
    parts = re.split(r"(\s+)", normalized_fragment)
    pattern = "".join(r"\s+" if part.isspace() else re.escape(part) for part in parts)
    matches = list(re.finditer(pattern, normalized))
    if occurrence is None:
        if len(matches) != 1:
            raise ValueError("Fragmento ausente o ambiguo; indicar su aparición")
        occurrence = 0
    if type(occurrence) is not int or occurrence < 0 or occurrence >= len(matches):
        raise ValueError("Aparición inexistente")
    match = matches[occurrence]
    start = starts[match.start()]
    end = ends[match.end() - 1]
    return {"start": start, "end": end, "text": original[start:end]}


def recover_case_literal(original: str, fragment: str, occurrence: int | None = None) -> dict:
    """Recupera la grafía original cuando el modelo solo alteró mayúsculas/minúsculas."""
    if not isinstance(fragment, str) or not fragment.strip():
        raise ValueError("Fragmento vacío o no textual")
    normalized, starts, ends = _nfc_with_offsets(original)
    normalized_fragment = unicodedata.normalize("NFC", fragment)
    parts = re.split(r"(\s+)", normalized_fragment)
    pattern = "".join(r"\s+" if part.isspace() else re.escape(part) for part in parts)
    matches = list(re.finditer(pattern, normalized, flags=re.IGNORECASE))
    if occurrence is None:
        if len(matches) != 1:
            raise ValueError("Fragmento ausente o ambiguo; indicar su aparición")
        occurrence = 0
    if type(occurrence) is not int or occurrence < 0 or occurrence >= len(matches):
        raise ValueError("Aparición inexistente")
    match = matches[occurrence]
    return {"start": starts[match.start()], "end": ends[match.end() - 1],
            "text": original[starts[match.start()]:ends[match.end() - 1]]}


def _nfc_with_offsets(value: str) -> tuple[str, list[int], list[int]]:
    """Normaliza por grafema y conserva los offsets del texto original."""
    clusters: list[tuple[str, int, int]] = []
    start = 0
    for index, char in enumerate(value):
        if index and not unicodedata.combining(char):
            clusters.append((value[start:index], start, index))
            start = index
    if value:
        clusters.append((value[start:], start, len(value)))
    normalized, starts, ends = [], [], []
    for cluster, source_start, source_end in clusters:
        converted = unicodedata.normalize("NFC", cluster)
        normalized.append(converted)
        starts.extend([source_start] * len(converted))
        ends.extend([source_end] * len(converted))
    return "".join(normalized), starts, ends
