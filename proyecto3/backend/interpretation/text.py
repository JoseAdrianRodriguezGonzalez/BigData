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

    Sin occurrence se exige una coincidencia única. No se corrige ni realinea
    texto parafraseado, mayúsculas o acentos distintos.
    """
    if not isinstance(fragment, str) or not fragment.strip():
        raise ValueError("Fragmento vacío o no textual")
    matches = list(re.finditer(re.escape(fragment), original))
    if occurrence is None:
        if len(matches) != 1:
            raise ValueError("Fragmento ausente o ambiguo; indicar su aparición")
        occurrence = 0
    if type(occurrence) is not int or occurrence < 0 or occurrence >= len(matches):
        raise ValueError("Aparición inexistente")
    match = matches[occurrence]
    return {"start": match.start(), "end": match.end(), "text": original[match.start():match.end()]}
