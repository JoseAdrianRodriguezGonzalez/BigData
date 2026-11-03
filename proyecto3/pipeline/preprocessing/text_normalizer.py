#Limpieza y normalización pura de texto
import re
import unicodedata
import ftfy

from .config import TRANSLATE_TABLE

# Regex para letras con acentos
SEMI_TOKEN_RE = re.compile(r"([a-zA-ZáéíóúÁÉÍÓÚüÜ]+);([a-zA-ZáéíóúÁÉÍÓÚüÜ]+)")
WS_COLLAPSE_RE = re.compile(r"\s+")


def clean_text(text: str, vocab_nn: set[str] | None = None) -> str:
    # Función pura e idempotente para normalización de texto
    if not text:
        return ""

    # 1. Reparar doble codificación UTF-8 solo con fix_encoding
    text = ftfy.fix_encoding(text)

    # 2. Reparar patrón ';' de forma conservadora con vocabulario
    if vocab_nn and ";" in text:

        def _replace_semi(match: re.Match) -> str:
            token = match.group(0)
            left = match.group(1)
            right = match.group(2)
            # Respetar mayúsculas si ambas letras son mayúsculas
            rep = "Ñ" if (left.isupper() and right.isupper()) else "ñ"
            candidate = f"{left}{rep}{right}"
            if candidate.lower() in vocab_nn:
                return candidate
            return token

        text = SEMI_TOKEN_RE.sub(_replace_semi, text)

    # 3. Normalización NFC
    text = unicodedata.normalize("NFC", text)

    # 4. Eliminar invisibles, controles Cc no-whitespace y sustituir espacios Unicode
    text = text.translate(TRANSLATE_TABLE)

    # 5. Colapsar todo whitespace a un solo espacio y strip
    return WS_COLLAPSE_RE.sub(" ", text).strip()


def clean_text_with_flags(
    text: str, vocab_nn: set[str] | None = None
) -> tuple[str, bool, bool]:
    # Variante que retorna el texto limpio y banderas de cambios específicos
    if not text:
        return "", False, False

    # Detección de corrección UTF-8
    after_utf8 = ftfy.fix_encoding(text)
    fixed_utf8 = after_utf8 != text
    text_curr = after_utf8

    # Detección de corrección de punto y coma
    fixed_semi = False
    if vocab_nn and ";" in text_curr:

        def _replace_semi(match: re.Match) -> str:
            nonlocal fixed_semi
            token = match.group(0)
            left = match.group(1)
            right = match.group(2)
            rep = "Ñ" if (left.isupper() and right.isupper()) else "ñ"
            candidate = f"{left}{rep}{right}"
            if candidate.lower() in vocab_nn:
                fixed_semi = True
                return candidate
            return token

        text_curr = SEMI_TOKEN_RE.sub(_replace_semi, text_curr)

    # Normalización NFC
    text_curr = unicodedata.normalize("NFC", text_curr)

    # Invisibles y espacios
    text_curr = text_curr.translate(TRANSLATE_TABLE)

    # Whitespace collapse y strip
    cleaned = WS_COLLAPSE_RE.sub(" ", text_curr).strip()
    return cleaned, fixed_utf8, fixed_semi
