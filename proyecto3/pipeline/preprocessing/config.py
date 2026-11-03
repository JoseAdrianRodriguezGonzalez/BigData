#Rutas y constantes de DATA-02
import unicodedata
from pipeline.paths import (
    ROOT,
    DATA_DIR,
    ARTIFACTS_DIR,
    REPORTS_DIR as BASE_REPORTS_DIR,
)

REPORTS_DIR = BASE_REPORTS_DIR / "data02"

__all__ = [
    "ROOT",
    "DATA_DIR",
    "ARTIFACTS_DIR",
    "REPORTS_DIR",
    "INVISIBLES",
    "TRANSLATE_TABLE",
    "NEGATION_WORDS",
]

# Caracteres invisibles a eliminar
INVISIBLES = {"\u200b", "\u200c", "\u200d", "\ufeff", "\u00ad"}

# Construcción de tabla de traducción eficiente
TRANSLATE_TABLE = {ord(c): None for c in INVISIBLES}
for cp in range(0x110000):
    c = chr(cp)
    cat = unicodedata.category(c)
    if cat == "Cc" and c not in "\t\n\r ":
        TRANSLATE_TABLE[cp] = None
    elif cat == "Zs" and c != " ":
        TRANSLATE_TABLE[cp] = " "

# Palabras de negación para chequeo de invarianza
NEGATION_WORDS = ["no", "nunca", "sin", "tampoco", "ni", "nada"]
