"""Contrato interno de segmentación; no sustituye REC-01 ni interpreta conceptos."""

LISTAS = ("busca", "evita", "excluye_destinos", "ubicaciones")
TIPOS_SENAL = ("obligatoriedad", "flexibilidad", "importancia")
CLAVES = {*LISTAS, "no_resueltas", "senales"}

SEGMENTATION_SCHEMA = {
    "type": "object",
    "properties": {
        **{k: {"type": "array", "items": {"type": "string"}} for k in LISTAS},
        "no_resueltas": {"type": "array", "items": {
            "type": "object", "properties": {
                "texto": {"type": "string"}, "razon": {"type": "string"}},
            "required": ["texto", "razon"], "additionalProperties": False}},
        "senales": {"type": "array", "items": {
            "type": "object", "properties": {
                "texto": {"type": "string"}, "preferencia": {"type": "string"},
                "tipo": {"type": "string", "enum": list(TIPOS_SENAL)}},
            "required": ["texto", "preferencia", "tipo"], "additionalProperties": False}},
    },
    "required": sorted(CLAVES), "additionalProperties": False,
}


def validate_segmentation(data, query, *, legacy=False):
    """Errores separados por dimensión. No valida corrección semántica ni omisiones."""
    errors = []

    def error(dimension, message):
        errors.append({"dimension": dimension, "message": message})

    keys = CLAVES - {"senales"} if legacy else CLAVES
    if not isinstance(data, dict) or set(data) != keys:
        error("structure", "Objeto o claves incorrectas")
        return errors
    seen = set()
    for key in sorted(keys - {"senales"}):
        if not isinstance(data[key], list):
            error("structure", f"{key}: se esperaba una lista")
            continue
        for item in data[key]:
            if key == "no_resueltas":
                if (not isinstance(item, dict) or set(item) != {"texto", "razon"}
                        or not isinstance(item["razon"], str) or not item["razon"].strip()):
                    error("structure", "no_resueltas: texto/razon inválidos")
                    continue
                item = item["texto"]
            if not isinstance(item, str) or not item.strip() or item not in query:
                error("literalness", f"{key}: fragmento no literal {item!r}")
                continue
            if item in seen:
                error("duplicates", f"Fragmento duplicado: {item!r}")
            seen.add(item)
    if legacy:
        return errors
    if not isinstance(data["senales"], list):
        error("structure", "senales: se esperaba una lista")
        return errors
    signals = set()
    targets = [x for k in ("busca", "evita", "ubicaciones")
               if isinstance(data[k], list) for x in data[k] if isinstance(x, str)]
    for signal in data["senales"]:
        if (not isinstance(signal, dict) or set(signal) != {"texto", "preferencia", "tipo"}
                or any(not isinstance(signal[k], str) or not signal[k].strip() for k in signal)
                or signal["tipo"] not in TIPOS_SENAL):
            error("structure", "Señal inválida")
            continue
        if signal["texto"] not in query or signal["preferencia"] not in query:
            error("literalness", f"Señal no literal: {signal!r}")
        if signal["preferencia"] not in targets:
            error("signal_link", f"Señal sin preferencia exacta: {signal!r}")
        identity = tuple(signal[k] for k in ("texto", "preferencia", "tipo"))
        if identity in signals:
            error("duplicates", f"Señal duplicada: {signal!r}")
        signals.add(identity)
    return errors
