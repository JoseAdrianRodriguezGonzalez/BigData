"""Evaluación reproducible del prompt de #174; no es el cliente de producción."""
import argparse
import json
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.interpretation.prompts import build_interpretation_messages, ejemplos_del_prompt

LISTAS = ("busca", "evita", "excluye_destinos", "ubicaciones")
CLAVES = {*LISTAS, "no_resueltas"}
SCHEMA_PROVISIONAL = {
    "type": "object",
    "properties": {
        **{clave: {"type": "array", "items": {"type": "string"}} for clave in LISTAS},
        "no_resueltas": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"texto": {"type": "string"}, "razon": {"type": "string"}},
                "required": ["texto", "razon"],
                "additionalProperties": False,
            },
        },
    },
    "required": sorted(CLAVES),
    "additionalProperties": False,
}

# Anclas mínimas por lista: permiten segmentaciones distintas, pero no omisiones.
CASOS_NUEVOS = [
    ("Quiero playas cálidas", {"busca": ["playas", "cálidas"]}),
    ("Busco un pueblo colonial con comida tradicional, sin fiesta, y nada de Tulum",
     {"busca": ["colonial", "comida tradicional"], "evita": ["fiesta"],
      "excluye_destinos": ["Tulum"]}),
    ("Playa tranquila para descansar en el mar", {"busca": ["Playa", "tranquila", "descansar"]}),
    ("Quiero cenotes en Yucatán, excepto Bacalar",
     {"busca": ["cenotes"], "ubicaciones": ["Yucatán"], "excluye_destinos": ["Bacalar"]}),
]


def limpiar(texto):
    texto = texto.strip()
    if texto.startswith("```") and texto.endswith("```"):
        texto = texto.split("\n", 1)[-1].rsplit("```", 1)[0]
    return texto.strip()


def validar(data, consulta, anclas):
    if not isinstance(data, dict) or set(data) != CLAVES:
        return ["Objeto o claves incorrectas"]
    errores, vistos = [], set()
    for clave in sorted(CLAVES):
        if not isinstance(data[clave], list):
            errores.append(f"{clave}: se esperaba una lista")
            continue
        fragmentos = []
        for item in data[clave]:
            if clave == "no_resueltas":
                if (not isinstance(item, dict) or set(item) != {"texto", "razon"}
                        or not isinstance(item["razon"], str) or not item["razon"].strip()):
                    errores.append("no_resueltas: texto/razon inválidos")
                    continue
                item = item["texto"]
            if not isinstance(item, str) or not item.strip() or item not in consulta:
                errores.append(f"{clave}: fragmento no literal {item!r}")
                continue
            if item in vistos:
                errores.append(f"Fragmento duplicado: {item!r}")
            vistos.add(item)
            fragmentos.append(item)
        for ancla in anclas.get(clave, []):
            if not any(ancla.casefold() in texto.casefold() for texto in fragmentos):
                errores.append(f"{clave}: falta {ancla!r}")
    return errores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--modelo", default="qwen2.5:1.5b")
    parser.add_argument("--url", default="http://localhost:11434/api/chat")
    parser.add_argument("--format", action="store_true")
    args = parser.parse_args()
    casos = []
    for consulta, esperado in ejemplos_del_prompt():
        anclas = {clave: esperado[clave] for clave in LISTAS}
        anclas["no_resueltas"] = [item["texto"] for item in esperado["no_resueltas"]]
        casos.append((consulta, anclas, "ejemplo"))
    casos.extend((q, a, "nueva") for q, a in CASOS_NUEVOS)
    pasados = 0
    print(f"Modelo={args.modelo}; format={args.format}; temperatura=0; ctx=8192")
    for consulta, anclas, origen in casos:
        payload = {
            "model": args.modelo, "messages": build_interpretation_messages(consulta),
            "stream": False,
            "options": {"temperature": 0.0, "num_ctx": 8192, "num_predict": 512},
        }
        if args.format:
            payload["format"] = SCHEMA_PROVISIONAL
        salida = ""
        try:
            req = urllib.request.Request(args.url, data=json.dumps(payload).encode(),
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=180) as respuesta:
                respuesta = json.load(respuesta)
            salida = respuesta["message"]["content"]
            errores = validar(json.loads(limpiar(salida)), consulta, anclas)
            if respuesta.get("done_reason") == "length":
                errores.append("Generación truncada")
        except (ValueError, OSError, KeyError) as exc:
            errores = [str(exc)]
        pasados += not errores
        print(f"[{'FAIL' if errores else 'PASS'}] ({origen}) {consulta}")
        print(salida)
        for error in errores:
            print(f"  ! {error}")
    print(f"RESULTADO: {pasados}/{len(casos)}")
    return 0 if pasados == len(casos) else 1


if __name__ == "__main__":
    sys.exit(main())
