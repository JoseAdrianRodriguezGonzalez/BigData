"""Smoke test de LLM-01 (#170): inferencia local y salida estructurada.

Ejecuta cada modelo finalista vía Ollama HTTP (localhost:11434) contra las dos
tareas del sistema:
  A) Interpretación de consultas: consulta en español -> JSON estructurado
     (schema PROVISIONAL: el contrato definitivo se define en REC-01 #136).
  B) Explicación fundamentada: pueblo + evidencias reales del dataset
     Rest-Mex -> explicación en español citando solo la evidencia.

Uso:
    python experiments/llm01_smoke_test.py            # set completo
    python experiments/llm01_smoke_test.py qwen2.5:1.5b
Los outputs crudos se guardan en experiments/llm01_outputs/ (ignorado por git).
La síntesis cualitativa se registra en docs/llm-01-smoke-results.md.
"""

from __future__ import annotations

import csv
import json
import random
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_CSV = ROOT / "data" / "raw" / "Rest-Mex_2025_train.csv"
OUT_DIR = ROOT / "experiments" / "llm01_outputs"

OLLAMA = "http://localhost:11434"

# Schema provisional para la interpretación (contrastar con REC-01 #136).
SCHEMA = {
    "type": "object",
    "properties": {
        "atributos_deseados": {
            "type": "array",
            "items": {"type": "string"},
        },
        "atributos_rechazados": {
            "type": "array",
            "items": {"type": "string"},
        },
        "restricciones": {
            "type": "array",
            "items": {"type": "string"},
        },
        "ambiguedades": {
            "type": "array",
            "items": {"type": "string"},
        },
    },
    "required": ["atributos_deseados", "atributos_rechazados", "restricciones", "ambiguedades"],
}

# Consultas de dificultad creciente (la 3 cubre negaciones y preferencias múltiples,
# el caso también probado por REC en #176).
CONSULTAS = [
    ("simple", "Quiero un pueblo tranquilo para descansar un fin de semana."),
    (
        "restriccion",
        "Busco un pueblo colonial cerca de la playa con comida barata, pero que NO sea muy turístico.",
    ),
    (
        "compleja",
        "Voy de viaje con niños pequeños y odio el calor y los lugares llenos de gente; me gustan los museos y la comida regional, aunque no sé si prefiero montaña o mar.",
    ),
]

INTERP_SYSTEM = (
    "Eres el componente de interpretación de un sistema de recomendación turística. "
    "Recibes la consulta de un usuario en español y la conviertes a preferencias estructuradas. "
    "Define preferencias explícitas como atributos_deseados; los rechazos marcados por el usuario "
    "('no me gusta X', 'que no sea X') van a atributos_rechazados; los límites objetivos "
    "(número de personas, presupuesto) a restricciones; y todo aquello que esté declarado de forma "
    "ambigua o incierta ('no sé si prefiero X o Y') a ambiguedades. Responde en español."
)

EXPL_SYSTEM = (
    "Eres el componente de explicación de un sistema de recomendación turística. "
    "Te presentan un pueblo recomendado y una lista de evidencias: fragmentos reales de reseñas "
    "extraídos del dataset. Escribe una explicación breve en español (3 a 5 oraciones) que justifique "
    "POR QUÉ el pueblo es pertinente, citando únicamente atributos respaldados por las evidencias. "
    "No inventes características, clima, actividades ni atributos que no aparecen en las evidencias. "
    "Si la evidencia es insuficiente, dilo honestamente en lugar de suponer."
)

MODELOS: dict[str, dict] = {
    "qwen2.5:1.5b": {},
    "qwen2.5:3b": {},
    "llama3.2:3b": {},
    "qwen3:1.7b": {"system_suffix": "\n/no_think", "extra": {"think": False}},
}


def llamar_ollama(model: str, system: str, user: str, expect_json: bool, extra: dict) -> tuple[str, float, str]:
    """Ejecuta una llamada; regresa (respuesta, latencia_seg, error)."""
    payload: dict = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "stream": False,
        "options": {"num_ctx": 8192, "temperature": 0.1},
    }
    if expect_json:
        payload["format"] = SCHEMA
    payload.update(extra)
    req = urllib.request.Request(
        f"{OLLAMA}/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=180) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        lat = time.perf_counter() - t0
        return data["message"]["content"], lat, ""
    except Exception as exc:  # noqa: BLE001 - el smoke test reporta cualquier error
        return "", time.perf_counter() - t0, f"{type(exc).__name__}: {exc}"


def cargar_evidencias() -> dict[str, list[dict]]:
    """Toma reseñas reales de dos pueblos como evidencias de ejemplo."""
    random.seed(42)
    with open(RAW_CSV, encoding="utf-8", newline="") as fh:
        filas = list(csv.DictReader(fh))
    por_pueblo: dict[str, list[dict]] = {}
    for town in ("Palenque", "San_Cristobal_de_las_Casas"):
        candidatos = [
            f for f in filas if f["Town"] == town and 80 <= len(f["Review"]) <= 600
        ]
        por_pueblo[town] = random.sample(candidatos, 3) if len(candidatos) >= 3 else candidatos[:3]
    return por_pueblo


def construir_prompt_explicacion(pueblo: str, tipo: str, evidencias: list[dict]) -> str:
    fragmentos = []
    for i, e in enumerate(evidencias, 1):
        fragmentos.append(
            f"[Evidencia {i}] Título: {e['Title']!r}\n Reseña: {e['Review']!r}\n (Tipo: {e['Type']}, Polaridad: {e['Polarity']})"
        )
    return (
        f"Pueblo recomendado: {pueblo} ({tipo}).\n\nEvidencias del dataset:\n"
        + "\n\n".join(fragmentos)
        + "\n\nEscribe la explicación de por qué este pueblo es pertinente para un turista "
        "que busca cultura y comida regional, basándote solamente en las evidencias."
    )


def validar_json(texto: str) -> tuple[bool, str]:
    try:
        data = json.loads(texto)
    except json.JSONDecodeError as exc:
        return False, f"JSON inválido: {exc}"
    faltan = [k for k in SCHEMA["required"] if k not in data]
    if faltan:
        return False, f"Campos faltantes: {faltan}"
    for k in SCHEMA["required"]:
        if not isinstance(data[k], list):
            return False, f"'{k}' no es lista"
    return True, "ok"


def checar_explicacion(texto: str, evidencias: list[dict]) -> tuple[bool, str]:
    lento = len(texto.strip()) < 50
    oraciones = len(texto.split(".")) if "." in texto else 1
    tokens_ev = {
        t.lower()
        for e in evidencias
        for t in (e["Review"] + " " + e["Title"]).split()
        if len(t) > 4 and t.isalpha()
    }
    presentes = sum(1 for t in tokens_ev if t in texto.lower())
    if lento:
        return False, "explicación demasiado corta o vacía"
    if presentes == 0:
        return False, "no comparte ninguna palabra con las evidencias (posible invención)"
    return True, f"{presentes} términos de evidencia presentes; {oraciones} oraciones"


def correr_modelo(model: str, cfg: dict, evidencias: dict[str, list[dict]]) -> dict:
    extra = dict(cfg.get("extra", {}))
    system = INTERP_SYSTEM + cfg.get("system_suffix", "")
    print(f"\n=== {model} ===")
    resultados = {"modelo": model, "tarea_a": [], "tarea_b": []}
    for nombre, consulta in CONSULTAS:
        user = consulta + cfg.get("system_suffix", "")
        resp, lat, err = llamar_ollama(model, system, user, True, extra)
        ok, detalle = validar_json(resp) if not err else (False, err)
        status = "PASS" if ok else "FAIL"
        print(f"  A/{nombre}: {status} ({lat:.1f}s) {detalle}")
        resultados["tarea_a"].append(
            {"caso": nombre, "ok": ok, "detalle": detalle, "latencia": round(lat, 2), "salida": resp[:2000]}
        )
    for pueblo, listas in evidencias.items():
        listado = listas["evidencias"]
        user = construir_prompt_explicacion(pueblo, listas["tipo"], listado)
        resp, lat, err = llamar_ollama(model, EXPL_SYSTEM + cfg.get("system_suffix", ""), user, False, extra)
        ok, detalle = checar_explicacion(resp, listado) if not err else (False, err)
        status = "PASS" if ok else "FAIL"
        print(f"  B/{pueblo}: {status} ({lat:.1f}s) {detalle}")
        resultados["tarea_b"].append(
            {"caso": f"explicacion/{pueblo}", "ok": ok, "detalle": detalle, "latencia": round(lat, 2), "salida": resp[:3000]}
        )
    return resultados


def main() -> int:
    if not RAW_CSV.exists():
        print(f"Falta el dataset en {RAW_CSV} (ver data/raw/Rest-Mex_2025_train.csv)")
        return 2
    modelos = sys.argv[1:] or list(MODELOS)
    evidencias_puro = cargar_evidencias()
    estructurado = {}
    for town, evs in evidencias_puro.items():
        estructurado[town] = {
            "tipo": evs[0]["Type"] if evs else "n/a",
            "evidencias": evs,
        }
    OUT_DIR.mkdir(exist_ok=True)
    todo = {}
    for m in modelos:
        if m not in MODELOS:
            print(f"Modelo desconocido: {m}; válidos: {list(MODELOS)}")
            return 2
        todo[m] = correr_modelo(m, MODELOS[m], estructurado)
    ts = time.strftime("%Y%m%d-%H%M%S")
    out = OUT_DIR / f"smoke_{ts}.json"
    out.write_text(json.dumps(todo, ensure_ascii=False, indent=1), encoding="utf-8")
    pasa = {
        m: all(r["ok"] for r in v["tarea_a"] + v["tarea_b"]) for m, v in todo.items()
    }
    print("\n=== RESUMEN ===")
    for m, v in pasa.items():
        print(f"  {m}: {'PASS' if v else 'FAIL'}")
    print(f"Outputs crudos: {out}")
    return 0 if any(pasa.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
