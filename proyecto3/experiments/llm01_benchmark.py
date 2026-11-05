"""Benchmark formal de memoria (VRAM) y latencia — LLM-01.3 (#171).

Mide, por modelo finalista vía Ollama HTTP:

  * VRAM pico y baseline (muestreo nvidia-smi a ~200 ms)
  * Latencia fría (tras descarga con keep_alive=0) y estable (promedio/std de N corridas)
  * Throughput de prefill y generación (métricas internas de Ollama)
  * Escalado con el tamaño del contexto de evidencia (2/6/10 reseñas reales)
  * Efecto de num_ctx (4096 vs 8192) sobre VRAM y latencia
  * Cabeza final: VRAM con DOS modelos residentes a la vez
    (configuración híbrida de #168 / los dos endpoints del docker-compose)

Salidas: JSON crudo en experiments/llm01_outputs/ + resumen en consola.
La síntesis se registra en docs/llm-01-benchmark.md.

Uso:
    python experiments/llm01_benchmark.py            # matriz completa
    python experiments/llm01_benchmark.py --model qwen2.5:1.5b
    python experiments/llm01_benchmark.py --pairs    # solo la prueba de duplas
    python experiments/llm01_benchmark.py --quick    # 1 modelo, 1 nf_ctx (debug)
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_CSV = ROOT / "data" / "raw" / "Rest-Mex_2025_train.csv"
OUT_DIR = ROOT / "experiments" / "llm01_outputs"

OLLAMA = "http://localhost:11434"
MODELOS = ["qwen2.5:1.5b", "qwen2.5:3b", "llama3.2:3b", "qwen3:1.7b"]
NUM_CTX_S = [4096, 8192]
N_EV_S = [2, 6, 10]
N_WARM = 3
PAIRS = [("qwen2.5:1.5b", "qwen3:1.7b"), ("qwen2.5:3b", "llama3.2:3b")]

INTERP_SYSTEM = (
    "Eres el componente de interpretación de un sistema de recomendación turística. "
    "Recibes la consulta de un usuario en español y la conviertes a preferencias estructuradas. "
    "Define preferencias explícitas como atributos_deseados; los rechazos del usuario van a "
    "atributos_rechazados; los límites objetivos a restricciones; lo ambiguo a ambiguedades. "
    "Responde en español."
)
EXPL_SYSTEM = (
    "Eres el componente de explicación de un sistema de recomendación turística. "
    "Te presentan un pueblo recomendado y evidencias reales del dataset. Escribe una explicación "
    "breve en español (3 a 5 oraciones) que justifique por qué el pueblo es pertinente, citando "
    "únicamente atributos respaldados por las evidencias. No inventes características."
)

CONSULTAS = [
    "Quiero un pueblo tranquilo para descansar un fin de semana.",
    "Busco un pueblo colonial cerca de la playa con comida barata, pero que NO sea muy turístico.",
    "Viajo con niños pequeños y odio el calor y los lugares llenos de gente; me gustan los museos "
    "y la comida regional, aunque no sé si prefiero montaña o mar.",
]

QWEN3_SUFFIX = "\n/no_think"


class VramSampler:
    """Muestrea memoria usada de la GPU mientras está 'abierto' (con start)."""

    def __init__(self) -> None:
        self._stopevent = threading.Event()
        self._thread: threading.Thread | None = None
        self.peak_mb = 0
        self.samples: list[int] = []

    def start(self) -> None:
        self._stopevent.clear()
        self.peak_mb = 0
        self.samples = []
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stopevent.is_set():
            try:
                out = subprocess.run(
                    ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, timeout=5,
                ).stdout.strip().splitlines()
                mb = int(out[0])
            except Exception:
                mb = 0
            self.peak_mb = max(self.peak_mb, mb)
            self.samples.append(mb)
            self._stopevent.wait(0.2)

    def baseline(self, secs: float = 2.0) -> int:
        """Media de MB en idle durante ~secs segundos."""
        self.start()
        time.sleep(secs)
        med = int(statistics.mean(self.samples)) if self.samples else 0
        self.peak_mb = 0
        self.samples = []
        self._stopevent.set()
        self._thread.join(timeout=2)
        return med

    def stop(self) -> tuple[int, int]:
        """Detiene el muestreo; regresa (pico_mb, muestra_max_al_cerrar)."""
        self._stopevent.set()
        if self._thread:
            self._thread.join(timeout=2)
        return self.peak_mb, (max(self.samples) if self.samples else 0)


def ollama_post(path: str, payload: dict, timeout: int = 300) -> dict:
    req = urllib.request.Request(
        f"{OLLAMA}{path}",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def descargar_modelo(model: str) -> None:
    """Fuerza la descarga del modelo de la GPU (keep_alive=0)."""
    try:
        ollama_post("/api/generate", {"model": model, "prompt": "", "keep_alive": 0}, timeout=60)
    except Exception:
        pass
    time.sleep(2)


def estado_gpu() -> dict:
    req = urllib.request.Request(f"{OLLAMA}/api/ps")
    with urllib.request.urlopen(req, timeout=15) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return {m["name"]: m.get("size_vram", 0) for m in data if "name" in m}


def chat(model: str, system: str, user: str, json_schema: dict | None, num_ctx: int,
         extra: dict | None = None) -> tuple[str, dict, float, str]:
    """Llamada chat; regresa (texto, métricas, latencia, error)."""
    payload: dict = {
        "model": model,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "stream": False,
        "options": {"num_ctx": num_ctx, "temperature": 0.1},
        "keep_alive": "15m",
    }
    if json_schema:
        payload["format"] = json_schema
    if extra:
        payload.update(extra)
    t0 = time.perf_counter()
    try:
        data = ollama_post("/api/chat", payload)
        lat = time.perf_counter() - t0
        return data["message"]["content"], {
            "prompt_tok": data.get("prompt_eval_count", 0),
            "gen_tok": data.get("eval_count", 0),
            "prefill_s": round(data.get("prompt_eval_duration", 0) / 1e9, 3),
            "gen_s": round(data.get("eval_duration", 0) / 1e9, 3),
        }, lat, ""
    except Exception as exc:
        return "", {}, time.perf_counter() - t0, f"{type(exc).__name__}: {exc}"


def cargar_evidencias_grande() -> list[dict]:
    """Devuelve ~18 reseñas de towns variados (30-300 chars) para armar contextos."""
    random.seed(171)
    with open(RAW_CSV, encoding="utf-8", newline="") as fh:
        filas = list(csv.DictReader(fh))
    por_town: dict[str, list[dict]] = {}
    for f in filas:
        t = f["Town"]
        if 30 <= len(f["Review"]) <= 300:
            por_town.setdefault(t, []).append(f)
    pool: list[dict] = []
    for t in ("Palenque", "San_Cristobal_de_las_Casas", "Taxco"):
        pool += random.sample(por_town.get(t, []), 6)
    random.shuffle(pool)
    return pool[:18]


def prompt_explicacion(pueblo: str, evidencias: list[dict]) -> str:
    partes = []
    for i, e in enumerate(evidencias, 1):
        partes.append(
            f"[E{i}] ({e['Type']}, polaridad {e['Polarity']}) {e['Title']} — {e['Review']}"
        )
    return (
        f"Pueblo recomendado: {pueblo}\n\nEvidencias del dataset:\n\n"
        + "\n\n".join(partes)
        + "\n\nEscribe la explicación de por qué este pueblo es pertinente para un turista que "
        "busca cultura y comida regional, basándote solamente en las evidencias."
    )


def celda(modelo: str, num_ctx: int, n_ev: int, evidencias: list[dict]) -> dict:
    """Prueba el prompt de explicación con n_ev evidencias; N_WARM corridas + VRAM."""
    ev = evidencias[:n_ev]
    town = ev[0]["Town"]
    user = prompt_explicacion(town, ev)
    system = EXPL_SYSTEM + (QWEN3_SUFFIX if modelo.startswith("qwen3") else "")
    extra = {"think": False} if modelo.startswith("qwen3") else None
    sampler = VramSampler()
    runner = []
    for i in range(N_WARM):
        sampler.start()
        text, met, lat, err = chat(modelo, system, user, None, num_ctx, extra)
        peak, _ = sampler.stop()
        runner.append({
            "run": i + 1, "lat_s": round(lat, 3), **met,
            "vram_peak_mb": peak, "error": err,
            "len_out": len(text),
            "tok_s": round(met["gen_tok"] / met["gen_s"], 1) if met.get("gen_s") else 0,
        })
        if err:
            break
    lats = [r["lat_s"] for r in runner]
    vram_peak_global = max(r["vram_peak_mb"] for r in runner)
    tok_s = [r["tok_s"] for r in runner if r["tok_s"]]
    return {
        "modelo": modelo, "tarea": "explicacion", "pueblo": town, "n_evidencias": n_ev,
        "num_ctx": num_ctx, "n_chars_prompt": len(user),
        "lat_mean_s": round(statistics.mean(lats), 2) if lats else None,
        "lat_std_s": round(statistics.pstdev(lats), 2) if len(lats) > 1 else 0,
        "tok_s_mean": round(statistics.mean(tok_s), 1) if tok_s else None,
        "vram_peak_mb": vram_peak_global,
        "runs": runner,
    }


def celda_interpretacion(modelo: str, num_ctx: int, consulta: str, caso: str) -> dict:
    from llm01_smoke_test import SCHEMA  # reutiliza el schema provisional de #170
    user = consulta + (QWEN3_SUFFIX if modelo.startswith("qwen3") else "")
    system = INTERP_SYSTEM + (QWEN3_SUFFIX if modelo.startswith("qwen3") else "")
    extra = {"think": False} if modelo.startswith("qwen3") else None
    sampler = VramSampler()
    ok_parse = False
    for _ in range(N_WARM):
        sampler.start()
        text, met, lat, err = chat(modelo, system, user, SCHEMA, num_ctx, extra)
        peak, _ = sampler.stop()
        if not err:
            try:
                json.loads(text)
                ok_parse = True
            except json.JSONDecodeError:
                ok_parse = False
            break  # 1 corrida basta: consultas cortas (la varianza importa en explicaciones)
        else:
            return {"modelo": modelo, "tarea": "interpretacion", "caso": caso,
                    "num_ctx": num_ctx, "error": err}
    return {
        "modelo": modelo, "tarea": "interpretacion", "caso": caso, "num_ctx": num_ctx,
        "json_ok": ok_parse, "lat_s": round(lat, 3), **met,
        "tok_s": round(met["gen_tok"] / met["gen_s"], 1) if met.get("gen_s") else 0,
        "vram_peak_mb": peak,
    }


def medir_modelo(modelo: str, evidencias: list[dict], quick: bool) -> dict:
    res: dict = {"modelo": modelo, "carga": {}, "explicacion": [], "interpretacion": []}
    print(f"\n=== {modelo} ===")
    descargar_modelo(modelo)
    base = VramSampler().baseline(2.0)
    res["carga"]["vram_baseline_mb"] = base
    sampler = VramSampler()
    sampler.start()
    _, _, lat_cold, err = chat(modelo, INTERP_SYSTEM, CONSULTAS[0], None, NUM_CTX_S[1])
    peak, _ = sampler.stop()
    res["carga"]["lat_cold_s"] = round(lat_cold, 2)
    res["carga"]["vram_peak_carga_mb"] = peak if not err else 0
    res["carga"]["vram_neto_carga_mb"] = max(peak - base, 0)
    res["carga"]["error"] = err
    print(f"  carga fría: {lat_cold:.1f}s, VRAM neto {peak}-{base} = {peak - base} MB ({err or 'ok'})")

    ctxs = [NUM_CTX_S[1]] if quick else NUM_CTX_S
    for num_ctx in ctxs:
        n_evs = [N_EV_S[1]] if quick else N_EV_S
        for n_ev in n_evs:
            r = celda(modelo, num_ctx, n_ev, evidencias)
            res["explicacion"].append(r)
            print(f"  explicacion n_ev={n_ev:>2} ctx={num_ctx:>5}: "
                  f"{r['lat_mean_s']}±{r['lat_std_s']}s, VRAM pico {r['vram_peak_mb']} MB")
        consultas = CONSULTAS[1:2] if quick else CONSULTAS
        for i, q in enumerate(consultas, 1):
            if not quick and i != 1 and num_ctx == NUM_CTX_S[0]:
                continue  # interpretación solo con num_ctx grande (consultas cortas)
            r = celda_interpretacion(modelo, num_ctx, q, f"consulta_{i}")
            res["interpretacion"].append(r)
            print(f"  interpretacion caso {i:>1} ctx={num_ctx:>5}: {r.get('lat_s')}s, "
                  f"JSON {'ok' if r.get('json_ok') else 'FALLO'} VRAM {r.get('vram_peak_mb')} MB")
    descargar_modelo(modelo)
    return res


def prueba_dupla(par: tuple[str, str], evidencias: list[dict]) -> dict:
    m1, m2 = par
    print(f"\n=== dupla {m1} + {m2} ===")
    descargar_modelo(m1)
    descargar_modelo(m2)
    base = VramSampler().baseline(2.0)
    # carga secuencial de ambos
    chat(m1, INTERP_SYSTEM, CONSULTAS[0], None, NUM_CTX_S[1],
         {"think": False} if m1.startswith("qwen3") else None)
    chat(m2, EXPL_SYSTEM + (QWEN3_SUFFIX if m2.startswith("qwen3") else ""),
         prompt_explicacion(evidencias[0]["Town"], evidencias[:2]), None, NUM_CTX_S[1],
         {"think": False} if m2.startswith("qwen3") else None)
    estado = estado_gpu()
    sampler = VramSampler()
    sampler.start()
    for i in range(4):
        chat(m1, INTERP_SYSTEM, CONSULTAS[i % len(CONSULTAS)], None, NUM_CTX_S[1])
        chat(m2, EXPL_SYSTEM, prompt_explicacion(evidencias[0]["Town"], evidencias[:2]),
             None, NUM_CTX_S[1])
    peak, _ = sampler.stop()
    r = {
        "dupla": list(par),
        "vram_baseline_mb": base,
        "vram_peak_residente_mb": peak,
        "vram_neto_mb": max(peak - base, 0),
        "vram_reportada_ps_mb": {k: round(v / 1e6, 0) for k, v in estado.items()},
        "cabe_en_8gb": peak < 8188,
        "margen_mb": 8188 - peak,
    }
    print(f"  VRAM pico con ambas: {peak} MB (baseline {base}) → "
          f"{'CABE' if r['cabe_en_8gb'] else 'NO CABE'} (margen {r['margen_mb']} MB)")
    print(f"  /api/ps: {r['vram_reportada_ps_mb']}")
    descargar_modelo(m1)
    descargar_modelo(m2)
    return r


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append")
    ap.add_argument("--pairs", action="store_true")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()

    if not RAW_CSV.exists():
        print(f"Falta {RAW_CSV}")
        return 2
    evidencias = cargar_evidencias_grande()
    resultados: dict = {}

    if args.pairs:
        for par in PAIRS:
            resultados[f"{par[0]}+{par[1]}"] = prueba_dupla(par, evidencias)
    else:
        modelos = args.model or MODELOS
        for m in modelos:
            if m not in MODELOS:
                print(f"Desconocido: {m}")
                return 2
            resultados[m] = medir_modelo(m, evidencias, args.quick)
        if not args.quick:
            # la prueba decisiva del compose: duplas simultáneas
            for par in PAIRS:
                resultados[f"doble_{par[0]}+{par[1]}"] = prueba_dupla(par, evidencias)

    OUT_DIR.mkdir(exist_ok=True)
    ts = time.strftime("%Y%m%d-%H%M%S")
    out = OUT_DIR / f"bench_{ts}.json"
    out.write_text(json.dumps(resultados, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nResultados crudos: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
