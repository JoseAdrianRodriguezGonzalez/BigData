# LLM-01 — Benchmark formal de memoria (VRAM) y latencia (#171)

> **Issue de referencia:** #171 (sub-issue de #168 — LLM-01).
> **Predecesoras:** `docs/llm-01-model-comparison.md` (#169), `docs/llm-01-smoke-results.md` (#170).
> **Continúa en:** #172 (configuración de inferencia).

## Qué se midió y cómo

Benchmarks reproducibles de los 4 finalistas (vía Ollama HTTP, `temperature=0.1`, qwen3 con `thinking` desactivado), en la GPU objetivo (RTX 4060 Laptop, 8188 MiB; baseline idle = 13 MB):

- **VRAM por muestreo**: hilo que consulta `nvidia-smi` cada 200 ms durante cada bloque; reporta pico. VRAM *neta de carga* = pico frío − baseline idle (el modelo descargado previamente con `keep_alive=0`).
- **Latencia fría**: primera request tras descarga. Estable: media ± σ sobre 3 corridas (bloques de explicación) con el modelo residente.
- **Throughput**: métricas internas de Ollama (`eval_count`/`eval_duration` → tokens/s de generación).
- **Matriz**: 4 modelos × [experimento con 2/6/10 evidencias reales del dataset (~330–830 tokens de prompt) × `num_ctx` 4096/8192] + interpretación forzada a JSON (3 consultas).
- **Prueba de duplas** (decisiva para #172): VRAM con **dos modelos residentes simultáneos** — la configuración que el `docker-compose.yml` anticipa con `LLM_INTERPRETATION_URL` + `LLM_EXPLANATION_URL`.

## Resultados: VRAM

| Modelo | VRAM neta de carga (MB) | Carga fría (s) | VRAM estable en ejecución (MB) |
|---|---|---|---|
| qwen2.5:1.5b | **1 420** | 3.3 | ~1 435 |
| qwen2.5:3b | 2 416 | 4.9 | ~2 433 |
| llama3.2:3b | 3 084 | 7.6 | ~3 099 |
| qwen3:1.7b | 2 270 | 8.8 | ~2 285 |

- Los pesos cuantizados dominan el consumo; el **KV cache con `num_ctx ≤ 8192` añade un 1–2 %** sobre los pesos residenciales (p. ej. 1.5b: 1 420 → ~1 437 MB incluso con prompt de ~830 tokens). Con esos límites de contexto el KV cache no es un factor dominante — sí lo sería con `num_ctx ≥ 32K`.
- `num_ctx` 4096 vs 8192: diferencia de VRAM despreciable en estos tamaños de prompt (≈190 MB en los 3B/1.5b entre allocation base). Nota operativa: **cambiar `num_ctx` entre requests fuerza recarga de memoria en Ollama** (se observó una llamada lenta en ajuste); en producción (#172/#173) se debe fijar `num_ctx` estable por servicio.

## Resultados: latencia (estado estable)

| Modelo | Explicación (media por tamaño de evidencia) | Interpretación como JSON (por consulta) | tokens/s gen. |
|---|---|---|---|
| qwen2.5:1.5b | 1.3–2.9 s (10 evid./ctx8k: ~3.8 s) | 0.44–0.73 s | ~70–146 (μ≈121) |
| qwen2.5:3b | 2.0–3.2 s | 0.6–2.0 s | ~66–86 (μ≈72) |
| llama3.2:3b | 2.1–3.8 s | 1.4–1.7 s | ~63–81 (μ≈70) |
| qwen3:1.7b | **0.8–1.9 s** | **0.53–0.95 s** | ~71–125 (μ≈107) |

Valores exactos por celda en el JSON crudo (`experiments/llm01_outputs/bench_20261104-220610.json`). Patrones:

1. **La latencia es dominada por la generación, no por el prefill** (prefill ≤ 0.06 s en todos los casos probados): duplicar el contexto de evidencia no duplica el costo — importa el largo de salida.
2. **qwen3:1.7b es el más rápido del set** en ambas tareas; qwen2.5:1.5b le sigue con ~2× de costo en generación.
3. llama3.2:3b es el más lento y a la vez el de mayor VRAM — sin ventaja de calidad que lo defienda (la fabricación de restricciones detectada en #170) → candidatura debilitada.
4. **Evento transitorio detectado**: 1 timeout de 300 s durante la corrida (bloque de qwen2.5:1.5b); re-corrida del mismo bloque con 6 corridas ≈ 1.5–5.8 s, sin errores — estallido puntual del servidor/desktop, no sistemático. **Implicación de diseño para #173/LLM-02.4**: el cliente HTTP del backend requiere timeout con reintento ante stalls del servidor.

## Resultados: duplas simultáneas (decisión de arquitectura)

| Configuración | VRAM pico con ambas residentes | ¿Cabe en 8 GB? | Margen |
|---|---|---|---|
| qwen2.5:1.5b + qwen3:1.7b | 3 700 MB | **Sí** | 4 488 MB |
| qwen2.5:3b + llama3.2:3b | 5 512 MB | Sí (ajustado) | 2 676 MB |

Ambas combinaciones caben — al menos con contextos ≤ 8K. Con bloques de evidencia más grandes (tras RAG-01.3), el margen de la segunda dupla se consume rápido; la dupla liviana deja sitio incluso para contextos mayores o un tercer servicio.

*(Nota metodológica: los muestreos `nvidia-smi` son la fuente de verdad; `/api/ps` de Ollama devolvió info vacía en esta corrida — verificado aparte.)*

## Decisiones que esto habilita para #172 (config final)

1. **Opciones de arquitectura confirmadas como viables:**
   - *Modelo único:* qwen2.5:1.5b (2 tareas; VRAM ~1.4 GB; latencias 0.4–3.8 s) — opción más conservadora en memoria.
   - *Híbrido (aprobado por recursos):* qwen2.5:1.5b (interpretación, 0.4–0.7 s y JSON muy estable) + qwen3:1.7b (explicaciones, más rápido y mejor prosa en #170) — **3.7 GB combinados, margen 4.5 GB**.
2. **num_ctx:** 8192 es seguro (y con margen, incluso para duplicarlo); fijarlo estable por servicio — no per-request.
3. **Cuantización:** las variantes Q4_K_M de Ollama bastan (los checks de calidad de #170/#171 se ejecutaron sobre esas variantes; no se necesita FP16 en producción).
4. **Client protocol (LLM-02.4):** timeouts con reintento requeridos; documentar el evento de stall como evidencia.
5. llama3.2:3b queda fuera de la recomendación principal (VRAM+latencia máximas, semántica débil, licencia más restrictiva) — mantener solo como contraste documental.

## Reproducibilidad

```bash
python3 experiments/llm01_benchmark.py             # matriz completa (≈15–20 min)
python3 experiments/llm01_benchmark.py --model qwen2.5:1.5b
python3 experiments/llm01_benchmark.py --pairs     # solo duplas simultáneas
python3 experiments/llm01_benchmark.py --quick     # debug (1 modelo, 1 celda)
```

Crudos con timestamp en `experiments/llm01_outputs/` (ignorado por git). La media de cada celda puede variar ±σ dado el entorno de escritorio activo; los patrones y órdenes de magnitud son estables entre corridas.
