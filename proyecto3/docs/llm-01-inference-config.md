# LLM-01.4 — Configuración de inferencia de los modelos locales (#172)

> **Issue de referencia:** #172 (sub-issue final de #168 — LLM-01: Seleccionar y configurar el modelo local).
> **Respaldo empírico:** `docs/llm-01-model-comparison.md` (#169), `docs/llm-01-smoke-results.md` (#170), `docs/llm-01-benchmark.md` (#171).
> **Consumidor de esta config:** LLM-02 (#173) — el cliente HTTP del backend que habla con los endpoints `LLM_INTERPRETATION_URL` y `LLM_EXPLANATION_URL` del `docker-compose.yml`.

## Decisión de arquitectura

**Modelo único para ambas tareas: `qwen2.5:1.5b-instruct`**, servido por Ollama en una GPU local (RTX 4060 Laptop, 8 GB VRAM — el hardware objetivo validado en ENV-01/#88).

Justificación encadenada (cada punto respaldado por evidencia previa):

| Decisión | Evidencia |
|---|---|
| Familia Qwen2.5 sobre Llama/T5 | Mejor combo JSON/español/tamaño documentado (#169, §6) |
| Tamaño 1.5B sobre 3B | Sin ventaja de calidad observada en las pruebas; 1.5B es ~40 % más liviano en VRAM y estable en latencia (#170, #171) |
| Un solo modelo vs híbrido | La calidad de 1.5b en ambas tareas quedó validada en #170 (sin invención de atributos, JSON limpio); el upgrade híbrido queda prevalidado (§ Upgrade drop-in) — la complejidad se paga solo si la evidencia lo pide |
|Runtime servidor HTTP (Ollama) | El compose ya expone URLs separadas; modelo residente evita recargar por request (#170: carga fría 3–9 s una vez por sesión; #171: `keep_alive` en uso) |

## Config común del runtime

| Parámetro | Valor | Evidencia / razón |
|---|---|---|
| Servidor | Ollama HTTP (`localhost:11434` en dev; el nombre de servicio en compose en despliegue) | Decisión de arquitectura de #168/#169 |
| Modelo | `qwen2.5:1.5b` | #168/#171 |
| Cuantización | **Q4_K_M** (default de Ollama) | Es la variante medida en #171; FP16 innecesario en esta GPU (diferencias de tamaño documentadas en #169 §3) |
| `num_ctx` | **8192, fijo por servicio y por request** | #171: el KV cache añade ~1–2 % con ctx ≤ 8K; **cambiar `num_ctx` entre requests fuerza recarga de memoria en Ollama** (llamada lenta observada) — por eso se fija y no se negocia por consulta |
| `keep_alive` | 15 m (o "config por defecto del servidor" en producción long-running) | Evita descargas/recargas en ciclos de uso normal |
| Precisión | FP16 interno del runtime (GGUF Q4_K_M) | No configurable por request; documentado para reproducibilidad |
| Licencia | Apache 2.0 (checkpoint 1.5B) | #169 §3.1 — sin restricciones de uso académico |

## Perfil A — Interpretación de consultas (`LLM_INTERPRETATION_URL`)

| Parámetro | Valor | Razón (evidencia) |
|---|---|---|
| `temperature` | **0.0** | Salida JSON determinista y reproducible; crítico para que el recomendador reciba preferencias estables |
| `top_p` / `top_k` | defaults (top_p=0.9, top_k=40) | Sin restricción extra: con `temperature` 0.0 el muestreo es greedy (determinista) sin importar top_p/top_k; en #170 con 0.1 el comportamiento ya era estable |
| `max_output_tokens` | 512 | JSON compacto de 4 listas; medido: outputs reales ≤ ~230 tokens (#170) |
| `format` | **JSON Schema** (structured outputs de Ollama) | Garantiza sintaxis JSON válida por construcción; probado en #170 (4/4 modelos) y #171 |
| Schema | PROVISIONAL (4 listas: `atributos_deseados`, `atributos_rechazados`, `restricciones`, `ambiguedades`) — ver `experiments/llm01_smoke_test.py` | El contrato final es REC-01 (#136, pendiente de MarcoIllescas) |
| `num_ctx` | 8192 | Consultas cortas (~≤ 100 tokens de entrada; sobra holgura) |
| Stop tokens | defaults del template del modelo | No añadir stops manuales: el schema ya corta por estructura |

## Perfil B — Generación de explicaciones (`LLM_EXPLANATION_URL`)

| Parámetro | Valor | Razón (evidencia) |
|---|---|---|
| `temperature` | **0.2** | Prosa natural manteniendo reproducibilidad alta para RAG-04 (#190–#193: mismas evidencias → explicaciones comparables) |
| `max_output_tokens` | 512 | 3–5 oraciones ≈ 200 tokens + margen; evita generar párrafos largos innecesarios |
| `format` | **JSON Schema** | RAG-02 conserva las citas por afirmación; la app muestra el campo `explanation` como prosa |
| `num_ctx` | 8192 | Evidencias actuales ≈ 330–830 tokens (#171); **revalidar cuando RAG-01.3 (#181) fije el presupuesto real de contexto** |
| Stop tokens | defaults | La terminación natural del modelo basta |
| Prompt de sistema | limpieza de atributos: prohibición explícita de inventar atributos, citar solo evidencias | #170: comportamiento correcto ya logrado con esa instrucción; es la base del prompt de RAG-02.1 (#184) |

## Tokens especiales y terminación

- Ollama gestiona los stop tokens del template automáticamente (`<|im_end|>`, etc.) — no configurarlos manualmente.
- **El cliente DEBE limpiar tokens especiales residuales** en la respuesta (hallazgo #170: una respuesta cruda de qwen3 dejó visible el marcador de cierre del bloque de razonamiento): strip de `<|...|>` y afines antes de parsear/entregar.
- Si se activa el upgrade qwen3 (§ siguiente), el bloque de razonamiento debe cortarse del lado del runtime (prompt `/no_think`) y además filtrarse en el cliente como segunda línea de defensa.

## Parámetros diferenciados por tarea (resumen lado a lado)

| Parámetro | Perfil A (interpretación) | Perfil B (explicación) |
|---|---|---|
| `temperature` | 0.0 | 0.2 |
| `max_output_tokens` | 512 | 512 |
| `format` | JSON Schema (structured) | JSON Schema (prosa dentro de `explanation` + citas verificables) |
| `num_ctx` | 8192 | 8192 |
| Prompt de sistema | rol interpretador + reglas de clasificación | rol explicador + prohibición de inventar |
| Salida esperada | objeto JSON | objeto JSON con explicación española de 3–5 oraciones |

Con el modelo único, la única diferencia real entre endpoints es la de la tabla; los URL separados del compose existen precisamente para que cada perfil evolucione sin tocar al otro (y para el upgrade híbrido si llegara a activarse).

## Upgrade drop-in prevalidado (híbrido)

Si la evaluación de fidelidad (#190–#193) o el uso real muestran que la prosa de 1.5b **se queda insuficiente** para explicaciones:

1. Descargar `qwen3:1.7b` (ya hecho en el entorno de dev)
2. Apuntar **solo** `LLM_EXPLANATION_URL` al perfil de qwen3 (el de interpretación no cambia)
3. Añadir al request: `{"think": false}` y `/no_think` en el prompt de sistema (latencia estable, comprobado en #170/#171)
4. Mantenimiento del cliente: filtrado adicional del bloque de razonamiento como segunda línea de defensa (por si el soft-switch no lo interceptó).

Presupuesto ya validado (#171): la dupla 1.5b + 1.7b ocupa **~3.7 GB** con **margen de 4.5 GB** sobre los 8 GB — no requiere ningún ajuste más.

## Protocolo de errores del cliente (handoff a LLM-02.4 / #177)

Requisitos que la evidencia del benchmark impone al cliente HTTP de #173:

| Riesgo | Evidencia | Requisito |
|---|---|---|
| Stall transitorio del servidor | Timeout de 300 s puntual en #171 (re-validado luego sin errores) | Timeout por request (60–120 s) con **1 reintento** automático |
| Modelo no residente tras inactividad | `keep_alive`, carga fría 3–9 s (#170/#171) | Aceptar el primer request lento tras inactividad; no tratar la carga fría como error |
| JSON inválido pese al schema | Posible con modelos pequeños | Reintento con temperatura estable + estructura validada; si segundo fallo → error legible al orquestador |
| Tokens residuales en la salida | #170 | Filtrado determinista de `<|...|>` antes de parsear |

Ambas tareas (interpretación/explicación) son peticiones idempotentes de solo-lectura del punto de vista de negocio: reintentarlas es seguro.

## Decisión abierta declarada

- **Schema del JSON**: provisional hasta cierre de REC-01 (#136). Al cerrarse, se actualiza aquí y en `experiments/llm01_smoke_test.py` (fuente reutilizable del schema). El borrador quedó señalado en el comentario de cierre de #170 para la discusión con MarcoIllescas.
- **Límite de contexto real de RAG**: el valor `num_ctx` 8192 es válido para los contextos medidos (~830 tokens máx.). Revalidación explícita al terminar RAG-01.1/01.3 — el benchmark (`experiments/llm01_benchmark.py`) es reutilizable tal cual para esa revalidación.

## Cómo probar la config sin el backend

El mismo par de scripts de la fase de evaluación sirven como verificación rápida de que el servidor respeta la config:

```bash
python3 experiments/llm01_smoke_test.py qwen2.5:1.5b     # salida estructurada + explicación
python3 experiments/llm01_benchmark.py --model qwen2.5:1.5b --quick   # latencia/VRAM
```
