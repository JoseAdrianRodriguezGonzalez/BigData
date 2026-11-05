# LLM-01 — Smoke test de inferencia local y salida estructurada (#170)

> **Issue de referencia:** #170 (sub-issue de #168 — LLM-01).
> **Predecesora:** `docs/llm-01-model-comparison.md` (#169). **Continúa en:** #171 (memoria y latencia), #172 (configuración de inferencia).

## Qué se verificó

Ejecución local de los cuatro decoder-only finalistas de #169, cada uno contra las dos tareas del sistema:

- **Tarea A — Interpretación:** 3 consultas de dificultad creciente (simple / con restricción y negación / compleja con negaciones, preferencias múltiples y ambigüedad) → JSON estructurado con schema provisional (4 listas: `atributos_deseados`, `atributos_rechazados`, `restricciones`, `ambiguedades`). El contrato definitivo corresponde a REC-01 (#136, pendiente de MarcoIllescas) — el schema usado aquí es deliberadamente provisional para que sirva de borrador de discusión.
- **Tarea B — Explicación fundamentada:** un pueblo + 3 evidencias **reales** del dataset Rest-Mex (reseñas de Palenque y San Cristóbal de las Casas, extraídas de `data/raw/Rest-Mex_2025_train.csv`) → explicación en español citando solo la evidencia.

**Runtime:** servidor Ollama local (`localhost:11434/api/chat`), `num_ctx=8192`, `temperature=0.1`, salida JSON forzada vía JSON Schema (solo tarea A). Modelo `qwen3:1.7b` con modo *thinking* desactivado (`/no_think` + parámetro `think:false`).

## Resultados automatizados

Chequeo PASADO/FALLADO por combinación modelo × caso (5 casos por modelo; validación JSON parseable + campos + listas; explicación ≥ 50 chars y superposición léxica con las evidencias):

| Modelo | A/simple | A/restricción | A/compleja | B/Palenque | B/San Cristóbal |
|---|---|---|---|---|---|
| qwen2.5:1.5b | 	PASAR | PASAR | PASAR | PASAR | PASAR |
| qwen2.5:3b | PASAR | PASAR | PASAR | PASAR | PASAR |
| llama3.2:3b | PASAR | PASAR | PASAR | PASAR | PASAR |
| qwen3:1.7b | PASAR | PASAR | PASAR | PASAR | PASAR |

Latencias observadas (informales; el benchmark formal es #171):

| Modelo | Primera llamada (carga fría) | Estado estable |
|---|---|---|
| qwen2.5:1.5b | 35.4 s | 0.6–1.7 s |
| qwen2.5:3b | 3.2 s (yá en caché) | 0.9–3.2 s |
| llama3.2:3b | 19.7 s | 2.5–3.0 s |
| qwen3:1.7b | 20.1 s | 0.9–1.2 s |

**Hallazgo de infraestructura:** el modelo se mantiene residente en GPU entre llamadas; la carga fría se paga una vez por sesión del servidor (~20–35 s en el peor caso con múltiples modelos residentes). Esto refuerza la decisión de #169 de mantener un servidor HTTP persistente en vez de procesos transitorios.

## Resultados cualitativos (lo que los checks automáticos no ven)

### Tarea A — diferencias semánticas reales

Todos los modelos devuelven JSON válido, pero **la validez estructural no implica corrección semántica** (tal como se advirtió en #169). En la consulta compleja (niños pequeños, "odio el calor y los lugares llenos de gente, me gustan los museos y la comida regional, no sé si montaña o mar"):

| Modelo | Comportamiento |
|---|---|
| qwen2.5:1.5b | **Fiel y limpio**. Deseados: museos, comida regional; rechazados: calor, gente; restricción: niños pequeños; ambigüedad: montaña vs mar. Sin inventos. |
| qwen2.5:3b | Ítemes correctos, pero **inventa una "restricción de presupuesto"** — aunque la marca honestamente como "no especificado". Riesgo moderado: el recomendador podría puntuar por un precio que el usuario nunca pidió. |
| llama3.2:3b | **Dos errores semánticos**: (1) clasifica *montaña* y *mar* como `atributos_rechazados` cuando son la ambigüedad explícita del usuario; (2) **inventa "presupuesto: 500-1000"** con cifra concreta — fabricación directa. |
| qwen3:1.7b | Fiel y limpio, igual que qwen2.5:1.5b (restricción "número de personas" sin detalle, aceptable). |

En las consultas simple y con restricción, los cuatro clasifican correctamente los rechazos explícitos ("que NO sea muy turístico" → atributos_rechazados) — la capacidad que también pruebas Marco en #176.

### Tarea B — fidelidad a la evidencia

Todas las explicaciones se mantuvieron dentro de la evidencia. Verificación manual de frases dudosas contra el texto fuente:

- qwen2.5:1.5b: "toque de sal" ↔ evidencia "sólo un poco **salado**" — correcto.
- qwen3:1.7b: "informal y económico" ↔ evidencia "Es **barato** e **informal**" — paráfrasis legítima del mismo atributo.
- llama3.2:3b: "casacadas" — typo que hereda del propio dataset (la evidencia lo escribe así); no es invención.

Ningún atributo inventado fuera de las evidencias en las muestras probadas. La verificación sistemática y extensa de invención pertenece a RAG-04 (#190–#193).

### Nota sobre qwen3

`/no_think` funcionó: ni en la salida JSON ni en la explicación aparecieron bloques de razonamiento. La primera respuesta incluyó el token-especial `</think>` ligeramente visible en una respuesta cruda — el parseo de la aplicación (#173) deberá limpiar tokens especiales de todos formas. Latencia estable comparable con la del 1.5B.

## Conclusiones para #171/#172

1. **Los cuatro finalistas se ejecutan localmente y responden correctamente** a las dos tareas: el plan B (FLAN-T5 con transformers) no se activa.
2. **Candidatos líderes por comportamiento semántico:** qwen2.5:1.5b y qwen3:1.7b (sin inventos); el riesgo de fabricar restricciones en llama3.2:3b debe considerarse si se vuelve a evaluar (mitigable con validador semántico en #173/LLM-02.4).
3. Los dos modelos de 3B no muestran ventaja de calidad clara sobre sus homólogos de 1.5B/1.7B en esta prueba (revalidar en #171/#172 con más casos antes de descartar).
4. Medición formal de VRAM/latencia con contextos reales del pipeline → **#171**. Config final (temperatura, num_ctx, cuantización, tratamiento de tokens especiales) → **#172**.

## Reproducibilidad

```bash
python3 experiments/llm01_smoke_test.py            # set completo
python3 experiments/llm01_smoke_test.py qwen2.5:1.5b  # un modelo
```

Outputs crudos por corrida en `experiments/llm01_outputs/` (ignorados por git). Semilla fija (`random.seed(42)`) para que las evidencias muestreadas sean las mismas entre corridas.
