# LLM-01 — Comparación documental de modelos de lenguaje candidatos

> **Issue de referencia:** #169 (sub-issue de #168 — LLM-01: Seleccionar y configurar el modelo local).
> **Naturaleza:** evaluación documental/teórica. La verificación de inferencia local corresponde a #170 y la medición de memoria/latencia a #171. Este documento define criterios, fichas y la selección preliminar de candidatos para esa fase experimental.

## Objetivo

Investigar y comparar modelos de lenguaje candidatos para las dos responsabilidades del LLM local definidas en #168:

1. **Interpretación de consultas:** transformar consultas en lenguaje natural en preferencias estructuradas (contrato REC-01, en definición en #136).
2. **Generación de explicaciones:** producir explicaciones comprensibles sobre destinos recomendados, fundamentadas en evidencias recuperadas por el componente RAG.

La selección no presupone que ambas tareas usen el mismo modelo: la decisión contempla un único modelo polivalente o modelos especializados por tarea.

## Contexto de ejecución del proyecto

- **Hardware objetivo validado en ENV-01** (#88): GPU con ~8 GB de VRAM, ~16 GB de RAM, CPU Intel i7. Las pruebas de #170/#171 se realizarán en ese entorno.
- **Runtime previsto:** servidor HTTP local (Ollama, activo y verificado en el entorno de desarrollo), consumido por el backend a través de las variables `LLM_INTERPRETATION_URL` y `LLM_EXPLANATION_URL` de `docker-compose.yml`. El backend no carga los modelos en proceso.
- Los modelos encoder-decoder (T5) no tienen distribución oficial en Ollama; si entran a evaluación, se servirían con `transformers` (las dependencias `torch`, `transformers`, `sentencepiece` ya existen en el grupo `translate` de `pyproject.toml`), lo cual constituye un cambio de arquitectura respecto al resto del deployment.

## Nota metodológica

Se distingue entre:

- Características declaradas por las fichas oficiales (Hugging Face model cards).
- Características de la distribución de Ollama (etiquetas, tamaños, cuantizaciones).
- Interpretaciones comparativas del equipo.

Que un modelo declare haber sido entrenado con español no demuestra rendimiento alto en todas las tareas en ese idioma. Asimismo, la validez sintáctica de un JSON no garantiza que su contenido sea semánticamente correcto: JSON Schema es una funcionalidad de la interfaz de Ollama, no una garantía de comprensión de la tarea. Los tamaños citados corresponden a **almacenamiento en disco** y son un límite inferior del consumo real de VRAM (ver sección 5).

---

# 1. Criterios de evaluación

Derivados del cuerpo de la issue #169:

| # | Criterio | Cómo se evalúa en esta fase documental |
|---|---|---|
| 1 | Comprensión de consultas en lenguaje natural (español) | Idiomas declarados en las fichas oficiales; cobertura declarada vs. soporte oficial |
| 2 | Seguimiento de instrucciones | Existencia de ajuste instruct (checkpoint oficial vs. derivados comunitarios) |
| 3 | Generación de estructuras JSON / salidas restringidas | Mejoras declaradas del modelo + mecanismos del runtime (`format: json`, JSON Schema en Ollama) |
| 4 | Explicaciones coherentes y fundamentadas | Arquitectura y orientación generativa (prosa natural vs. transformación de texto) |
| 5 | Tamaño, arquitectura y disponibilidad de cuantización | Parámetros, tamaños por cuantización, arquitectura (decoder-only / encoder-decoder) |

---

# 2. Familias de enfoque

La issue plantea tres enfoques de solución:

## 2.1 Decoder-only instruct (un modelo para todo)

Familias: **Qwen2.5-Instruct**, **Qwen3**, **Llama 3.2 Instruct** (el modelo para ambas tareas).

- Fortalezas: seguimiento de instrucciones conversacionales, generación de prosa natural (explicaciones), soporte multilingüe declarado, integración directa con Ollama (JSON mode / JSON Schema).
- Riesgos: los tamaños que mejor caben en 8 GB de VRAM (1–4B) son los más débiles de sus familias; alucinaciones en explicaciones (mitigable con prompting de RAG y validación en RAG-04).

## 2.2 Encoder-decoder (T5 y variantes)

Familias: **FLAN-T5**, **mT5**.

- Fortalezas: muy pequeños; FLAN-T5 tiene instruct-tuning extensivo (más de 1,000 tareas); orientados text-to-text (transformación y estructuración).
- Riesgos: ventana de contexto de entrada de ~**512 tokens** (sección 5); generación menos "conversacional"; sin distribución en Ollama (deployment distinto al proyectado); mT5 sin instruct-tuning oficial (sección 4.3).

## 2.3 Híbrido (modelo especializado para interpretar + LLM instruct para explicar)

Composición posible con los modelos catalogados: un modelo pequeño y fiable estructurando (p. ej. FLAN-T5 o un decoder ~1B) para la interpretación, y un decoder instruct ligeramente mayor para la generación de explicaciones.

Implicaciones a considerar:

- **Presupuesto de VRAM:** dos modelos residentes en paralelo compiten por los 8 GB. Que la suma de pesos en disco sea menor a 8 GB **no garantiza** que ambos quepan en VRAM: hay que sumar KV cache de cada uno (crece con el contexto), activaciones y overhead del runtime. Esta advertencia aplica a cualquier combinación multi-modelo y se cuantifica en #171.
- **Beneficio potencial:** la interpretación es una tarea de transformación (texto → JSON) donde un modelo pequeño dedicado puede ser suficiente y muy rápido; la explicación gana calidad con un modelo generativo mayor.
- **Coste operativo:** dos endpoints que mantener, dos configs (justificado de todos modos: el compose ya expone `LLM_INTERPRETATION_URL` y `LLM_EXPLANATION_URL` por separado).
- **Decisión:** no se descarta; se evaluará experimentalmente en #170/#171 siempre que el presupuesto de VRAM lo permita.

---

# 3. Fichas de los candidatos (datos documentales)

## 3.1 Qwen2.5 (0.5B / 1.5B / 3B Instruct)

**Fuente:** [Ollama — Qwen2.5 tags](https://ollama.com/library/qwen2.5/tags) · [HF — Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) · [HF — Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct)

| Variante (Ollama) | Q4_K_M (disco) | Q8_0 (disco) | Contexto del checkpoint |
|---|---|---|---|
| `qwen2.5:0.5b-instruct` | 398 MB | 531 MB | 32,768 |
| `qwen2.5:1.5b-instruct` | 986 MB | 1.6 GB | 32,768 |
| `qwen2.5:3b-instruct` | 1.9 GB | 3.3 GB | 32,768 |

- Arquitectura: causal LM, decoder-only (RoPE, SwiGLU, RMSNorm, GQA).
- **Licencia:** 0.5B y 1.5B → Apache 2.0; **3B → Qwen Research License** (condiciones distintas; verificar antes de cualquier uso no estrictamente académico).
- Idiomas: más de 29 declarados para la familia, incluido español.
- Instruct-tuning: sí (pretraining + post-training).
- Mejoras declaradas relevantes: instrucciones, textos largos (> 8K), comprensión de datos estructurados, **generación de salidas estructuradas especialmente JSON**, robustez ante prompts de sistema.
- La ventana de "hasta 128K" de la familia no aplica a estos checkpoints: la ficha individual especifica 32,768 tokens y hasta 8,192 de generación.

## 3.2 Llama 3.2 (1B / 3B Instruct)

**Fuente:** [Ollama — Llama 3.2 tags](https://ollama.com/library/llama3.2/tags) · [HF — Llama-3.2-3B-Instruct](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct)

| Variante (Ollama) | Q4_K_M (disco) | Q8_0 (disco) | Contexto declarado |
|---|---|---|---|
| `llama3.2:1b-instruct` | 808 MB | 1.3 GB | 128K |
| `llama3.2:3b-instruct` | 2.0 GB | 3.4 GB | 128K |

- Arquitectura: decoder-only.
- **Licencia:** Llama 3.2 Community License (condiciones propias de Meta, distintas de Apache).
- Idiomas **oficialmente soportados (8):** inglés, alemán, francés, italiano, portugués, hindi, **español**, tailandés. Meta distingue idiomas con soporte oficial de los presentes solo en los datos de entrenamiento (calidad no garantizada).
- Instruct-tuning: sí.
- JSON: vía structured outputs de Ollama; no es una garantía nativa del checkpoint.
- Nota: el contexto declarado (128K) es el máximo del modelo; el valor efectivo en runtime depende de la configuración (`num_ctx` en Ollama) y de los recursos disponibles — se decide en #172.

## 3.3 Qwen3 (1.7B / 4B)

**Fuente:** [Ollama — Qwen3](https://ollama.com/library/qwen3) · [HF — Qwen3](https://huggingface.co/collections/Qwen/qwen3)

| Variante (Ollama) | Q4_K_M aprox. (disco) | Contexto nativo |
|---|---|---|
| `qwen3:1.7b` | ~1.4 GB | 32K (extensible según configuración de la familia) |
| `qwen3:4b` | ~2.6 GB | 32K (extensible según configuración de la familia) |

- Arquitectura: decoder-only instruct. Licencia Apache 2.0 en estas variantes.
- **Modo thinking:** la familia Qwen3 genera por defecto un bloque de razonamiento `<think>...</think>` antes de la respuesta. Para uso interactivo y métricas de latencia hay que desactivarlo o gestionarlo explícitamente (`/no_think` en el prompt o parámetro `enable_thinking=false` según el runtime). Impacto en latencia significativo si se deja activo.
- Justificación de su inclusión: la issue menciona explícitamente Qwen3-Instruct como candidato; constituye la generación más reciente de la misma familia documentada en 3.1.

## 3.4 FLAN-T5 (Base / Large)

**Fuente:** [HF — FLAN-T5-Base](https://huggingface.co/google/flan-t5-base) · paper *Scaling Instruction-Finetuned Language Models* (arXiv 2210.11416) · Google Research — *Finetuned Language Models Are Zero-Shot Learners*

| Checkpoint | Parámetros | Tamaño aprox. (disco) | Contexto de entrada |
|---|---|---|---|
| `google/flan-t5-base` | ~250M | ~0.99 GB (pesos publicados, FP32) | ~512 tokens |
| `google/flan-t5-large` | ~780M | ~3.13 GB | ~512 tokens |

- Arquitectura: encoder-decoder text-to-text.
- **Licencia:** Apache 2.0.
- Instruct-tuning: sí (ajuste con más de 1,000 tareas según la ficha del checkpoint; el paper original describe 1,836 tareas — no atribuir la cifra mayor al checkpoint específico).
- Idiomas: multilingüe (inglés y decenas más, incluido español, según la ficha).
- JSON: puede generar texto estructurado vía instrucción, pero **no tiene distribución oficial en Ollama** ni la vía de structured outputs examinada; servirlo implica `transformers` en proceso.
- Uso que interesa evaluar: interpretación estructurada y transformación texto a texto.

## 3.5 mT5-Base

**Fuente:** [HF — mT5-Base](https://huggingface.co/google/mt5-base)

| Checkpoint | Parámetros | Tamaño aprox. (disco) | Contexto de entrada |
|---|---|---|---|
| `google/mt5-base` | ~580M | ~2.33 GB FP32 (~1.16 GB FP16) | ~512 tokens |

- Arquitectura: encoder-decoder; preentrenamiento con mC4 (101 idiomas, incluido español).
- **Licencia:** Apache 2.0.
- **Instruct-tuning: no** en el checkpoint oficial de Google. Existen versiones derivadas comunitarias, pero no deben confundirse con el original.
- Uso que interesa evaluar: interpretación de consultas en español y experimentación multilingüe.
- **Descarte preliminar justificado:** sin ajuste a instrucciones, no puede recibir instrucciones y producir salidas en formato específico sin fine-tuning adicional, que excede el alcance del MVP. Se mantiene en el doc solo por cobertura comparativa de la familia T5.

## 3.6 Gemma 2 2B IT (candidato experimental opcional)

**Fuente:** [Ollama — Gemma 2](https://ollama.com/library/gemma2)

- Arquitectura: decoder-only instruct (~2.6B params), distribución en Ollama, licencia Gemma Terms of Use.
- Motivo de inclusión: 3.º decoder en ~2.6B–3B con buena reputación multilingüe; útil como referencia de contraste si #170 tiene presupuesto de pruebas.
- **No es requisito de la comparación** derivada de la issue; se lista únicamente como opcional.

---

# 4. Comparación por criterios

## 4.1 Instruct-tuning (criterio 2)

| Modelo | ¿Instruct-tuning? | Evidencia |
|---|---|---|
| Qwen2.5-*-Instruct | Sí | Variante oficial instruct; pretraining + post-training |
| Qwen3 | Sí | Generación instruct de la familia (con modo thinking a gestionar) |
| Llama 3.2 Instruct | Sí | Variante oficial ajustada a instrucciones |
| FLAN-T5 | Sí | Ajuste con más de 1,000 tareas (paper FLAN) |
| mT5-Base | **No** | Solo preentrenamiento multilingüe (mC4) |

## 4.2 JSON / salidas estructuradas (criterio 3)

**Mecanismo del runtime** ([Ollama — Structured Outputs](https://github.com/ollama/ollama/blob/main/docs/capabilities/structured-outputs.mdx)): `format: json` y, con mayor rigor, JSON Schema (estructura forzada). Aplicable a los modelos servidos por Ollama (decoders).

| Modelo | Capacidad documentada |
|---|---|
| Qwen2.5 | Mejoras específicas declaradas en generación estructurada y JSON |
| Qwen3 | Familia sucesora; a confirmar en #170 |
| Llama 3.2 | Structured outputs vía Ollama |
| FLAN-T5 / mT5 | Solo vía prompt (texto estructurado); sin integración Ollama examinada |

## 4.3 Español (criterio 1)

| Modelo | Evidencia documental | Valoración |
|---|---|---|
| Qwen2.5 | Español entre los ~29 idiomas declarados | Favorable |
| Qwen3 | Multilingüe declarado por la familia | Favorable (verificar) |
| Llama 3.2 | Español entre los 8 idiomas oficialmente soportados | Favorable |
| FLAN-T5 | Español en la cobertura multilingüe de la ficha | Favorable |
| mT5 | Español en mC4 (101 idiomas) | Favorable, pero sin instruct-tuning |

No se establece ranking cuantitativo de rendimiento en español: eso corresponde a #170/#171 con el mismo conjunto de pruebas para todos.

## 4.4 Tabla comparativa general

| Criterio | Qwen2.5-1.5B | Qwen2.5-3B | Qwen3-1.7B/4B | Llama 3.2 1B/3B | FLAN-T5 | mT5-Base |
|---|---|---|---|---|---|---|
| Parámetros | 1.54B | 3.09B | 1.7B / 4B | 1.23B / 3.21B | ~250M/~780M | ~580M |
| Arquitectura | decoder-only | decoder-only | decoder-only | decoder-only | enc-dec | enc-dec |
| Disco Q4_K_M (o equivalente) | 986 MB | 1.9 GB | ~1.4/~2.6 GB | 808 MB / 2.0 GB | n/a (0.99 GB / 3.13 GB pesos) | n/a (2.33 GB FP32) |
| Contexto documentado | 32K | 32K | 32K (extensible) | 128K declarado | ~512 | ~512 |
| Ollama oficial | Sí | Sí | Sí | Sí | No | No |
| Licencia | Apache 2.0 | Qwen Research | Apache 2.0 | Llama Community | Apache 2.0 | Apache 2.0 |
| Español (declarado) | Sí | Sí | Sí | Sí (oficial) | Sí | Sí |
| Instruct-tuning | Sí | Sí | Sí | Sí | Sí | No |
| JSON en runtime | Sí (Ollama) | Sí (Ollama) | Sí (Ollama) | Sí (Ollama) | Solo prompt | Solo prompt |

---

# 5. Contexto de entrada: el límite de 512 tokens de los T5

Los checkpoints documentados de la familia T5 (FLAN-T5, mT5) registran un contexto de entrada de referencia de **~512 tokens** heredado del preentrenamiento de T5.

Por qué es especialmente problemático para este sistema:

- El pipeline de explicación (RAG-02) construye prompts que combinan: instrucción + consulta interpretada + resultado (pueblo) + **varias evidencias** (fragmentos de reseñas con título y texto).
- Las reseñas del dataset presentan longitudes con mediana ~260 caracteres y máximo **8,247 caracteres** (auditadas en ARCH/DATA). Una sola reseña grande puede ocupar ~2,000 tokens por sí misma; con instrucción, metadatos y 3–5 evidencias superan 512 tokens con facilidad.
- Usar T5 obligaría a una estrategia adicional de fragmentación/selección agresiva de evidencia por turno (consumo de ingeniería, riesgo de perder la evidencia que justifica la explicación) que los decoders con 32K/128K no necesitan.
- En la tarea de interpretación (consulta corta) el límite de 512 apenas incomoda, pero el mismo modelo debería cubrir ambas tareas si se busca un único punto de servicio; para el enfoque híbrido la restricción aplica solo al lado de interpretación.

Conclusión de la sección: la arquitectura encoder-decoder es viable principalmente para un rol de *interpretador* en el enfoque híbrido, y queda limitada como modelo único del sistema.

# 5.1 Disco vs VRAM

Toda la sección 3 reporta **tamaños en disco**. En inferencia el consumo de VRAM de un modelo es mayor que sus pesos y depende de:

- **KV cache:** crece con el contexto en uso (número de tokens de entrada+salida × capas × dimensiones). Configurar contextos largos (32K/128K) puede multiplicar el consumo frente al modelo en reposo.
- **Activaciones y buffers** del runtime durante la generación.
- **Overhead del runtime** (servidor HTTP, cargadores, allocator).

Implicación práctica para #171: se medirá VRAM pico con la configuración de contexto **real prevista** (no solo la carga del modelo), y en el enfoque híbrido el presupuesto se comparte entre dos modelos simultáneos. "Quepa en disco" no significa "quepa en VRAM".

---

# 6. Selección preliminar para #170

De acuerdo con las fichas anteriores, se proponen los siguientes finalistas para la verificación local de inferencia y salida estructurada (#170):

| Finalista | Rol propuesto | Qué confirmar en #170 |
|---|---|---|
| `qwen2.5:1.5b-instruct` | Favorito por equilibrio (peso, Apache 2.0, JSON, español) | Sigue instrucciones en español, JSON válido, calidad de explicación |
| `qwen2.5:3b-instruct` | Polivalente de mayor capacidad | Margen real de VRAM con contexto RAG; licencia Qwen Research validada |
| `llama3.2:3b-instruct` | Contraste de familia con español oficial | Diferencia de calidad vs Qwen al mismo tamaño |
| `qwen3:1.7b` | Generación más reciente de la familia | Comportamiento con thinking off, latencia |
| `flan-t5-base/large` (via transformers) | Contrafáctico encoder-decoder (rol: interpretador híbrido) | Estructura JSON, límite 512, rutas de deployment |

mT5-Base: descartado para pruebas (sin instruct-tuning oficial; verificación en 4.3). Gemma-2-2B-IT: opcional si hay presupuesto de tiempo en #170.

El runtime primario de pruebas será Ollama (servicio verificado activo); FLAN-T5 se evaluará con `transformers`, dejando en evidencia el cambio de arquitectura que supondría adoptarlo.

---

# 7. Conclusiones

1. **Qwen2.5-1.5B** es la alternativa más equilibrada documentalmente: peso bajo, español declarado, instruct-tuning, mejoras específicas en JSON, Apache 2.0.
2. **Qwen2.5-3B / Qwen3-4B** aportan capacidad extra, a costa de VRAM y, en el caso del 3B de Qwen2.5, una licencia más restrictiva.
3. **Llama 3.2 3B** destaca por contexto declarado (128K) y español oficial, con licencia comunitaria de Meta.
4. **FLAN-T5** es interesante como *interpretador* de un enfoque híbrido, no como modelo único: su contexto de ~512 tokens limita directamente la tarea de explicaciones.
5. **mT5-Base** queda descartado sin pruebas: carece de instruct-tuning en el checkpoint oficial.
6. **La compatibilidad JSON con Ollama** (structured outputs) es un criterio diferenciador a favor de los decoders con distribución oficial.
7. El límite de 8 GB de VRAM debe evaluarse con KV cache y configuración de contexto prevista, no por la suma de tamaños en disco — medición en #171.

# 8. Fuentes oficiales

| Fuente | Información consultada |
|---|---|
| [Ollama — Qwen2.5 tags](https://ollama.com/library/qwen2.5/tags) | Tamaños y cuantizaciones |
| [Ollama — Llama 3.2 tags](https://ollama.com/library/llama3.2/tags) | Tamaños y cuantizaciones |
| [Ollama — Qwen3](https://ollama.com/library/qwen3) | Variantes y tamaños |
| [HF — Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) | Parámetros, idiomas, contexto, capacidades |
| [HF — Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct) | Parámetros, contexto, licencia (qwen-research) |
| [HF — Llama-3.2-3B-Instruct](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct) | Parámetros, idiomas oficiales, licencia |
| [HF — FLAN-T5-Base](https://huggingface.co/google/flan-t5-base) | Arquitectura, idiomas, instruct-tuning |
| [HF — mT5-Base](https://huggingface.co/google/mt5-base) | Arquitectura, preentrenamiento multilingüe |
| [Google Research — FLAN](https://research.google/pubs/finetuned-language-models-are-zero-shot-learners/) | Fundamentos del ajuste por instrucciones |
| [Ollama — Structured Outputs](https://github.com/ollama/ollama/blob/main/docs/capabilities/structured-outputs.mdx) | JSON mode y JSON Schema |

> **Nota final de verificación:** los tamaños, etiquetas y licencias deben atribuirse al checkpoint y distribución concretos y pueden cambiar con nuevas revisiones de Ollama/HF; reconsultar antes de publicar resultados definitivos en #171/#172.
