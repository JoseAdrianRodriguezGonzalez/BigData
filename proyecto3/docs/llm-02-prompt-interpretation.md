# LLM-02.1 — Segmentación literal y conservación de alcance (#174)

> Referencia histórica de la versión con listas. La continuación con grafo y la
> implementación posterior de #175–#177 están en `llm-02-graph-results.md`.

## Estado

**Implementación experimental; no cerrar #174 todavía.** El esquema, el prompt,
las pruebas y el registro de experimentos están implementados. Las pruebas reales
siguen mostrando errores de negación, exclusión, literalidad y alcance. Véase
`llm-02-prompt-results.md` y el detalle de todas las corridas en
`llm-02-prompt-runs.md`. Ninguna lista de ejemplos que pasa constituye una
validación de generalización.

## Responsabilidades y relación con REC-01

El contrato público existente de Marco es REC-01 v1.0, implementado en la rama
`REC-01`, en `backend/recommendation/preferences.py`. No se sustituye ni se
rediseña aquí. El diseño de interpretación aprobado en la conversación separa:

1. **#174:** segmentación literal de deseos, rechazos, ubicaciones, exclusiones,
   expresiones no resueltas y señales vinculadas de importancia/obligatoriedad.
2. **#175:** normalización a conceptos activos, categorías, atributos, regiones,
   identificadores y campos públicos REC-01.
3. **REC-02:** validación y consumo del contrato final por recomendación.

Esta separación cubre la clasificación interna por función lingüística en #174;
la clasificación turística por ontología pedida por la issue se completa en
#175. Debe validarse este reparto con REC antes del cierre del bloque LLM-02.
Las seis listas internas **no** se envían directamente al recomendador.

| Información interna | Destino en REC-01 / responsabilidad de #175 |
|---|---|
| Consulta original íntegra | `original_query`, sin reconstruirla a partir de fragmentos |
| `busca` / `evita` | `preferences`, `polarity`, `category`, `attribute`, `original_text` |
| `senales` | `requirement` y criterio documentado de `weight`; no hay pesos inferidos aquí |
| `ubicaciones` | `locations`; resolver región o conservar como no resuelto si no es representable |
| `excluye_destinos` | `excluded_destinations`; resolver IDs con catálogo oficial |
| `no_resueltas` | `unresolved`, conservando texto y motivo |
| Metadatos del sistema | `schema_version`, IDs de preferencias y valores por defecto acordados |

Una ubicación como un pueblo solicitado no se convierte automáticamente en región:
el contrato actual usa regiones en `locations`. Hay que resolver explícitamente
esa diferencia en #175. Una señal tampoco autoriza a inventar un peso numérico.

## Contrato interno (segmentación v2)

`backend/interpretation/segmentation.py` define el JSON Schema y la validación
estructural, de literalidad, duplicados y referencias. Ejemplo:

```json
{
  "busca": ["bosque", "clima frío"],
  "evita": [],
  "excluye_destinos": [],
  "ubicaciones": [],
  "no_resueltas": [],
  "senales": [
    {"texto": "Necesito", "preferencia": "bosque", "tipo": "obligatoriedad"},
    {"texto": "preferiría", "preferencia": "clima frío", "tipo": "flexibilidad"}
  ]
}
```

Consulta: «Necesito bosque y preferiría clima frío».

- Los fragmentos son subcadenas literales: se conservan mayúsculas y acentos.
- Los rechazos conservan su negación; las exclusiones son nombres de destinos.
- Cada `senales[].preferencia` coincide exactamente con un elemento de `busca`,
  `evita` o `ubicaciones`. `texto` conserva el modificador original.
- Tipos: `obligatoriedad`, `flexibilidad`, `importancia`. No constituyen aún los
  valores públicos `mandatory`/`flexible` ni una escala de pesos.
- Una enumeración puede compartir señal; se representa un enlace por preferencia.
- Se permiten referencias repetidas desde señales, pero no duplicar el mismo
  contenido entre listas ni repetir el mismo enlace.
- «Quiero», «busco» y «prefiero» solos no generan una señal explícita en esta
  especificación experimental. «Preferiría» y «no es obligatorio» sí son señales
  de flexibilidad. Estas reglas no son una taxonomía lingüística exhaustiva.
- Se conservan ambos lados de una contradicción, sin decidir cuál prevalece.

El validador puede detectar un enlace inexistente, pero **no garantiza** que un
enlace existente tenga el alcance correcto. Tampoco detecta por sí solo toda
omisión o asignación semántica errónea. El evaluador usa expectativas por caso
para comprobar esos errores; no es un validador de producción general.

## Prompt e invocación

`backend/interpretation/prompts.py` entrega instrucciones y siete ejemplos como
mensajes separados mediante `build_interpretation_messages(consulta)`.
`build_interpretation_prompt` es solo una vista textual de inspección.

La configuración seleccionada **para evaluación experimental**, no aprobada para
producción, utiliza Ollama `/api/chat`, `qwen2.5:1.5b`, temperatura 0.0,
`num_ctx=8192`, `num_predict=512`, `keep_alive=15m` y `format=SEGMENTATION_SCHEMA`.
El schema controla la estructura, no evita invenciones semánticas. Esta elección
resuelve la diferencia documental con el perfil de inferencia de LLM-01: se
evaluaron ambos modos y se conservan sus resultados. No se cambia el modelo ni
se afirma que la selección inicial de LLM-01 valide este nuevo formato.

## Protocolo de evaluación

`tests/fixtures/llm02_interpretation_cases.json` fija 30 casos: 18 de desarrollo y
12 reservados. Incluye negación, exclusión, contradicción, ambigüedad, señales,
enumeraciones y texto incompleto. Las consultas d01–d04 ya habían sido usadas
en la conversación anterior; no son nuevas ni independientes.

Las expectativas se fijaron antes de ajustar el prompt. Los autores conocen los
casos reservados: la separación es de uso experimental, **no** una evaluación
ciega o externa. No se usaron los resultados reservados para retocar el prompt.
Un caso reservado que se use para futuras correcciones pasa a ser regresión.

El evaluador acepta agrupación literal de varias anclas en un fragmento, pero
exige cubrir cada ancla, conservar rechazos, clasificarla en la lista esperada
y enlazar las señales correctas. Son juicios propuestos por los autores,
pendientes de revisión humana con REC, no etiquetas universalmente aprobadas.

Cada corrida crea un directorio nuevo en `experiments/llm02_outputs/`, con:

- Metadatos, hash y fuente del prompt, fixture, evaluador y validador.
- Modelo/digest disponible, configuración, casos y expectativas.
- Solicitud, cuerpo HTTP crudo, respuesta, parseo y errores por caso/repetición.
- Duración y causa de terminación; resumen por dimensiones de error.

Las respuestas fallidas se guardan antes de continuar; el runner devuelve código
1 si hay fallos. Los timeouts/protocolo se distinguen de fallos semánticos.
No hay reintentos que sustituyan una primera respuesta fallida.

## Reproducción

Desde `proyecto3`, con pytest y Ollama disponibles:

```bash
python3 -m pytest tests/unit/test_interpretation_prompt.py -q
python3 experiments/llm02_prompt_check.py --group development --label free
python3 experiments/llm02_prompt_check.py --group development --format --label schema
python3 experiments/llm02_prompt_check.py --group examples --format --label examples
python3 experiments/llm02_prompt_check.py --group reserved --format --repetitions 3 --label reserved
python3 experiments/llm02_report.py
```

`--legacy` se usó únicamente al medir la línea base anterior al cambio de esquema.
No reproduce el prompt antiguo con el módulo actual: para reproducirlo hay que
usar su fuente/solicitudes guardadas o el commit inicial `753b66a` junto con el
evaluador de esta revisión. El resultado histórico 7/9 pertenece a otras
expectativas y otro esquema: no se compara directamente con los 30 casos actuales.

## Condición para continuar con #175

La normalización puede implementarse con entradas controladas, pero no reparar
silenciosamente exclusiones mal clasificadas, omisiones o alcance incorrecto.
Con los errores observados se difiere su implementación. Antes de continuar:

1. Revisar el diseño de extracción de alcance (reglas acotadas o tareas separadas)
   y/o revalidar modelos ya candidatos con este mismo contrato.
2. Conservar los casos fallidos como regresiones; preparar otro reservado si se
   usan los actuales para mejorar la solución.
3. Acordar con REC las reglas aún abiertas de obligatoriedad, ubicación y pesos.
4. Probar el normalizador contra `validate_preferences` de Marco, sin inventar
   conceptos ni usar la normalización como sustituto de comprensión correcta.
