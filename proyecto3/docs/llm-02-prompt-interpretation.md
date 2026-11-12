# LLM-02.1 — Diseño del prompt de interpretación (#174)

## Decisión

Se adopta el diseño en dos etapas aprobado durante la implementación:

1. **LLM:** segmenta la consulta en fragmentos literales, diferenciando lo que
   se busca, lo que se rechaza, destinos excluidos, ubicaciones y expresiones
   no resueltas.
2. **Normalizador previsto en #175:** convierte esos fragmentos al contrato
   REC-01 v1.0 propuesto por Marco. La salida intermedia no es el contrato público
   de REC y no debe enviarse directamente al recomendador.

El intento inicial de generar directamente objetos REC-01 produjo conceptos
inventados, fragmentos parafraseados y omisiones. Un JSON sintácticamente válido
no implica una interpretación correcta. Por eso el prompt final no asigna
conceptos, identificadores de destino ni pesos.

## Implementación

`backend/interpretation/prompts.py` contiene las instrucciones en español y cinco
ejemplos: consulta ambigua, petición vaga, preferencias con negación y exclusión,
ubicación con importancia explícita, y exclusión con «excepto».

`build_interpretation_messages(consulta)` es la interfaz recomendada para Ollama
`/api/chat`: instrucciones como mensaje de sistema, ejemplos como intercambios
usuario/asistente y consulta final como mensaje de usuario. La consulta se
conserva sin recortarla. `build_interpretation_prompt` permite inspeccionar la
versión textual; su comportamiento no es equivalente al formato conversacional.

Formato intermedio:

```json
{
  "busca": ["playas", "cálidas"],
  "evita": [],
  "excluye_destinos": [],
  "ubicaciones": [],
  "no_resueltas": [{"texto": "chidas", "razon": "Expresión subjetiva"}]
}
```

Los fragmentos deben ser subcadenas literales y no deben repetirse entre listas.
Las instrucciones piden conservar ambigüedades y negaciones. Estas son reglas
del prompt, no garantías del modelo.

## Verificación reproducible

Desde `proyecto3`, con pytest instalado y Ollama activo:

```bash
python3 -m pytest tests/unit/test_interpretation_prompt.py -q
python3 experiments/llm02_prompt_check.py
```

Configuración de la prueba: `qwen2.5:1.5b`, temperatura 0.0, `num_ctx=8192`,
`num_predict=512`, sin `format`. El script también permite explorar `--format`
con un schema intermedio experimental; ese modo no es el resultado reportado aquí.

La validación comprueba claves, tipos, literalidad, duplicados y anclas mínimas
esperadas en cada lista. No cuenta una salida vacía como acierto si faltan
preferencias reconocibles. Las anclas permiten distintas segmentaciones; no son
una evaluación semántica exhaustiva ni sustituyen #176.

Resultado de la corrida conversacional: **7/9 casos**.

| Grupo | Resultado |
|---|---|
| Cinco ejemplos incluidos en el prompt | 5/5 |
| Cuatro consultas nuevas | 2/4 |

Los ejemplos incluidos comprueban seguimiento del formato, no generalización.
Las consultas nuevas se usaron durante el desarrollo: tampoco son un conjunto
de prueba independiente.

Fallos observados:

- «Playa tranquila para descansar en el mar»: cambió «Playa» a «playa» y repitió
  «mar» en `busca` y `no_resueltas`.
- «Quiero cenotes en Yucatán, excepto Bacalar»: colocó «Bacalar» en `evita`
  en lugar de `excluye_destinos`.

## Continuación por sub-issue

- **#175:** normalización al contrato REC-01; categorías y conceptos tomados de
  la ontología activa; resolución de destinos y regiones; trazabilidad hasta la
  consulta original. Conservar lo no resoluble sin asignarle significados arbitrarios.
- **#176:** evaluación independiente de extracción, polaridad, negaciones,
  obligatoriedad, ubicaciones y exclusiones. Incluir regresiones de los fallos.
- **#177:** validación y recuperación ante respuestas incompletas, no literales,
  duplicadas o inválidas. La validación no detecta por sí sola toda omisión
  semántica y el normalizador no garantiza que el LLM haya entendido la consulta.

Importancia y obligatoriedad requerirán consultar también el texto original:
no se pueden deducir siempre de fragmentos como «clima frío» que omiten «necesito».
El contrato de Marco sigue siendo una propuesta pendiente de acuerdo del equipo.
