# LLM-02 — Grafo, normalización REC y evaluación (#174–#177)

## Conclusión

Se implementó el flujo experimental completo y #175 usa el contrato y validador
reales de Marco. **El grafo es más expresivo, pero no demostró una mejora global
de comprensión con qwen2.5:1.5b. No cerrar #174 ni afirmar que el flujo completo
está listo.** Las listas permanecen como referencia. El servicio de grafo es
experimental; no se conectó automáticamente al Gateway.

## Código y especificación

| Archivo en `proyecto3` | Responsabilidad |
|---|---|
| `backend/interpretation/text.py` | Comparaciones normalizadas y posiciones en el original. |
| `backend/interpretation/query_graph.py` | Esquema, referencias, tipos y procedencia literal. |
| `backend/interpretation/prompts.py` | Prompt anterior y nuevo prompt de grafo. |
| `backend/interpretation/normalizer.py` | Grafo → contrato REC-01, ontología y catálogo oficiales. |
| `backend/interpretation/service.py` | Ollama, conexión de etapas y auditoría/reintento. |
| `experiments/llm02_graph_check.py` | Comparación real por etapas. |
| `experiments/llm02_graph_evaluation.py` | Oráculos y proyección común de comparación. |
| `experiments/llm02_graph_report.py` | Inventario de todas las corridas y fallos. |

La especificación es `llm-02-graph-design.md`. La fixture nueva fija 40 casos de
desarrollo/regresión y 12 reservados antes de ejecutar el extractor. Los autores
conocen los casos: no es evaluación externa o ciega. Las etiquetas son propuestas
pendientes de revisión humana. Los casos y resultados anteriores permanecen.

## #175: qué está comprobado

Los grafos controlados de los 52 casos se convierten al contrato esperado y pasan
`validate_preferences` real. Las pruebas comprueban:

- IDs del catálogo, incluido Tulum como `dest_036`; texto original intacto.
- Mayúsculas, acentos y Unicode compuesto/descompuesto, con offsets del original.
- Preferencias positivas/negativas, regiones, exclusiones y contradicciones.
- Conceptos inexistentes/ambiguos conservados en `unresolved`.
- Relaciones como hotel cerca de playa o suciedad en playas: se conservan completas
  en `unresolved`, sin puntuar una bolsa de palabras.
- Prioridad sin escala acordada: se conserva evidencia y aviso, con peso 1.0.
- Obligatoriedad explícita no representable: requiere aclaración aunque existan
  otras preferencias conocidas. El consumidor debe respetar el `status` de
  interpretación, no solo el estado devuelto por REC.

Las equivalencias son completas sobre sinónimos activos, con contexto y
exclusiones. No se agregaron conceptos ni se consumen hechos externos pendientes
de revisión. Los valores por defecto y políticas deben confirmarse con REC.

La primera prueba controlada dio **115 PASS y 6 FAIL** por contextos plurales
playa/museo frente a playas/museos. Se corrigió el normalizador sin cambiar esas
expectativas. El antecedente está en `experiments/llm02_graph_outputs/README.md`.

## #177: alcance verificado

Se manejan JSON inválido, salida vacía/truncada, campos/tipos erróneos, referencias
inexistentes, IDs duplicados, evidencias no literales, señales fuera del vocabulario
y aristas incompatibles. Transporte/protocolo se distinguen de aclaraciones
legítimas. Un fallo de recursos del normalizador no se intenta reparar con el LLM.

Máximo dos intentos: inicial y un reintento para errores recuperables. HTTP 4xx,
salvo 429, no se reintenta. El callback de auditoría persiste cada intento antes
de continuar; si falla, se detiene. Sin callback, los intentos quedan en memoria
y se devuelven al consumidor. Las pruebas simulan timeout, 503/400, primer
fallo/segundo éxito, dos fallos y fallo de auditoría. No se provocaron cortes reales.

**No se garantiza detectar toda omisión ni todo error de significado.** Un grafo
estructuralmente válido puede representar mal lo solicitado.

## Evaluación real

Ollama local, qwen2.5:1.5b Q4_K_M, temperatura 0.0, contexto 8192, JSON Schema y
**1536 tokens de salida para ambos formatos**, con un intento por consulta. El
presupuesto ampliado permite representar el grafo y evita comparar presupuestos
distintos. Los resultados no se comparan directamente con el histórico 4/18 o
1/12: cambiaron el conjunto y el criterio.

| Corrida | Extracción común | Contrato/estado esperado | Criterio completo del modo |
|---|---:|---:|---:|
| Grafo inicial, desarrollo | 1/40 | 1/40 | 1/40 |
| Grafo revisado, desarrollo | 11/40 | 10/40 | 10/40 |
| Listas, mismo desarrollo | 11/40 | 10/40 | 10/40 |
| Grafo revisado, reservado × 3 | 6/36 | 6/36 | 6/36 |
| Listas, mismo reservado × 3 | 6/36 | 6/36 | 6/36 |

La columna directamente comparable es **extracción común**: misma proyección y
expectativas, sin contar apariciones repetidas. El oráculo de grafo comprueba
además nodos/apariciones exactos. `near/in` se evalúan aparte. El adaptador
experimental de listas solo retira prefijos explícitos de rechazo, conserva
evidencia y rechaza apariciones ambiguas; no inventa relaciones y no forma parte
del servicio de producción.

Los aciertos son distintos: el grafo aprueba `h07` (proximidad conservada como no
resuelta) y `h10` (rechazo de clima cálido); las listas aprueban `h06` (expresión
vaga) y `h09` (región y playa). Cada formato repite sus dos aciertos en tres
pasadas: **2/12 por repetición, no 36 consultas independientes**.

No se retocó el prompt después del reservado. El endurecimiento posterior del
normalizador para restricciones obligatorias no representables se verificó con
pruebas controladas. Las cifras pertenecen a las fuentes guardadas en cada
corrida; no se reescribieron las normalizaciones registradas como si provinieran
de una versión posterior.

### Fallos importantes

- Grafo inicial: inventa una relación de playa consigo misma. Se rechazó y registró.
- Grafo revisado: aún cambia fragmentos y confunde funciones, dirección de aristas,
  alcance y evidencias.
- Tu consulta completa de playa/Tulum/hotel/suciedad (`g18`) falla en ambos modos.
  El grafo contiene texto no literal y aristas incompatibles. No se fabricó un
  contrato para declararlo aprobado.
- `h12`, alternativas sin decidir: supera validación estructural y produce
  `ready`, pero confirma playa como preferencia. Esto demuestra que aceptar el
  contrato de Marco no demuestra comprensión.

Inventario completo: `llm-02-graph-runs.md`. Se guardaron **192 respuestas: 33 PASS
y 159 FAIL**, mezclando versiones y repeticiones. Es control de integridad, no
porcentaje agregado de calidad. Las cinco corridas están completas y conservan
el mismo hash de expectativas. No se borraron ni suavizaron fallos.

## Verificación final

```bash
python3 -m pytest tests/unit/test_interpretation_prompt.py tests/unit/test_query_graph.py tests/unit/test_interpretation_service.py tests/unit/test_graph_evaluation.py tests/integration/test_interpretation_rec.py tests/unit/test_rec_preferences.py tests/unit/test_recommendation_engine.py -q
```

**233 aprobadas y 3 fallidas.** Las 224 de interpretación/conversión pasan. Los
tres fallos son los recibidos de REC: orden de no resueltos, catálogo antiguo de
10 destinos y 5+5 distintos con ocho destinos. No se modificó código ni pruebas
de Marco. XML completo: `experiments/llm02_graph_outputs/final-check.xml`.

## Uso

```python
from backend.interpretation.normalizer import PreferenceNormalizer
from backend.interpretation.service import InterpretationService

# Conversión sin LLM; graph cumple el esquema interno.
normalizado = PreferenceNormalizer().normalize(consulta_original, graph)

# Extracción real + validación + normalización. Devuelve también los intentos.
resultado = InterpretationService().interpret(consulta_original)
if resultado["status"] == "ready":
    contrato_rec = resultado["contract"]
    # Informar unresolved/warnings. ready no garantiza comprensión ni satisfacción.
```

Para persistencia durable, suministrar `record_attempt` al servicio. El runner ya
lo hace, creando un archivo por intento antes de continuar.

## Reproducción

```bash
python3 experiments/llm02_graph_check.py --mode graph --group development --label graph
python3 experiments/llm02_graph_check.py --mode lists --group development --label lists
python3 experiments/llm02_graph_check.py --mode graph --group reserved --repetitions 3 --label graph
python3 experiments/llm02_graph_check.py --mode lists --group reserved --repetitions 3 --label lists
python3 experiments/llm02_graph_report.py
```

Si se usan los reservados para mejorar el prompt, pasan a regresión y se necesita
otro reservado. Las nuevas corridas no sobrescriben las existentes.

## Estado por issue

- **#174:** grafo implementado, extracción aún no suficientemente fiable; no cerrar.
- **#175:** conversión implementada y verificada contra REC real con entradas
  controladas; pendientes revisión humana y acuerdo de políticas.
- **#176:** casos y evaluación por etapas implementados, con fallos visibles;
  falta mejorar extracción y revisar los juicios de referencia.
- **#177:** manejo estructural/técnico implementado y probado dentro del alcance
  declarado; no promete detectar todo error semántico.

Todo queda en commits locales de LLM-02; no se publicó en GitHub.
