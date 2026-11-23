# #174 — Resultados y decisión de continuidad

> Resultados históricos previos al normalizador de grafo. El estado posterior
> está en `llm-02-graph-results.md`; estas cifras se mantienen sin cambios.

Fecha de ejecución: 2026-11-12 (UTC). **No cerrar #174 ni iniciar la integración
de #175 con esta salida como si fuera fiable.** Se completó el trabajo de
instrumentación, revisión del prompt y evaluación; el criterio funcional de
aceptación no se cumplió.

## Qué se implementó

- Esquema interno con señales literales vinculadas a preferencias.
- Instrucciones y ejemplos para conservar polaridad, exclusiones y alcance.
- Validación diferenciada de estructura, literalidad, duplicados y enlaces.
- 30 consultas con expectativas fijas: 18 de desarrollo y 12 reservadas.
- Registro por solicitud sin sobrescritura, incluidos fallos y truncamientos.
- Pruebas del evaluador y del runner ante errores simulados.

La relación con el contrato REC-01 existente, las reglas de señales y la división
de responsabilidades están en `llm-02-prompt-interpretation.md`.

## Configuración

Ollama local, `qwen2.5:1.5b`, digest
`65ec06548149b04c096a120e4a6da9d4017ea809c91734ea5631e89f96ddc57b`,
Q4_K_M, temperatura 0.0, contexto 8192, máximo 512 tokens y keep-alive 15m.
Se comparó generación libre con JSON Schema. Las respuestas completas incluyen
las duraciones y la causa de terminación informadas por el runtime.

## Resultados completos por corrida

| Sufijo de corrida | Grupo | Modo | PASS | FAIL |
|---|---|---|---:|---:|
| `baseline` | Desarrollo | Prompt previo, sin señales, libre | 5/18 | 13 |
| `revised-free` | Desarrollo | Primera revisión, libre | 5/18 | 13 |
| `revised-schema` | Desarrollo | Primera revisión, schema | 5/18 | 13 |
| `compact-free` | Desarrollo | Alternativa compacta, libre | 3/18 | 15 |
| `compact-schema` | Desarrollo | Alternativa compacta, schema | 3/18 | 15 |
| `selected-schema` | Desarrollo | Versión final, schema | 4/18 | 14 |
| `selected-free` | Desarrollo | Versión final, libre | 4/18 | 14 |
| `reserved` | Reservado | Versión final, schema, 3 repeticiones | 3/36 | 33 |
| `examples` | Ejemplos del prompt | Versión final, schema | 6/7 | 1 |

La versión compacta se descartó como candidata final, **no se borraron sus
resultados**. Se conservó el diseño detallado con siete ejemplos. Su recreación
en el módulo final y sus resultados se registraron nuevamente; no se sustituyó
la corrida final por la anterior de 5/18 para presentar una cifra mejor.

La elección de schema solo se justifica por la estructura: con la versión final
el modo libre presentó errores estructurales en tres casos; con schema ninguno.
Ambos pasaron 4/18. **No hay una mejora semántica demostrada ni una configuración
aprobada para producción.** Añadir las señales amplió el contrato, pero tampoco
demostró una mejora de la tasa global respecto de la línea base.

La línea base muestra cinco casos con capacidad de señales no soportada. Los
resultados previos 7/9 pertenecen a otro conjunto y otro evaluador; no deben
compararse como porcentajes equivalentes.

## Prueba reservada: 12 consultas, no 36 consultas independientes

Las tres repeticiones aprobaron únicamente `r07` (alternativas indecisas).
Cada repetición dio **1/12**. Las respuestas de contenido fueron estables en
estas tres pasadas; eso demuestra repetición de los errores observados, no
fiabilidad. No se cambió el prompt después de ver estos resultados.

| Caso | Fallos observados (en las tres repeticiones) |
|---|---|
| r01 | Separa «caminar entre pinos» y asigna importancia no esperada a «Me gustaría». |
| r02 | Pierde la negación conjunta «Sin bares ni discotecas» e inventa señales de flexibilidad. |
| r03 | Trata Cholula como atributo rechazado y no como destino excluido. |
| r04 | Omite lagunas y deja una señal apuntando a una preferencia inexistente. |
| r05 | Altera «gastronomía», pierde texto del rechazo y no conserva correctamente la prioridad. |
| r06 | Considera «padre» un atributo concreto, omite lagos e inventa obligatoriedad. |
| r07 | PASS: conserva las alternativas sin decidir. |
| r08 | Omite ruido e inventa «no quiero», que no aparece en la consulta. |
| r09 | No conserva artesanías y clasifica Taxco como rechazo en vez de exclusión. |
| r10 | Sustituye «no tener fiesta» por «nada de fiesta» y pierde su señal de flexibilidad. |
| r11 | Clasifica «¿Dónde?» como ubicación en lugar de petición incompleta. |
| r12 | Pierde «sin» en el rechazo e inventa obligatoriedad para «Busco». |

En desarrollo, las dos regresiones conocidas tampoco quedaron resueltas:
`d03` altera «Playa» y clasifica mar como ubicación; `d04` duplica Bacalar entre
rechazo y exclusión. En los propios ejemplos falla `e6`: omite artesanías y su
señal de flexibilidad.

Dimensiones de error en las 36 solicitudes reservadas (se solapan):

- Extracción: 33.
- Clasificación: 21.
- Alcance de señales: 24.
- Enlaces inexistentes: 12.
- Literalidad: 9.
- Duplicados: 3.

No hubo fallos reales de transporte, parseo JSON ni truncamientos en estas
corridas. Sus manejos se verificaron mediante pruebas controladas del runner;
no se mezclan esos errores simulados con las cifras del modelo.

## Verificación del código

`python3 -m pytest tests/unit/test_interpretation_prompt.py -q`: **22 pruebas
aprobadas**. Comprueban el evaluador, los ejemplos escritos y la preservación de
registros; **no** significan que el modelo haya interpretado bien 22 consultas.

El inventario reúne **169 respuestas: 38 PASS y 131 FAIL**, mezclando versiones,
desarrollo, ejemplos y repeticiones. Se conserva como control de integridad,
**no como métrica agregada de calidad**. Las nueve corridas están completas.
El hash de la fixture coincide en todas; las expectativas no se retocaron para
convertir fallos en aciertos.

## Dónde revisar la evidencia

- `docs/llm-02-prompt-runs.md`: tabla de todas las respuestas y todos los errores.
- `experiments/llm02_outputs/<fecha-etiqueta>/metadata.json`: fuentes y configuración.
- `experiments/llm02_outputs/<fecha-etiqueta>/<id>-r<n>.json`: solicitud, cuerpo
  HTTP original, respuesta, parseo, expectativas y errores individuales.
- `summary.json` en cada corrida: conteos sin selección de mejores respuestas.

Todos los registros se conservan localmente, incluidos los experimentos
descartados. Los commits de esta sesión son locales; no se publicó en GitHub.

## Por qué se difiere #175 y qué necesita para arrancar

El normalizador no debe inventar la preferencia que falta, corregir arbitrariamente
una exclusión mal clasificada o asumir que una señal de obligatoriedad es verdadera.
Implementarlo como si esas entradas fueran correctas ocultaría el problema actual.

Siguiente trabajo propuesto para resolver el bloqueo de #174:

1. Revisar con REC las expectativas y el alcance lingüístico. Si cambia una
   expectativa por un error real de especificación, versionar y explicar el cambio,
   conservar estos resultados y reportar ambos criterios por separado.
2. Evaluar un diseño de extracción más acotado o dividido, con reglas explícitas
   para alcance, o revalidar los otros modelos candidatos con la misma especificación.
3. Conservar desarrollo y los fallos observados como regresiones; preparar un nuevo
   reservado si se emplean los actuales para ajustar el sistema.
4. Solo tras esa validación, implementar #175 contra el contrato v1.0 existente:
   conceptos de ontología, catálogo oficial, trazabilidad, señales y conservación
   de no resueltos, comprobándolo con `validate_preferences` de Marco.

**Decisión:** se entrega la implementación y la evidencia de #174, pero la issue
continúa pendiente de aceptación. #175 no se implementó en esta sesión por no
cumplirse la condición de viabilidad indicada por el usuario.
