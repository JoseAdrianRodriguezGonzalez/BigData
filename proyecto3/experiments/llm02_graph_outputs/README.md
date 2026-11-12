# Evidencia de la evaluación del grafo

Cada corrida real se registra en un directorio nuevo, con solicitudes, respuestas,
intentos y expectativas. No se sobrescriben fallos. Los reportes XML de pytest
son comprobaciones del código con entradas controladas, no calidad del LLM.

## Primera verificación controlada (antes de corregir contexto plural)

Comando: `python3 -m pytest tests/unit/test_query_graph.py tests/integration/test_interpretation_rec.py -q`

Resultado: **115 aprobadas, 6 fallidas**. Casos fallidos de conversión: `g04`,
`g09`, `g12`, `g37`, `g38`, `h09`. El normalizador exigía contextos singulares
de la ontología (playa/museo) sin reconocer los plurales explícitos de los
sinónimos (playas/museos). Se corrigió el normalizador para admitir contextos
plurales acotados. No se cambiaron las expectativas de esos casos.

Antes de ejecutar pruebas se revisó la etiqueta propuesta de `g37`: `museos`
sí pertenece a `actividades:historia` en la ontología activa. Se ajustó la
especificación durante su preparación, antes de cualquier resultado del modelo.
