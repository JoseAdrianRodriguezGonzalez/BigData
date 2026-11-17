# RAG-02 — Explicaciones fundamentadas (#183, #184–#187)

## Propósito

RAG-02 recibe un contexto de **un destino** producido por RAG-01 y devuelve una
explicación en español. No modifica el ranking, puntuaciones, preferencias ni
evidencias de REC. El JSON es interno: la aplicación muestra `explanation` al
usuario y conserva `claims` para verificación y RAG-04.

## Entrada

El generador recibe un destino con `destination_id`, `ranking`, preferencias,
evidencias incluidas, evidencia faltante y `context_text` ya limitado por
RAG-01. El modelo solo ve los IDs de preferencias/evidencias permitidos y ese
texto de contexto.

## Salida

```json
{
  "destination_id": "dest_036",
  "ranking": "top",
  "status": "grounded",
  "explanation": "El destino aparece en Top porque...",
  "claims": [
    {
      "text": "La evidencia respalda la preferencia.",
      "preference_id": "p1",
      "evidence_ids": ["ev_0142"],
      "status": "supported"
    }
  ]
}
```

`status` puede ser `grounded`, `insufficient_evidence` o
`conflicting_evidence`. Cada claim es `supported`, `contradicted` o
`insufficient_evidence`.

Python rechaza cualquier salida que cambie destino/ranking, cite preferencias o
evidencias inexistentes, repita IDs, deje una afirmación respaldada sin cita o
presente una ausencia de evidencia como si tuviera fuente.

## Evidencia insuficiente y conflicto

Si ninguna preferencia tiene evidencia utilizable, RAG-02 no invoca al LLM:
emite una respuesta controlada con `insufficient_evidence`. Si una preferencia
tiene evidencia afirmativa y negativa, tampoco oculta la incertidumbre: devuelve
`conflicting_evidence` y cita las fuentes conflictivas. Si falta evidencia para
solo una parte de una explicación, una salida generada debe declararlo mediante
un claim `insufficient_evidence`.

## Modelo y errores

Usa Ollama HTTP con `qwen2.5:1.5b`, `temperature=0.2`, `num_ctx=8192`, salida
máxima de 512 tokens y JSON Schema. Los tokens especiales residuales se eliminan
antes de parsear. Fallos de transporte o JSON inválido se devuelven como errores
estructurados; RAG-03 orquestará los reintentos y auditoría de flujo completo.

`experiments/rag02_check.py` ejecuta un caso controlado y persiste tanto el
resultado como los errores. La prueba con contextos de reseñas reales queda
pendiente de los artefactos ML no versionados.
