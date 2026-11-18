# RAG-01 — Contrato de contexto de evidencia (#178, #179–#182)

## Propósito y límite

RAG-01 transforma una respuesta ya seleccionada por REC y los textos ya
recuperados por ML-03 en un contexto por destino. No interpreta una consulta,
no recalcula puntuaciones, no cambia el orden Top/Bottom y no ejecuta otra
búsqueda semántica.

El flujo de esta etapa es:

```text
REC: Top/Bottom + preference_results + doc_id
ML-03: RetrievedItem(id, entity_type, score, content, metadata)
      ↓
RAG-01: EvidenceCatalog → EvidenceContextBuilder → ContextLimiter
```

`EvidenceCatalog` recibe la respuesta ya obtenida de ML-03. Puede construirse
desde su salida global o por destino; en ambos casos resuelve el `doc_id` de REC
contra el `id` de ML, sin consultar el índice otra vez.

## Entrada requerida

REC debe incluir `status`, `original_query`, `warnings`, `top` y `bottom`. Cada
destino seleccionado requiere `destination_id` y una lista de
`preference_results`. Cada preferencia conserva `preference_id`, `feature_id`,
su estado REC y referencias `evidence` con `doc_id`.

ML-03 aporta el contrato ya existente `RetrievedItem`:

```json
{
  "id": "ev_0142",
  "entity_type": "evidence",
  "score": 0.87,
  "content": "Texto fuente recuperado por ML.",
  "metadata": {
    "destination_id": "dest_036",
    "feature_id": "paisaje:playa"
  }
}
```

ML-03 usa como `id` una clave compuesta
`destination_id::feature_id::doc_id`; REC conserva solo `doc_id`. RAG-01
resuelve una referencia REC con la terna
`metadata.doc_id + metadata.destination_id + metadata.feature_id`, y conserva
el ID compuesto de ML como `source_id` trazable. Para usar una evidencia,
`metadata.destination_id` debe ser igual al destino REC y `metadata.feature_id`
debe coincidir con la característica de la preferencia. Un cruce es un error de
contrato: nunca se reutiliza una evidencia de otro destino. Si ML no devolvió
un `doc_id` citado por REC, RAG-01 registra `missing_evidence`; no usa un
fragmento parcial de REC como sustituto.

## Salida

Cada contexto incluye, por destino:

- Identidad del destino, lista (`top`/`bottom`), posición y puntuaciones REC.
- Preferencias evaluadas, su estado y los IDs de evidencia asociados.
- Evidencia fuente con `source_id`, texto, similitud, metadatos, preferencias y
  afirmaciones asociadas.
- `missing_evidence` para referencias que no se pudieron resolver.
- Después de limitar: `context_text`, IDs incluidos/omitidos y presupuesto.

Los objetos de entrada no se mutan. `top` se conserva antes de `bottom` y el
orden dentro de cada lista es el de REC.

## Límite de ventana

`ContextBudget` separa, por destino, la ventana del modelo en:

```text
model_context_tokens - prompt_tokens - completion_tokens = evidencia disponible
```

La estimación es reproducible (`ceil(caracteres / 4)`) porque el endpoint local
de Ollama no expone tokenización previa. Es un control preventivo; RAG-02 debe
registrar el consumo real al ejecutar el modelo.

Se conserva la primera evidencia asociada a cada preferencia antes de incluir
evidencia adicional. Si no cabe una evidencia esencial, se devuelve error: no
se omite silenciosamente. Las evidencias no esenciales excluidas aparecen en
`omitted_evidence` con razón `context_budget`.

## Verificación y límite de integración

Las pruebas unitarias validan recuperación por ID, texto/meta fuente,
referencias inexistentes, deduplicación, separación entre destinos,
preservación de ranking y reducción determinista.

Los vectores e índices reales de ML (`artifacts/embeddings/`) no están
versionados. Por ello las pruebas de RAG-01 usan respuestas ML-03 controladas.
La prueba real requiere compartir o regenerar los artefactos de ML-02, sin
subirlos a Git.
