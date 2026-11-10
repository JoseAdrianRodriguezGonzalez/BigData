# REC: primer contrato y catálogo de investigación

## Entorno virtual

Dentro de **tu** entorno virtual activo (no el Python del sistema):

```bash
python -m pip install -r requirements.txt
python -m pytest tests/unit/test_rec_preferences.py -q
python -m pytest tests/unit -q
```

`requirements.txt` instala dependencias principales, backends de base de datos y
`pytest`. La traducción con modelos grandes es opcional y figura comentada; si
se necesita, instalar `torch transformers sentencepiece sacremoses`. Para
instalaciones fijadas exactamente, sigue disponible `uv.lock`. No se ejecutan
pruebas del sistema final con `main.py` todavía: API/CLI están pendientes.

## Catálogo de hechos investigados

Rellenar progresivamente `backend/recommendation/destination_facts.template.json`
para compartirlo mediante Git. Si prefieres investigar localmente antes de
publicar, copiarlo a `data/reference/destination_facts.json`; `data/` está
ignorado por Git y **esa copia no se incluirá en el PR**.
La plantilla trae 10 pueblos con identificadores y regiones del mapa interno;
**no contiene afirmaciones turísticas verificadas**.

Para cada destino, agregar elementos a `facts` con este formato (ejemplo de
estructura, NO un hecho demostrado):

```json
{
  "feature_id": "paisaje:bosque",
  "status": "present",
  "source_title": "Título de la fuente consultada",
  "source_url": "https://ejemplo.org/fuente",
  "verified_at": "2026-11-09",
  "notes": "Qué respalda exactamente la fuente; periodo o alcance si aplica"
}
```

- `feature_id`: preferir conceptos de producción en
  `pipeline/feature_extraction/destination_ontology.json`; si no existe,
  anotarlo como propuesta y **no** usarlo para ranking hasta acordar taxonomía.
- `status`: `present` o `absent` **solo si existe evidencia explícita**. La lista
  vacía significa `unknown`, no ausencia de la característica.
- Documentar fuente, fecha y alcance. Un hotel sin playa no demuestra que el
  pueblo no tenga playa; tampoco la ausencia de menciones en reseñas.
- Los datos de esta plantilla aún no se incorporan al pipeline ni al ranking.
  Son un insumo curable para integrar posteriormente, no una segunda fuente
  automática de verdad que sustituya `data03_profile_features`.

## Preferencias estructuradas (REC-01, propuesta inicial)

Ver `preferences.example.json`. Campos de nivel superior obligatorios:
`schema_version`, `original_query`, `preferences`, `locations`,
`excluded_destinations`, `unresolved`. Una preferencia conserva `original_text`,
`category`, `attribute`, `polarity` (`positive`/`negative`), `requirement`
(`mandatory`/`flexible`) y `weight` en `(0, 3]`. Un peso `1.0` por defecto es
una regla del sistema, **no** una intención inferida del usuario. `locations`
contiene `{ "region": "Jalisco", "requirement": "mandatory", "original_text": "Jalisco" }`;
`excluded_destinations` contiene `{ "destination_id": "dest_036", "original_text": "Tulum" }`.
Los identificadores de regiones y pueblos vienen de `town_map.py`.

`validate_preferences` en `preferences.py` valida tipos, procedencia literal en
la consulta, conceptos **activos** en la ontología, ubicaciones y exclusiones.
No es un interpretador: no corrige libremente texto ni adivina sinónimos. Si el
concepto recibido no existe, mueve la expresión original a `unresolved` y no
la puntúa. Si existe información suficiente, el estado es `ready` aunque haya
fragmentos no resueltos; las contradicciones o la falta total de señales dan
`needs_clarification`. JSON inválido o tipos erróneos dan `invalid` sin
preferencias utilizables. El resultado incluye avisos y permite informar al
usuario qué fragmentos no se pudieron precisar.

La asignación `cálidas` → `clima:calido` del ejemplo es **provisional**:
también podría referirse al agua. Si importa esa distinción, el intérprete
debería conservarla como no resuelta o pedir aclaración; `chidas` nunca debe
convertirse por defecto en una característica como `tranquilo`.

Este módulo es un contrato inicial para discutir con LLM-02, no cambia los
contratos DATA-03 ni añade un ranking artificial.
