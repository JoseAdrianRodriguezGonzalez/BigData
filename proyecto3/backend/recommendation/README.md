# REC: primer contrato y catálogo de investigación

## Catálogo de hechos investigados

`backend/recommendation/destination_facts.template.json` contiene el catálogo
de los 40 destinos con IDs y regiones alineados al mapa del proyecto. Los
40 destinos tienen al menos un hecho candidato respaldado por páginas de
SECTUR; hay 146 hechos candidatos en total. Todos llevan
`review_status: needs_human_review` y **no deben alimentar el ranking todavía**.
La página puede referirse a la región o municipio, estar desactualizada o no
respaldar la etiqueta taxonómica exacta: revisar individualmente afirmación,
alcance y `feature_id`. 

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
- Una característica por hecho. No etiquetar una categoría general como
  `paisaje` o `clima`: usar un `feature_id` activo específico, por ejemplo
  `paisaje:bosque`.
- `status`: `present` o `absent` **solo si existe evidencia explícita**. La lista
  vacía significa `unknown`, no ausencia de la característica.
- Documentar fuente, fecha y alcance. Un hotel sin playa no demuestra que el
  pueblo no tenga playa; tampoco la ausencia de menciones en reseñas.
- Los datos de esta plantilla aún no se incorporan al pipeline ni al ranking.
  Son un insumo curable para integrar posteriormente, no una segunda fuente
  automática de verdad que sustituya `data03_profile_features`.

## Consultas sintéticas

`tests/fixtures/synthetic_queries.json` contiene 110 consultas y contratos
esperados propuestos para revisión humana. Son casos de prueba, **no reseñas**;
no se mezclan con REST-MEX ni se usan como evidencia de destinos. Incluyen
lenguaje coloquial, ambigüedades, restricciones y contradicciones. Las groserías
y los intensificadores no tienen una interpretación fija: el contexto puede
aclarar polaridad o alcance, pero no autoriza a inventar atributos. El corpus no
es un contrato aprobado ni todas sus etiquetas necesariamente pasan el
validador actual; sirve para especificar comportamiento y detectar diferencias.
Los casos q101–q110 contemplan «vale la pena» según el contexto: puede expresar
una pregunta valorativa o una evaluación de una experiencia. No equivale por sí
solo a calidad, precio, un atributo turístico ni una exclusión. Las consultas
por un destino concreto o comparaciones no tienen representación específica en
el contrato actual y se conservan como no resueltas para revisión con LLM-02.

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

## REC-03 / REC-04: evaluación explicable y selección

`engine.py` añade un primer motor por destino y `select_top_bottom` selecciona
hasta cinco destinos con mayor compatibilidad demostrada y hasta cinco con
mayor incompatibilidad demostrada. Cada resultado conserva puntuación,
cobertura, evaluación por preferencia y citas/evidencias. No se devuelve una
lista intermedia como parte del contrato público.

- La falta de evidencia se representa con `null`/`unknown`, nunca como cero ni
  como compatibilidad o incompatibilidad automática.
- Un Top estricto requiere destino elegible y evidencia positiva. Restricciones
  obligatorias no verificadas quedan fuera del Top; las exclusiones explícitas
  y las regiones obligatorias se aplican como filtros.
- Bottom requiere incompatibilidad sustentada por evidencia; la lista puede ser
  parcial o vacía. Si Top o Bottom no llegan a cinco, se devuelve el aviso
  `No hay evidencia suficiente para justificar un Top o Bottom completo.`
- Top y Bottom no comparten destino. Los empates se resuelven determinísticamente
  por cobertura y luego `destination_id`.
- El proveedor semántico es un adaptador inyectable: debe regresar similitud en
  `[0, 1]`, `doc_id`, texto y afirmación (`affirmed`, `negated` o `ambiguous`).
  No hay proveedor ni modelo asumido por el motor. Una similitud sin evidencia
  textual/trazable y sin afirmación no se usa.
- Pesos semántico/estructurado son configurables e iguales por defecto como
  punto inicial experimental, no como calibración validada. Si ambas señales
  aparecen, el resultado advierte del posible doble conteo.
- La polaridad global de reseñas no forma parte del puntaje de aspecto. Los
  hechos externos de `destination_facts.template.json` tampoco se consumen:
  requieren revisión humana antes de cualquier integración.

La interfaz actual consume `ProfileRepository` y el validador REC-02. Para
integración plug-and-play, el equipo ML debe conectar su recuperador como
`SemanticEvidenceProvider`; DATA-03 debe entregar perfiles/evidencias con los
estados y citas del esquema existente. El umbral de soporte, transformación de
similitud y política para contradicciones son parámetros que deben revisarse
con los equipos propietarios de esos componentes y validarse con evidencia.
