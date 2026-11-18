# LLM-02 — Experimento de grafo y contrato REC (#174–#177)

## Contrato interno propuesto

Un grafo pequeño escrito directamente en JSON: `nodes` y `edges`. No requiere
base de grafos. El LLM propone fragmentos literales, funciones y relaciones; Python
resuelve posiciones y catálogos. La consulta original nunca se sustituye por la
normalizada. Los IDs del grafo no son IDs de destinos.

Cada nodo contiene `id`, `kind`, `text`, `occurrence` (aparición exacta, base cero)
y `evidence` literal que cubre esa aparición. Funciones: `want`, `avoid`,
`exclude`, `location`, `entity`, `mandatory`, `flexible`, `priority`, `unresolved`.
`avoid` conserva un atributo rechazado y evidencia con la negación; `exclude`
conserva el nombre de un destino con evidencia de exclusión. La validación de
procedencia no demuestra por sí sola que esa clasificación sea correcta.

Las aristas tienen `source`, `target`, `relation` y `evidence` literal que cubre
ambos extremos. Relaciones:

- `modifies`: señal → petición (`want`, `avoid` o `location`).
- `near` / `in`: petición (`want` o `avoid`) → entidad dependiente.

El grafo no incluye categorías de ontología, pesos ni identificadores de pueblos.
Los fragmentos indecisos se conservan en `unresolved`, sin crear deseos confirmados.
Las señales solo se aceptan con un vocabulario experimental explícito; una señal
fuera de ese vocabulario no se adivina. Las contradicciones se conservan para REC.

## Normalización y literalidad

`text.py` ofrece claves NFC/casefold y claves sin acentos solo para catálogos y
señales conocidas. No se usan para verificar la literalidad. Los offsets se
calculan sobre el original, con índices Python `[start:end]`; una aparición
repetida exige referencia explícita. No se repara texto inventado ni se selecciona
silenciosamente otra aparición. NFC puede cambiar la longitud: sus offsets no se
trasladan al original.

## Responsabilidades

- #174: grafo literal y conservación de relaciones; comparar contra listas.
- #175: grafo validado → contrato REC-01 v1.0 → `validate_preferences` real.
- #176: pruebas fijas de extracción, alcance y conversión, con resultados por etapa.
- #177: errores estructurados y un reintento acotado para fallos recuperables;
  conservar todos los intentos, sin prometer detección general de omisiones.

La normalización admite equivalencias exactas completas de conceptos activos;
no puntúa una bolsa de palabras de una condición compleja. Las relaciones `near`
e `in` no tienen representación suficiente en REC-01: se conserva la condición
completa en `unresolved`, sin convertirla en preferencias independientes. Una
ubicación que nombra un pueblo no se convierte en todo su estado. No se usan los
hechos externos pendientes de revisión del catálogo de investigación.

Por defecto las preferencias son flexibles, peso 1.0 (regla del sistema). Una
señal `mandatory` cambia el requisito; `flexible` lo explicita. Una prioridad no
tiene escala numérica acordada: se conserva con su alcance en `unresolved` y un
aviso, manteniendo 1.0. Modificadores incompatibles requieren aclaración.
Las regiones solicitadas son filtros obligatorios por defecto salvo señal
explícita de flexibilidad; esta política debe revisarse con REC. Una condición
explícitamente obligatoria que no pueda representarse requiere aclaración, aunque
REC acepte otras preferencias. El consumidor debe respetar el estado global de
interpretación y mostrar la información no resuelta.

El servicio permite hasta dos intentos; la comparación del modelo usa uno por
consulta en ambos modos para no ocultar el primer fallo ni favorecer al grafo.

## Evaluación fijada antes de ejecutar

`llm02_graph_cases.json` propone 40 casos de desarrollo/regresión y 12 reservados
nuevos; los autores conocen las consultas, no es una evaluación ciega externa.
Cada caso fija un grafo controlado y expectativas del contrato y estado final.
Los casos de Marco son referencia propuesta: no se asumen etiquetas aprobadas.
Los casos antiguos permanecen intactos. Las salidas inválidas y fallos técnicos
se prueban por separado con fixtures y transporte simulado.

Primero se comprueba #175 con grafos preparados, sin depender del LLM. Después
se comparan listas y grafo usando las mismas consultas y expectativas comunes,
incluyendo literalidad, pérdidas de relaciones, contrato final y latencia. El
reservado no se usa para seleccionar prompts. Todos los intentos y fallos se
guardan. Pasar el validador de Marco no equivale a acertar la interpretación.

No se adopta el grafo como formato activo solo por ser más expresivo. Se documenta
si supera, iguala o empeora la extracción con listas, y las condiciones todavía
no resueltas. Una omisión semántica puede atravesar validadores estructurales.
