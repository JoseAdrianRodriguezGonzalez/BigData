"""Segmentación interna literal de #174; la conversión a REC-01 es #175."""
import json
from typing import Any

SYSTEM_PROMPT = """Eres un segmentador de consultas turísticas en español.
Devuelve SOLO un objeto JSON con seis listas: busca, evita, excluye_destinos,
ubicaciones, no_resueltas y senales. Copia fragmentos EXACTOS de la consulta actual.
No elijas destinos, categorías, atributos de ontología, pesos ni puntuaciones.

Las listas:
- "busca": fragmentos concretos de lo que el usuario QUIERE (clima, paisaje,
  actividades, comida, arquitectura, ambiente, servicios).
- "evita": fragmentos concretos de lo que el usuario RECHAZA (frases como
  "nada de...", "sin...", "evito...").
- "excluye_destinos": nombres de lugares concretos (pueblos, ciudades) que el
  usuario pide EXCLUIR ("nada de Tulum", "excluye X", "excepto Y").
- "ubicaciones": nombres de lugares o estados que el usuario BUSCA como destino.
- "no_resueltas": fragmentos subjetivos, coloquiales o vagos que no sabes
  clasificar, cada uno con su "razon" en español.
- "senales": objetos {"texto": frase literal de importancia u obligatoriedad,
  "preferencia": fragmento EXACTO de busca, evita o ubicaciones al que se refiere,
  "tipo": "obligatoriedad", "flexibilidad" o "importancia"}.

Reglas:
- Cada fragmento debe aparecer EXACTAMENTE como está en la consulta.
- No repitas fragmentos en las cinco listas de contenido. Las referencias en
  senales sí repiten la preferencia para vincularla. No dupliques la misma señal.
- Un lugar EXCLUIDO va únicamente en excluye_destinos: excepto Bacalar ->
  excluye_destinos ["Bacalar"]. No es un atributo rechazado ni ubicación deseada.
- Si la consulta no menciona nada para una lista, déjala vacía [].
- No agregues fragmentos que no estén en la consulta. No inventes nada.
- Rechazos de atributos van en evita CON su negación: "sin fiesta", "No quiero
  playas". No son ubicaciones. Bosque, mar, montañas y playas no son nombres de lugar.
- Extrae todas las preferencias concretas, aunque su concepto no esté en un catálogo.
  Conserva en no_resueltas lo vago (chido, bonito), alternativas indecisas y peticiones
  incompletas. No conviertas "no sé si A o B" en deseos confirmados de A y B.
- Si se pide y rechaza una característica, conserva ambos fragmentos con su polaridad;
  no resuelvas la contradicción ni borres una parte.
- Conserva mayúsculas, minúsculas y acentos del texto original.
- Señales: "necesito", "es indispensable", "es obligatorio" indican obligatoriedad;
  "preferiría", "si se puede", "no es obligatorio" indican flexibilidad;
  "lo más importante", "mi prioridad" indican importancia. Copia la grafía original.
  "quiero", "busco" o "prefiero" por sí solos no añaden una señal explícita.
- Vincula cada señal solo con las preferencias que modifica. Una señal compartida
  por una enumeración requiere un objeto por preferencia; un cambio de verbo o
  cláusula limita su alcance. Nunca asignes importancia numérica.
- Antes de responder revisa: todos los fragmentos están literalmente en la consulta,
  no faltan negaciones, cada exclusión está en su lista y las señales tienen enlace.
"""


def _ejemplos() -> list[tuple[str, dict[str, Any]]]:
    return [
        ("Quiero playas cálidas chidas", {
            "busca": ["playas", "cálidas"], "evita": [], "excluye_destinos": [],
            "ubicaciones": [], "no_resueltas": [
                {"texto": "chidas", "razon": "Expresión subjetiva; no se sabe qué atributo señala"}],
            "senales": []}),
        ("Deme algo bonito para vacacionar", {
            "busca": [], "evita": [], "excluye_destinos": [], "ubicaciones": [],
            "no_resueltas": [{"texto": "bonito", "razon": "Expresión vaga; no se asocia con seguridad a un atributo"}],
            "senales": []}),
        ("Necesito clima frío con bosque, nada de playas y excluye Tulum", {
            "busca": ["clima frío", "bosque"], "evita": ["nada de playas"],
            "excluye_destinos": ["Tulum"], "ubicaciones": [], "no_resueltas": [],
            "senales": [
                {"texto": "Necesito", "preferencia": "clima frío", "tipo": "obligatoriedad"},
                {"texto": "Necesito", "preferencia": "bosque", "tipo": "obligatoriedad"}]}),
        ("Busco algo con cenotes en Bacalar, lo más importante es descansar", {
            "busca": ["cenotes", "descansar"], "evita": [], "excluye_destinos": [],
            "ubicaciones": ["Bacalar"], "no_resueltas": [], "senales": [
                {"texto": "lo más importante", "preferencia": "descansar", "tipo": "importancia"}]}),
        ("Quiero bosque sin fiesta en Puebla, excepto Atlixco", {
            "busca": ["bosque"], "evita": ["sin fiesta"], "excluye_destinos": ["Atlixco"],
            "ubicaciones": ["Puebla"], "no_resueltas": [], "senales": []}),
        ("Es imprescindible tener laguna; si es posible, prefiero artesanías", {
            "busca": ["laguna", "artesanías"], "evita": [], "excluye_destinos": [],
            "ubicaciones": [], "no_resueltas": [], "senales": [
                {"texto": "Es imprescindible", "preferencia": "laguna", "tipo": "obligatoriedad"},
                {"texto": "si es posible", "preferencia": "artesanías", "tipo": "flexibilidad"}]}),
        ("No sé si visitar ruinas o nadar", {
            "busca": [], "evita": [], "excluye_destinos": [], "ubicaciones": [],
            "no_resueltas": [{"texto": "No sé si visitar ruinas o nadar", "razon": "Alternativas sin decidir"}],
            "senales": []}),
    ]


def ejemplos_del_prompt() -> list[tuple[str, dict[str, Any]]]:
    return _ejemplos()


def build_interpretation_messages(consulta: str) -> list[dict[str, str]]:
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for text, result in _ejemplos():
        messages.extend([{"role": "user", "content": text},
                         {"role": "assistant", "content": json.dumps(result, ensure_ascii=False)}])
    messages.append({"role": "user", "content": consulta})
    return messages


def build_interpretation_prompt(consulta: str) -> str:
    """Vista de inspección; la invocación real utiliza mensajes separados por rol."""
    return "\n\n".join(f"{m['role']}: {m['content']}" for m in build_interpretation_messages(consulta))


GRAPH_SYSTEM_PROMPT = """Extrae un grafo de la petición turística, SOLO JSON con nodes y edges.
La entrada contiene original_query y comparison_key. Copia textos/evidencias SOLO
de original_query; comparison_key ayuda a comparar, nunca reemplaza al original.
No inventes categorías, pesos, conceptos de ontología ni IDs de destinos.

Nodo: id, kind, text, occurrence, evidence. occurrence es la aparición literal
base cero del text en original_query. evidence es una frase literal que cubre
esa aparición. Cada mención tiene una función:
want = característica buscada; avoid = característica rechazada;
exclude = nombre propio de destino excluido; location = región/pueblo solicitado;
entity = término dependiente de una relación, NO petición independiente;
mandatory/flexible/priority = señal literal; unresolved = expresión vaga o indecisa.
Mar, playa y bosque no son nombres de destino. No quiero ir a X, excepto X,
excluye X, fuera de X -> exclude, no avoid. Rechazar suciedad no es rechazar playa.
En avoid y exclude, evidence incluye las palabras de rechazo/exclusión originales.

Arista: source, target, relation, evidence. evidence copia una frase que cubre
ambos extremos. modifies: señal -> want/avoid/location. near/in: want/avoid -> entity.
Hotel cerca de playa: want hotel, entity playa, arista near. No lo aplanes a dos deseos.
Suciedad en playa rechazada: avoid suciedad, entity playa, arista in.
Conserva todas las peticiones, negaciones y relaciones, incluso contradicciones.
Una señal compartida por una lista modifica cada petición; un nuevo verbo delimita alcance.
Si no hay señal ni relación near/in, edges debe ser []. Nunca crees una arista
para llenar la lista, nunca source=target. No enlaces entre sí deseos independientes
ni un deseo con un destino excluido o con una location: son peticiones separadas.

Señales permitidas (copiar grafía original):
mandatory: necesito, es obligatorio, es indispensable, es imprescindible, obligatoriamente.
flexible: preferiría/preferiria, me gustaría/me gustaria, si se puede, si es posible,
no es obligatorio. priority: lo más importante, mi prioridad.
Quiero, busco y prefiero por sí solos NO son señales. Sin señal, no la inventes.
No dupliques la misma aparición/función ni aristas. Señales y entity necesitan enlace.
Las alternativas sin decidir y palabras subjetivas se conservan como unresolved.
"""


CLAUSE_GRAPH_SYSTEM_PROMPT = """Extrae el grafo experimental V2 de una consulta turística en español.
Devuelve SOLO JSON con roots, modifiers, clauses, nodes, relations y qualifies.
No inventes conceptos, destinos, pesos ni texto fuera de original_query.

roots contiene solo intenciones compartidas usadas: want, avoid o exclude.
nodes contiene menciones literales: feature, location, entity o unresolved. Cada una requiere
id, kind, text, occurrence base cero y evidence literal que cubra text.
clauses separa cada petición independiente: id, root, target y evidence. target referencia un
node; exclude solo puede dirigirse a location. modifiers contiene mandatory/flexible/priority
literales. qualifies enlaza un modifier con UNA clause concreta.
relations crea una instancia por relación explícita: id, kind near/in, clause, subject, object y
Una relación debe cubrir literalmente subject y object. Si no puedes asignar alcance sin inventar,
usa unresolved. Mantén contradicciones como cláusulas separadas.
"""


def graph_examples():
    """Ejemplos de desarrollo del prompt, separados de los casos de evaluación."""
    def node(id, kind, text, evidence=None):
        return {"id": id, "kind": kind, "text": text, "occurrence": 0, "evidence": evidence or text}
    def edge(source, target, relation, evidence):
        return {"source": source, "target": target, "relation": relation, "evidence": evidence}
    return [
        ("Busco bosque; excluye Tequila", {"nodes": [
            node("a", "want", "bosque"), node("b", "exclude", "Tequila", "excluye Tequila")], "edges": []}),
        ("Necesito clima templado, preferiría playa", {"nodes": [
            node("a", "want", "clima templado"), node("b", "want", "playa"),
            node("c", "mandatory", "Necesito"), node("d", "flexible", "preferiría")], "edges": [
                edge("c", "a", "modifies", "Necesito clima templado"),
                edge("d", "b", "modifies", "preferiría playa")]}),
        ("Quiero posada cerca del río", {"nodes": [
            node("a", "want", "posada", "posada cerca del río"), node("b", "entity", "río")],
            "edges": [edge("a", "b", "near", "posada cerca del río")]}),
        ("Sin basura en la laguna", {"nodes": [
            node("a", "avoid", "basura", "Sin basura en la laguna"), node("b", "entity", "laguna")],
            "edges": [edge("a", "b", "in", "Sin basura en la laguna")]}),
        ("Quiero algo bonito, no sé si mar o montaña", {"nodes": [
            node("a", "unresolved", "bonito"), node("b", "unresolved", "no sé si mar o montaña")], "edges": []}),
        ("No quiero bosque", {"nodes": [
            node("a", "avoid", "bosque", "No quiero bosque")], "edges": []}),
        ("No quiero ir a Sayulita", {"nodes": [
            node("a", "exclude", "Sayulita", "No quiero ir a Sayulita")], "edges": []}),
        ("Busco playa", {"nodes": [node("a", "want", "playa")], "edges": []}),
    ]


def build_graph_messages(query: str) -> list[dict[str, str]]:
    from backend.interpretation.text import comparison_key
    def user(text):
        return {"role": "user", "content": json.dumps({"original_query": text,
                "comparison_key": comparison_key(text)}, ensure_ascii=False)}
    messages = [{"role": "system", "content": GRAPH_SYSTEM_PROMPT}]
    for text, graph in graph_examples():
        messages.extend([user(text), {"role": "assistant", "content": json.dumps(graph, ensure_ascii=False)}])
    return messages + [user(query)]


def build_graph_repair_messages(query: str, graph: dict, errors: list[dict]) -> list[dict[str, str]]:
    """Pide una única reparación auditada del contrato V1 ya parseado."""
    return [
        {"role": "system", "content": """Corrige un grafo V1 turístico y devuelve SOLO JSON con nodes y edges.
La consulta original no cambia. Corrige únicamente IDs, kind, occurrence, evidence o aristas
indicados por los errores. No inventes texto, destinos, pesos ni conceptos fuera de la consulta.
Conserva los elementos válidos. Toda evidencia debe ser literal."""},
        {"role": "user", "content": json.dumps({"original_query": query, "candidate_graph": graph,
            "validation_errors": errors}, ensure_ascii=False)},
    ]


def build_clause_graph_messages(query: str) -> list[dict[str, str]]:
    from backend.interpretation.text import comparison_key
    def user(text):
        return {"role": "user", "content": json.dumps({"original_query": text,
            "comparison_key": comparison_key(text)}, ensure_ascii=False)}
    examples = [
        ("Quiero playa", {"roots": [{"id": "want", "kind": "want"}], "modifiers": [],
         "clauses": [{"id": "c1", "root": "want", "target": "f1", "evidence": "Quiero playa"}],
         "nodes": [{"id": "f1", "kind": "feature", "text": "playa", "occurrence": 0, "evidence": "playa"}],
         "relations": [], "qualifies": []}),
        ("Necesito hotel cerca de playa", {"roots": [{"id": "want", "kind": "want"}],
         "modifiers": [{"id": "m1", "kind": "mandatory", "text": "Necesito", "occurrence": 0, "evidence": "Necesito"}],
         "clauses": [{"id": "c1", "root": "want", "target": "f1", "evidence": "Necesito hotel cerca de playa"}],
         "nodes": [{"id": "f1", "kind": "feature", "text": "hotel", "occurrence": 0, "evidence": "hotel cerca de playa"},
                   {"id": "e1", "kind": "entity", "text": "playa", "occurrence": 0, "evidence": "playa"}],
         "relations": [{"id": "r1", "kind": "near", "clause": "c1", "subject": "f1", "object": "e1", "evidence": "hotel cerca de playa"}],
         "qualifies": [{"modifier": "m1", "clause": "c1", "evidence": "Necesito hotel cerca de playa"}]}),
    ]
    messages = [{"role": "system", "content": CLAUSE_GRAPH_SYSTEM_PROMPT}]
    for text, graph in examples:
        messages.extend([user(text), {"role": "assistant", "content": json.dumps(graph, ensure_ascii=False)}])
    return messages + [user(query)]


SCOPED_GRAPH_SYSTEM_PROMPT = """Extrae un grafo V1.1 de una consulta turística, SOLO JSON con nodes y edges.
Cada node requiere id, kind, text, occurrence, evidence y clause_id. Cada edge requiere
id, source, target, relation, evidence y clause_id. Copia texto y evidencia literalmente
de original_query; no inventes categorías, destinos, pesos ni IDs de ontología.

Cada petición independiente usa un clause_id distinto (c1, c2...). want, avoid, exclude,
location, entity y unresolved usan su clause_id. mandatory, flexible y priority usan siempre
clause_id "shared" y se enlazan mediante modifies a una petición concreta. En modifies, el
clause_id de la arista debe ser el del destino. En near/in, source, target y arista deben tener
el mismo clause_id. Cada arista tiene un ID único. No mezcles nodos de cláusulas distintas.
"""


def build_scoped_graph_messages(query: str) -> list[dict[str, str]]:
    from backend.interpretation.text import comparison_key
    def user(text):
        return {"role": "user", "content": json.dumps({"original_query": text,
            "comparison_key": comparison_key(text)}, ensure_ascii=False)}
    examples = scoped_graph_examples()
    messages = [{"role": "system", "content": SCOPED_GRAPH_SYSTEM_PROMPT}]
    for text, graph in examples:
        messages.extend([user(text), {"role": "assistant", "content": json.dumps(graph, ensure_ascii=False)}])
    return messages + [user(query)]


def scoped_graph_examples():
    """Deriva ejemplos V1.1 de los ejemplos de desarrollo V1, no de fixtures."""
    examples = []
    for text, graph in graph_examples():
        nodes = [dict(node, clause_id="shared" if node["kind"] in {"mandatory", "flexible", "priority"} else f"c{index + 1}")
                 for index, node in enumerate(graph["nodes"], 1)]
        by_id = {node["id"]: node for node in nodes}
        edges = []
        for index, edge in enumerate(graph["edges"], 1):
            source, target = by_id[edge["source"]], by_id[edge["target"]]
            clause_id = target["clause_id"] if edge["relation"] == "modifies" else source["clause_id"]
            if edge["relation"] in {"near", "in"}:
                target["clause_id"] = clause_id
            edges.append(dict(edge, id=f"r{index}", clause_id=clause_id))
        examples.append((text, {"nodes": nodes, "edges": edges}))
    return examples


MINIMAL_SYSTEM_PROMPT = """Extrae SOLO JSON con claims y signals de una consulta turística.
Cada claim tiene kind (want, avoid, exclude, location o unresolved) y quote. Cada signal tiene
kind (mandatory, flexible o priority) y quote. quote debe ser un fragmento literal, único y
copiado exactamente de original_query. Quiero, busco y prefiero por sí solos NUNCA son signals.
No generes IDs, posiciones, evidencia, aristas, destinos,
features de ontología, pesos ni referencias entre elementos. Si un fragmento se repite y no puedes
copiar una cita única, usa una cita literal más amplia que siga siendo solo esa petición.
"""


def build_minimal_messages(query: str) -> list[dict[str, str]]:
    from backend.interpretation.text import comparison_key
    examples = [
        ("Quiero playa y evito fiesta", {"claims": [{"kind": "want", "quote": "playa"}, {"kind": "avoid", "quote": "evito fiesta"}], "signals": []}),
        ("Necesito bosque", {"claims": [{"kind": "want", "quote": "bosque"}], "signals": [{"kind": "mandatory", "quote": "Necesito"}]}),
        ("Excluye Tulum", {"claims": [{"kind": "exclude", "quote": "Tulum"}], "signals": []}),
    ]
    messages = [{"role": "system", "content": MINIMAL_SYSTEM_PROMPT}]
    for text, result in examples:
        messages.extend([{"role": "user", "content": json.dumps({"original_query": text, "comparison_key": comparison_key(text)}, ensure_ascii=False)}, {"role": "assistant", "content": json.dumps(result, ensure_ascii=False)}])
    return messages + [{"role": "user", "content": json.dumps({"original_query": query, "comparison_key": comparison_key(query)}, ensure_ascii=False)}]


GENERIC_GRAPH_SYSTEM_PROMPT = """Extrae un grafo V3 de una consulta turística en español.
Devuelve SOLO un objeto JSON con clauses, nodes, relations, modifiers y qualifies. No añadas
texto fuera del JSON ni inventes palabras, destinos, IDs o categorías.

Campos obligatorios:
- clause: id, intent (want/avoid/exclude), target y evidence.
- node: id, kind (concept/entity/location/unresolved), text, occurrence y evidence.
- relation: id, clause, predicate, predicate_occurrence, arguments y evidence.
- modifier: id, kind (mandatory/flexible/priority), text, occurrence y evidence.
- qualifies: modifier, clause y evidence.
COBERTURA OBLIGATORIA:
- Cada característica explícita que el usuario busca o rechaza debe tener
  exactamente una clause y un node target.
- No omitas características por ser adjetivos, complementos o estar introducidas
  por "con", "de" o "que".
- "Una playa cálida con agua cristalina" contiene, como mínimo, las preferencias
  "playa", "cálida" y "agua cristalina".
- "playa" y "cálida" son conceptos independientes cuando pueden expresar
  características evaluables por separado.
- "agua cristalina" puede conservarse como un único concepto compuesto.
- Las palabras que no puedan interpretarse con seguridad deben conservarse
  como unresolved; nunca las descartes.
- Antes de responder, comprueba que cada preferencia explícita esté representada
  y que no haya nodes concept sin una clause.

 "con" NO es un predicate admitido.

Cuando "con" introduce una característica, atributo, actividad,
servicio o elemento que el usuario desea, representa ese elemento
como una clause independiente.

Ejemplos:
- "playa con agua cristalina":
  want playa; want agua cristalina.
- "montaña con cabañas":
  want montaña; want cabañas.
- "pueblo con gastronomía tradicional":
  want pueblo; want gastronomía tradicional.
- "hotel con piscina":
  want hotel; want piscina.

No conviertas "con" en una relation.
No omitas el complemento introducido por "con". 
Cada ID referido debe existir. occurrence cuenta desde cero la aparición literal de text.
text y evidence deben copiar exactamente mayúsculas, minúsculas y acentos de original_query.
evidence debe ser un fragmento literal que cubra el elemento al que respalda.

Una clause expresa una petición. concept es una petición independiente; entity solo es un
referente de una relación; location es un lugar solicitado o excluido; unresolved conserva lo
ambiguo. Una relation conserva una preposición o locución literal: en, cerca de, arriba de,
debajo de, entre, frente a, al lado de, junto a, a orillas de, desde, hasta, sobre o bajo.
El primer argumento es el target de su clause y los demás son referentes. "entre bosque y río"
tiene tres argumentos. No crees nodos para preposiciones.

NUNCA uses como predicate: y, e, pero, quiero, busco, prefiero, ir a, no quiero ni un verbo.
Una exclusión como "no quiero ir a Tulum" es exclude con target location, no una relation.
Una enumeración contiene clauses independientes, no relaciones. Una frase compuesta cuyo
significado depende de todas sus palabras (por ejemplo, "museos de arte" o "mucha arena")
es un solo concept. "en" seguido de una región o destino solicitado se representa como un
node location y una clause independiente, no como una relación que impida filtrar la ubicación.
Si no puedes estructurar una relación literalmente, conserva la frase como unresolved.
Una consulta no vacía nunca puede devolver nodes vacío. Las señales mandatory, flexible y
priority se enlazan con qualifies a una clause; no dupliques señales del mismo tipo y alcance."""


def generic_graph_examples():
    def node(identifier, kind, text, evidence=None):
        return {"id": identifier, "kind": kind, "text": text, "occurrence": 0,
                "evidence": evidence or text}
    return [
        ("Quiero playas calidas  chidas", {
                    "clauses": [
                {
                    "id": "c1",
                    "intent": "want",
                    "target": "n1",
                    "evidence": "Quiero playas"
                },
                {
                    "id": "c2",
                    "intent": "want",
                    "target": "n2",
                    "evidence": "calidas"
                }
            ],
            "nodes": [
                node("n1", "concept", "playas"),
                node("n2", "concept", "calidas"),
                node("n3", "unresolved", "chidas")
            ],
            "relations": [],
            "modifiers": [],
            "qualifies": [],
    }),
        ("Busco hostal entre bosque y rio", {
            "clauses": [{"id": "c1", "intent": "want", "target": "n1", "evidence": "Busco hostal entre bosque y rio"}],
            "nodes": [node("n1", "concept", "hostal"), node("n2", "entity", "bosque"), node("n3", "entity", "rio")],
            "relations": [{"id": "r1", "clause": "c1", "predicate": "entre", "predicate_occurrence": 0,
                           "arguments": ["n1", "n2", "n3"], "evidence": "hostal entre bosque y rio"}],
            "modifiers": [], "qualifies": [],
        }),
        ("Quiero playas calidas  chidas", {
            "clauses": [{"id": "c1", "intent": "want", "target": "n1", "evidence": "Quiero playas calidas  chidas"}, {"id": "c2", "intent": "want", "target": "n2", "evidence": "Quiero playas calidas  chidas"}],
            "nodes": [node("n1", "concept", "playas"), node("n2", "concept", "calidas"), node("n3", "unresolved", "chidas")],
            "relations": [], "modifiers": [], "qualifies": [],
        }),
        ("Quiero senderos y miradores; descarta Mazatlán", {
            "clauses": [
                {"id": "c1", "intent": "want", "target": "n1", "evidence": "Quiero senderos"},
                {"id": "c2", "intent": "want", "target": "n2", "evidence": "miradores"},
                {"id": "c3", "intent": "exclude", "target": "n3", "evidence": "descarta Mazatlán"},
            ],
            "nodes": [node("n1", "concept", "senderos"), node("n2", "concept", "miradores"),
                      node("n3", "location", "Mazatlán", "Mazatlán")],
            "relations": [], "modifiers": [], "qualifies": [],
        }),
        ("Busco galerías de arte en Oaxaca", {
            "clauses": [
                {"id": "c1", "intent": "want", "target": "n1", "evidence": "Busco galerías de arte"},
                {"id": "c2", "intent": "want", "target": "n2", "evidence": "en Oaxaca"},
            ],
            "nodes": [node("n1", "concept", "galerías de arte"), node("n2", "location", "Oaxaca", "Oaxaca")],
            "relations": [], "modifiers": [], "qualifies": [],
        }),
    ]


def build_generic_graph_messages(query: str) -> list[dict[str, str]]:
    from backend.interpretation.text import comparison_key
    def user(text):
        return {"role": "user", "content": json.dumps({"original_query": text,
                "comparison_key": comparison_key(text)}, ensure_ascii=False)}
    messages = [{"role": "system", "content": GENERIC_GRAPH_SYSTEM_PROMPT}]
    for text, graph in generic_graph_examples():
        messages.extend([user(text), {"role": "assistant", "content": json.dumps(graph, ensure_ascii=False)}])
    return messages + [user(query)]


def build_generic_graph_repair_messages(query: str, graph: dict, errors: list[dict]) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": """Corrige un grafo V3 y devuelve SOLO JSON con clauses, nodes,
relations, modifiers y qualifies. Conserva texto, mayúsculas, minúsculas, acentos y preposiciones
literales de original_query.
No vacíes nodes para reparar un error. Conserva cada deseo, rechazo y exclusión independiente;
una enumeración con "y" requiere una clause y node por cada deseo. Si candidate_graph usa "y",
"e" o un verbo como predicate, elimina esa relation y crea las clauses independientes que falten.
Una exclusión debe tener target location. Si una relación no puede estructurarse literalmente,
usa un nodo unresolved con la frase original. Si un node concept o location representa una petición explícita y no tiene
una clause, crea la clause correspondiente.
Si una preferencia explícita de original_query está ausente del candidate_graph,
incorpórala conservando su texto literal.
No elimines preferencias válidas para simplificar el grafo.
"con" no es una relation válida. Si aparece como predicate,
elimina esa relation y conserva el sujeto y su complemento como
clauses independientes, cada uno con su node correspondiente.
"""},
        {"role": "user", "content": json.dumps({"original_query": query,
            "candidate_graph": graph, "validation_errors": errors}, ensure_ascii=False)},
    ]


def build_generic_graph_parse_repair_messages(query: str, content: str) -> list[dict[str, str]]:
    """Repara una salida V3 cruda que no alcanzó a convertirse en JSON."""
    return [
        {"role": "system", "content": """Convierte la salida candidata en un único JSON V3 válido con
clauses, nodes, relations, modifiers y qualifies. Conserva únicamente texto literal de
original_query. No inventes elementos. Corrige sintaxis, IDs y referencias; y, verbos y
exclusiones de destino no son relaciones. Devuelve SOLO el JSON corregido."""},
        {"role": "user", "content": json.dumps({"original_query": query,
            "candidate_output": content}, ensure_ascii=False)},
    ]


V3_CLAIMS_SYSTEM_PROMPT = """Extrae intención turística mínima en español. Devuelve SOLO JSON con
claims y signals; no generes IDs, nodos, aristas, relations, offsets ni occurrence.

Cada claim tiene intent (want, avoid, exclude, location o unresolved) y quote. quote copia un
fragmento literal exacto de original_query. Cada deseo, rechazo, exclusión o ubicación
independiente requiere su propio claim. "no quiero ir a Tulum" es exclude con quote "Tulum".
Una ubicación solicitada como "en Oaxaca" es location. "playa con clima cálido" son dos claims
want, no una relation. Conserva frases cuyo significado depende de todas sus palabras como un solo
quote, por ejemplo "mucha arena". No inventes conceptos, destinos ni relaciones.

Cada signal tiene kind (mandatory, flexible o priority), quote y target. target debe coincidir
exactamente con quote de un claim. Copia texto, mayúsculas, minúsculas y acentos de original_query.
No dupliques señales del mismo tipo sobre el mismo claim. Usa [] para listas vacías."""


V3_RELATIONS_SYSTEM_PROMPT = """Decide relaciones preposicionales explícitas entre claims existentes. Devuelve SOLO JSON con
relations; no crees claims, signals, IDs, nodos ni occurrence.

Cada relation tiene subject, predicate, references y evidence. subject debe coincidir exactamente
con quote de un claim want o avoid ya extraído. predicate es solo una preposición o locución
literal: en, cerca de, arriba de, debajo de, entre, frente a, al lado de, junto a, a orillas de,
detrás de, desde, hasta, sobre o bajo. references contiene uno o más fragmentos literales que
aparecen en la consulta; evidence cubre subject, predicate y references.

NUNCA uses como predicate: y, e, pero, quiero, busco, prefiero, ir a, no quiero ni un verbo.
Una exclusión como "no quiero ir a Tulum" no es una relation. Una enumeración con "y" son claims
independientes, no una relation. Si "entre" expresa indecisión entre destinos, no crees relation.
Si no hay relación espacial o contextual explícita, devuelve relations: []. No inventes relaciones."""


def generic_claim_examples():
    return [
        ("Quiero playas y mucha arena y no quiero ir a Tulum", {
            "claims": [
                {"intent": "want", "quote": "playas"},
                {"intent": "want", "quote": "mucha arena"},
                {"intent": "exclude", "quote": "Tulum"},
            ], "signals": [],
        }),
        ("Busco galerías de arte en Oaxaca", {
            "claims": [{"intent": "want", "quote": "galerías de arte"},
                       {"intent": "location", "quote": "Oaxaca"}],
            "signals": [],
        }),
        ("Me gustaría un alojamiento frente al mar, obligatoriamente", {
            "claims": [{"intent": "want", "quote": "un alojamiento"}],
            "signals": [{"kind": "mandatory", "quote": "obligatoriamente",
                         "target": "un alojamiento"}],
        }),
    ]


def generic_relation_examples():
    return [
        ("Busco una cabaña entre el bosque y el río", {
            "claims": [{"intent": "want", "quote": "una cabaña"}],
            "relations": [{"subject": "una cabaña", "predicate": "entre",
                           "references": ["el bosque", "el río"],
                           "evidence": "una cabaña entre el bosque y el río"}],
        }),
        ("Quiero un hotel cerca de la playa", {
            "claims": [{"intent": "want", "quote": "un hotel"}],
            "relations": [{"subject": "un hotel", "predicate": "cerca de",
                           "references": ["la playa"],
                           "evidence": "un hotel cerca de la playa"}],
        }),
        ("Me interesan los sitios arqueológicos.", {
            "claims": [{"intent": "want", "quote": "los sitios arqueológicos"}],
            "relations": [],
        }),
    ]


def build_v3_claim_messages(query: str) -> list[dict[str, str]]:
    from backend.interpretation.text import comparison_key

    def user(text):
        return {"role": "user", "content": json.dumps({"original_query": text,
                "comparison_key": comparison_key(text)}, ensure_ascii=False)}

    messages = [{"role": "system", "content": V3_CLAIMS_SYSTEM_PROMPT}]
    for text, result in generic_claim_examples():
        messages.extend([user(text), {"role": "assistant", "content": json.dumps(result, ensure_ascii=False)}])
    return messages + [user(query)]


def build_v3_relation_messages(query: str, claims: list[dict]) -> list[dict[str, str]]:
    from backend.interpretation.text import comparison_key

    def user(text):
        return {"role": "user", "content": json.dumps({"original_query": text,
                "comparison_key": comparison_key(text)}, ensure_ascii=False)}

    messages = [{"role": "system", "content": V3_RELATIONS_SYSTEM_PROMPT}]
    for text, result in generic_relation_examples():
        messages.extend([user(text), {"role": "assistant", "content": json.dumps(result, ensure_ascii=False)}])
    messages.append({"role": "user", "content": json.dumps({
        "original_query": query,
        "comparison_key": comparison_key(query),
        "claims": claims,
    }, ensure_ascii=False)})
    return messages


def build_v3_claim_repair_messages(query: str, candidate: object, errors: list[dict]) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": """Corrige claims y signals de una intención turística mínima y
devuelve SOLO JSON con claims y signals. Conserva únicamente citas literales de original_query. No
generes IDs, nodos, aristas ni offsets. Los deseos unidos por y son claims separados; una exclusión
es exclude; y, e y verbos no son predicates. Conserva los claims válidos y corrige solo los errores."""},
        {"role": "user", "content": json.dumps({"original_query": query,
            "candidate_intent": candidate, "validation_errors": errors}, ensure_ascii=False)},
    ]


def build_v3_relation_repair_messages(query: str, candidate: object, errors: list[dict]) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": """Corrige relaciones preposicionales de una intención turística
mínima y devuelve SOLO JSON con relations. No crees claims ni signals. subject debe coincidir con un
claim ya extraído. y, e, pero, quiero, busco, prefiero, ir a y verbos no son predicates. Corrige solo
los errores indicados; conserva las relaciones válidas."""},
        {"role": "user", "content": json.dumps({"original_query": query,
            "candidate_relations": candidate, "validation_errors": errors}, ensure_ascii=False)},
    ]
