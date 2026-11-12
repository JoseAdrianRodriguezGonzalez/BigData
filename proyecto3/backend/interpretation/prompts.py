#Generación del prompt de segmentación de consultas (LLM-02.1, #174)
#Diseño en dos etapas: el LLM segmenta; el normalizador previsto en #175 convierte a REC-01.
import json
from typing import Any

def _ejemplos() -> list[tuple[str, dict[str, Any]]]:
    ejemplos = [
        (
            "Quiero playas cálidas chidas",
            {
                "busca": ["playas", "cálidas"],
                "evita": [],
                "excluye_destinos": [],
                "ubicaciones": [],
                "no_resueltas": [{"texto": "chidas", "razon": "Expresión subjetiva; no se sabe qué atributo señala"}],
            },
        ),
        (
            "Deme algo bonito para vacacionar",
            {
                "busca": [],
                "evita": [],
                "excluye_destinos": [],
                "ubicaciones": [],
                "no_resueltas": [{"texto": "bonito", "razon": "Expresión vaga; no se asocia con seguridad a un atributo"}],
            },
        ),
        (
            "Necesito clima frío con bosque, nada de playas y excluye Tulum",
            {
                "busca": ["clima frío", "bosque"],
                "evita": ["nada de playas"],
                "excluye_destinos": ["Tulum"],
                "ubicaciones": [],
                "no_resueltas": [],
            },
        ),
        (
            "Busco algo con cenotes en Bacalar, lo más importante es descansar",
            {
                "busca": ["cenotes", "descansar"],
                "evita": [],
                "excluye_destinos": [],
                "ubicaciones": ["Bacalar"],
                "no_resueltas": [],
            },
        ),
        (
            "Quiero bosque sin fiesta en Puebla, excepto Atlixco",
            {
                "busca": ["bosque"],
                "evita": ["sin fiesta"],
                "excluye_destinos": ["Atlixco"],
                "ubicaciones": ["Puebla"],
                "no_resueltas": [],
            },
        ),
    ]
    return ejemplos


REGISTRO_EJEMPLOS = "\n\n".join(
    f"Consulta: {consulta}\nJSON: {json.dumps(salida, ensure_ascii=False)}"
    for consulta, salida in _ejemplos()
)

SYSTEM_PROMPT = """Tarea: leer la consulta del usuario y copiar sus fragmentos tal cual
están escritos en las listas correctas. No interpretes ni traduzcas: SOLO copias
los fragmentos literales. Eres conservador: ante la duda, va a no_resueltas.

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

Reglas:
- Cada fragmento debe aparecer EXACTAMENTE como está en la consulta.
- No repitas un fragmento en dos listas. Un lugar excluido va en
  excluye_destinos, no en evita.
- Si la consulta no menciona nada para una lista, déjala vacía [].
- No agregues fragmentos que no estén en la consulta. No inventes nada.
- Revisa cada rechazo: sin fiesta -> evita; nada de playas -> evita;
  excepto un lugar -> excluye_destinos. No omitas negaciones ni palabras vagas.
- Conserva mayúsculas, minúsculas y acentos del texto original.
"""

_MARCA_CONSULTA = "Consulta del usuario:"


def build_interpretation_prompt(consulta: str) -> str:
    #Arma el prompt final de segmentación con ejemplos y la consulta del usuario
    return f"""{SYSTEM_PROMPT}
Ejemplos:
{REGISTRO_EJEMPLOS}
{_MARCA_CONSULTA} {consulta}

JSON:"""


def ejemplos_del_prompt() -> list[tuple[str, dict[str, Any]]]:
    #Acceso para pruebas: (consulta, salida esperada como dict)
    return [(consulta, salida) for consulta, salida in _ejemplos()]


def build_interpretation_messages(consulta: str) -> list[dict[str, str]]:
    mensajes = [{"role": "system", "content": SYSTEM_PROMPT}]
    for texto, salida in _ejemplos():
        mensajes.append({"role": "user", "content": texto})
        mensajes.append({"role": "assistant", "content": json.dumps(salida, ensure_ascii=False)})
    mensajes.append({"role": "user", "content": consulta})
    return mensajes
