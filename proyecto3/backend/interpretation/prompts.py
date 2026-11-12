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
