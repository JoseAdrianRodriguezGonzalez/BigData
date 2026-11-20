

"""Generación de explicaciones para resultados del fallback semántico."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Any


FALLBACK_SYSTEM_PROMPT = """
Eres un asistente de recomendaciones turísticas.

Tu tarea es explicar la relación entre un destino turístico
y una consulta del usuario.

Debes utilizar exclusivamente la información proporcionada.

Reglas:
- Explica brevemente la relación del destino con la consulta.
- Fundamenta tu explicación exclusivamente en las evidencias.
- No inventes características, actividades, clima ni servicios.
- No afirmes que una característica existe si las evidencias
  no lo demuestran.
- Distingue entre información explícita y posibles coincidencias.
- Una similitud semántica no demuestra que una característica exista.
- El grupo de clasificación indica únicamente la posición relativa
  del destino dentro del catálogo evaluado.
- Una clasificación inferior no significa incompatibilidad.
- No inventes puntuaciones ni rankings.
- Si las evidencias son insuficientes, indícalo claramente.
- Responde en español.
- No añadas información externa.

Devuelve exclusivamente un objeto JSON válido con esta estructura:

{
    "destination_key": "identificador exacto",
    "explanation": "Explicación breve basada en las evidencias"
}

Copia destination_key exactamente como aparece en los datos.
Nunca utilices null como explicación.
"""


class FallbackExplanationGenerator:
    """Genera explicaciones para los destinos recuperados."""

    def __init__(
        self,
        model: str | None = None,
        host: str = "http://localhost:11434",
        timeout: int = 300,
        context_tokens: int = 6000,
    ) -> None:
        self.model = model or os.getenv("OLLAMA_MODEL")

        if not self.model:
            raise ValueError(
                "No se especificó el modelo de Ollama. "
                "Define la variable de entorno OLLAMA_MODEL."
            )

        self.host = host.rstrip("/")
        self.timeout = timeout
        self.context_tokens = context_tokens

    @staticmethod
    def _build_context(
        destinations: dict[str, list[dict[str, Any]]],
    ) -> list[dict[str, Any]]:
        """Construye el contexto que recibirá Ollama."""

        context = []

        for ranking_group in ("top", "bottom"):
            for destination in destinations.get(ranking_group, []):
                evidence = []

                for item in destination.get("evidence", []):
                    text = str(item.get("text", "")).strip()

                    if not text:
                        continue

                    evidence.append({
                        "text": text[:350],
                    })

                context.append({
                    "destination_key": destination["destination_key"],
                    "destination": (
                        f"{destination['town_name']}, "
                        f"{destination['region_name']}"
                    ),
                    "ranking_group": ranking_group,
                    "evidence": evidence,
                })

        return context

    def explain(
        self,
        query: str,
        destinations: dict[str, list[dict[str, Any]]],
    ) -> dict[str, str]:
        """Genera una explicación independiente para cada destino."""

        if not destinations:
            return {}

        context = self._build_context(destinations)

        if not context:
            return {}

        explanations = {}

        for destination in context:
            destination_key = destination["destination_key"]

            user_prompt = (
                f"Consulta del usuario:\n{query}\n\n"
                "Destino y evidencias:\n"
                f"{json.dumps(destination, ensure_ascii=False, indent=2)}\n\n"
                "Explica la relación entre este destino y la consulta "
                "utilizando exclusivamente las evidencias proporcionadas.\n"
                "Conserva exactamente destination_key.\n"
                "Devuelve únicamente el objeto JSON solicitado."
            )

            payload = {
                "model": self.model,
                "messages": [
                    {
                        "role": "system",
                        "content": FALLBACK_SYSTEM_PROMPT,
                    },
                    {
                        "role": "user",
                        "content": user_prompt,
                    },
                ],
                "stream": False,
                "format": "json",
                "options": {
                    "temperature": 0.2,
                    "num_ctx": self.context_tokens,
                },
            }

            request = urllib.request.Request(
                url=f"{self.host}/api/chat",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )

            try:
                with urllib.request.urlopen(
                    request,
                    timeout=self.timeout,
                ) as response:
                    response_data = json.loads(
                        response.read().decode("utf-8")
                    )

                content = response_data.get(
                    "message", {}
                ).get("content", "")

                if not content:
                    raise RuntimeError(
                        "Ollama devolvió una respuesta vacía."
                    )

                parsed = json.loads(content)

                if not isinstance(parsed, dict):
                    raise RuntimeError(
                        "La respuesta no es un objeto JSON."
                    )

                returned_key = parsed.get("destination_key")
                explanation = parsed.get("explanation")

                if returned_key != destination_key:
                    raise RuntimeError(
                        "La clave devuelta no coincide."
                    )

                if (
                    not isinstance(explanation, str)
                    or not explanation.strip()
                ):
                    raise RuntimeError(
                        "Ollama devolvió una explicación vacía."
                    )

                explanations[destination_key] = explanation.strip()

            except urllib.error.URLError:
                continue

            except TimeoutError:
                continue

            except (json.JSONDecodeError, RuntimeError):
                continue

        return explanations

