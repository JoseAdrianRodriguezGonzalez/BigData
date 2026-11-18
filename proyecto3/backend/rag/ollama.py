"""Cliente mínimo de Ollama para generación de explicaciones RAG."""

from __future__ import annotations

import json
import re
from typing import Any, Callable
import urllib.error
import urllib.request


class OllamaRequestError(RuntimeError):
    """Error de transporte o protocolo al invocar el modelo local."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code

    @property
    def retryable(self) -> bool:
        return self.status_code is None or self.status_code == 429 or self.status_code >= 500


class OllamaExplanationClient:
    """Envía una explicación estructurada al perfil local de Ollama."""

    def __init__(
        self,
        url: str = "http://localhost:11434/api/chat",
        model: str = "qwen2.5:1.5b",
        timeout_seconds: float = 120,
        opener: Callable[[urllib.request.Request, float], Any] | None = None,
    ) -> None:
        self.url = url
        self.model = model
        self.timeout_seconds = timeout_seconds
        self._opener = opener or _open_url

    def complete(self, messages: list[dict[str, str]], schema: dict[str, Any]) -> str:
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "format": schema,
            "keep_alive": "15m",
            "options": {
                "num_ctx": 8192,
                "temperature": 0.2,
                "num_predict": 512,
            },
        }
        request = urllib.request.Request(
            self.url,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        try:
            with self._opener(request, self.timeout_seconds) as response:
                response_payload = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as error:
            raise OllamaRequestError(
                f"Ollama respondió HTTP {error.code}.", status_code=error.code
            ) from error
        except (urllib.error.URLError, TimeoutError, OSError) as error:
            raise OllamaRequestError(f"No se pudo conectar con Ollama: {error}") from error
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise OllamaRequestError("Ollama devolvió una respuesta HTTP no JSON.") from error

        try:
            message = response_payload["message"]
            content = message["content"]
        except (KeyError, TypeError) as error:
            raise OllamaRequestError("Ollama no devolvió message.content.") from error
        if (not isinstance(content, str) or not content.strip()) and isinstance(message, dict):
            thinking = message.get("thinking")
            if isinstance(thinking, str) and thinking.strip():
                content = thinking
        if not isinstance(content, str) or not content.strip():
            raise OllamaRequestError("Ollama devolvió una explicación vacía.")
        return _strip_special_tokens(content).strip()


def _strip_special_tokens(content: str) -> str:
    """Elimina marcadores residuales de plantillas de modelos antes de parsear JSON."""
    return re.sub(r"<\|[^|>]+\|>", "", content)


def _open_url(request: urllib.request.Request, timeout: float) -> Any:
    return urllib.request.urlopen(request, timeout=timeout)
