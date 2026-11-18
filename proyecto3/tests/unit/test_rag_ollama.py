import json
import urllib.error

import pytest

from backend.rag.explanation import EXPLANATION_SCHEMA
from backend.rag.ollama import OllamaExplanationClient, OllamaRequestError


class _Response:
    def __init__(self, payload):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def read(self):
        return json.dumps(self.payload).encode("utf-8")


def test_client_sends_explanation_profile_and_cleans_special_tokens():
    captured = {}

    def opener(request, timeout):
        captured["payload"] = json.loads(request.data.decode("utf-8"))
        captured["timeout"] = timeout
        return _Response({"message": {"content": "<|im_end|>{\"ok\":true}"}})

    result = OllamaExplanationClient(opener=opener).complete(
        [{"role": "user", "content": "contexto"}], EXPLANATION_SCHEMA
    )

    assert result == '{"ok":true}'
    assert captured["payload"]["format"] == EXPLANATION_SCHEMA
    assert captured["payload"]["options"] == {
        "num_ctx": 8192, "temperature": 0.2, "num_predict": 512,
    }
    assert captured["payload"]["keep_alive"] == "15m"
    assert captured["timeout"] == 120


def test_client_marks_server_errors_retryable_and_client_errors_final():
    def failure(code):
        def opener(*_):
            raise urllib.error.HTTPError("http://test", code, "error", {}, None)
        return opener

    with pytest.raises(OllamaRequestError) as server:
        OllamaExplanationClient(opener=failure(503)).complete([], EXPLANATION_SCHEMA)
    with pytest.raises(OllamaRequestError) as client:
        OllamaExplanationClient(opener=failure(400)).complete([], EXPLANATION_SCHEMA)

    assert server.value.retryable is True
    assert client.value.retryable is False


def test_client_rejects_missing_content():
    with pytest.raises(OllamaRequestError, match="message.content"):
        OllamaExplanationClient(opener=lambda *_: _Response({})).complete([], EXPLANATION_SCHEMA)


def test_client_uses_thinking_when_qwen3_leaves_content_empty():
    result = OllamaExplanationClient(opener=lambda *_: _Response({
        "message": {"content": "", "thinking": "{\"ok\":true}"}
    })).complete([], EXPLANATION_SCHEMA)
    assert result == '{"ok":true}'
