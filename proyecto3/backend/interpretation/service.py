"""Invocación local, auditoría por intento y errores controlados (#174–#177)."""
from copy import deepcopy
import json
import time
import urllib.error
import urllib.request

from backend.interpretation.normalizer import PreferenceNormalizer
from backend.interpretation.prompts import (
    build_clause_graph_messages,
    build_generic_graph_messages,
    build_generic_graph_parse_repair_messages,
    build_generic_graph_repair_messages,
    build_generic_intent_messages,
    build_generic_intent_repair_messages,
    build_graph_messages,
    build_graph_repair_messages,
    build_minimal_messages,
    build_scoped_graph_messages,
)
from backend.interpretation.query_graph import GRAPH_SCHEMA, validate_graph
from backend.interpretation.clause_graph import CLAUSE_GRAPH_SCHEMA, validate_clause_graph
from backend.interpretation.scoped_graph import SCOPED_GRAPH_SCHEMA, validate_scoped_graph
from backend.interpretation.minimal import MINIMAL_SCHEMA, validate_minimal
from backend.interpretation.generic_graph import (
    GENERIC_GRAPH_SCHEMA,
    canonicalize_generic_graph_literals,
    validate_generic_graph,
)
from backend.interpretation.generic_intent import GENERIC_INTENT_SCHEMA, materialize_generic_intent


class InferenceFailure(Exception):
    def __init__(self, message, record, *, retryable=True):
        super().__init__(message)
        self.record = record
        self.retryable = retryable


class OllamaClient:
    def __init__(self, url="http://localhost:11434/api/chat", model="qwen3-travel-style-Q4_K_M.gguf:latest",
                 timeout=120, max_tokens=1536, think=None):
        if timeout <= 0 or max_tokens < 1:
            raise ValueError("timeout y max_tokens deben ser positivos")
        if think is not None and type(think) is not bool:
            raise ValueError("think debe ser booleano o None")
        self.url, self.model, self.timeout, self.max_tokens = url, model, timeout, max_tokens
        self.think = think

    def generate(self, messages, schema):
        if self.think is False:
            # Qwen3 reconoce este sufijo además del parámetro de la API.
            messages = [dict(message) for message in messages]
            messages[0]["content"] += "\n/no_think"
        request = {"model": self.model, "messages": messages, "format": schema,
                    "stream": False, "keep_alive": "15m",
                    "options": {"temperature": 0.0, "num_ctx": 8192, "num_predict": self.max_tokens}}
        if self.think is not None:
            request["think"] = self.think
        record = {"request": request, "raw_body": ""}
        start = time.monotonic()
        try:
            req = urllib.request.Request(self.url, data=json.dumps(request).encode(),
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=self.timeout) as response:
                record["raw_body"] = response.read().decode("utf-8")
            return record
        except urllib.error.HTTPError as exc:
            record["http_status"] = exc.code
            record["raw_body"] = exc.read().decode("utf-8", errors="replace")
            raise InferenceFailure(f"HTTP {exc.code}", record, retryable=exc.code >= 500 or exc.code == 429) from exc
        except (OSError, UnicodeError) as exc:
            raise InferenceFailure(str(exc), record) from exc
        finally:
            record["elapsed_seconds"] = time.monotonic() - start


class InterpretationService:
    def __init__(self, client=None, normalizer=None, max_attempts=2, graph_version="v1"):
        if type(max_attempts) is not int or max_attempts not in (1, 2):
            raise ValueError("Se permite un intento y, como máximo, un reintento")
        if graph_version not in {"v0", "v1", "v1.1", "v2", "v3", "v3-minimal"}:
            raise ValueError("graph_version debe ser v0, v1, v1.1, v2, v3 o v3-minimal")
        self.client = client or OllamaClient()
        self.normalizer = normalizer or PreferenceNormalizer()
        self.max_attempts = max_attempts
        self.graph_version = graph_version

    def interpret(self, query, *, record_attempt=None):
        if not isinstance(query, str) or not query.strip():
            return {"status": "invalid", "contract": None, "attempts": [], "errors": [
                {"dimension": "input", "message": "Consulta vacía o no textual"}]}
        attempts = []
        repair = None
        for index in range(1, self.max_attempts + 1):
            retryable, graph, normalized, intent, errors = True, None, None, None, []
            try:
                repairing = self.graph_version in {"v1", "v3", "v3-minimal"} and repair is not None
                attempt_type = "repair" if repairing else "initial"
                if repairing:
                    if self.graph_version == "v3-minimal":
                        messages = build_generic_intent_repair_messages(query, repair["candidate"], repair["errors"])
                    elif self.graph_version == "v3":
                        messages = (build_generic_graph_parse_repair_messages(query, repair["content"])
                                    if repair["kind"] == "parse"
                                    else build_generic_graph_repair_messages(query, repair["graph"], repair["errors"]))
                    else:
                        messages = build_graph_repair_messages(query, repair["graph"], repair["errors"])
                elif self.graph_version == "v3-minimal":
                    messages = build_generic_intent_messages(query)
                elif self.graph_version == "v3":
                    messages = build_generic_graph_messages(query)
                elif self.graph_version == "v2":
                    messages = build_clause_graph_messages(query)
                elif self.graph_version == "v1.1":
                    messages = build_scoped_graph_messages(query)
                elif self.graph_version == "v0":
                    messages = build_minimal_messages(query)
                else:
                    messages = build_graph_messages(query)
                if self.graph_version == "v3-minimal":
                    schema = GENERIC_INTENT_SCHEMA
                elif self.graph_version == "v3":
                    schema = GENERIC_GRAPH_SCHEMA
                elif self.graph_version == "v2":
                    schema = CLAUSE_GRAPH_SCHEMA
                elif self.graph_version == "v1.1":
                    schema = SCOPED_GRAPH_SCHEMA
                elif self.graph_version == "v0":
                    schema = MINIMAL_SCHEMA
                else:
                    schema = GRAPH_SCHEMA
                attempt = self.client.generate(messages, schema)
                try:
                    response = json.loads(attempt["raw_body"])
                except (ValueError, TypeError):
                    errors = [{"dimension": "protocol", "message": "Respuesta HTTP no es JSON"}]
                else:
                    attempt["response"] = response
                    message = response.get("message") if isinstance(response, dict) else None
                    content = message.get("content") if isinstance(message, dict) else None
                    if (not isinstance(content, str) or not content.strip()) and isinstance(message, dict):
                        thinking = message.get("thinking")
                        if isinstance(thinking, str) and thinking.strip():
                            content = thinking
                            attempt["content_source"] = "thinking"
                    if not isinstance(content, str):
                        errors = [{"dimension": "protocol", "message": "Falta message.content textual"}]
                    elif not content.strip():
                        errors = [{"dimension": "empty", "message": "Respuesta del modelo vacía"}]
                    elif response.get("done_reason") == "length":
                        errors = [{"dimension": "truncation", "message": "Respuesta truncada"}]
                    else:
                        try:
                            data = json.loads(content)
                        except ValueError:
                            errors = [{"dimension": "parse", "message": "Contenido no es JSON válido"}]
                            if self.graph_version == "v3-minimal":
                                repair = {"index": index, "kind": "intent", "candidate": content,
                                          "errors": errors}
                            elif self.graph_version == "v3":
                                repair = {"index": index, "kind": "parse", "content": content,
                                          "errors": errors}
                        else:
                            if self.graph_version == "v3-minimal":
                                intent = data
                                graph, errors = materialize_generic_intent(intent, query)
                            else:
                                graph = data
                                if self.graph_version == "v3":
                                    graph = canonicalize_generic_graph_literals(graph, query)
                            if not errors:
                                checked = validate_generic_graph(graph, query) if self.graph_version in {"v3", "v3-minimal"} else (validate_clause_graph(graph, query) if self.graph_version == "v2" else (validate_scoped_graph(graph, query) if self.graph_version == "v1.1" else (validate_minimal(graph, query) if self.graph_version == "v0" else validate_graph(graph, query))))
                                errors = checked["errors"]
                            if not errors:
                                try:
                                    normalized = self.normalizer.normalize_generic_graph(query, graph) if self.graph_version in {"v3", "v3-minimal"} else (self.normalizer.normalize_clause_graph(query, graph) if self.graph_version == "v2" else (self.normalizer.normalize_scoped_graph(query, graph) if self.graph_version == "v1.1" else (self.normalizer.normalize_minimal(query, graph) if self.graph_version == "v0" else self.normalizer.normalize(query, graph))))
                                except (OSError, ValueError) as exc:
                                    errors = [{"dimension": "normalization", "message": str(exc)}]
                                    retryable = False
                                if normalized is not None and normalized["status"] == "invalid":
                                    errors = [{"dimension": "contract", "message": str(normalized["errors"])}]
                                    retryable = False
            except InferenceFailure as exc:
                attempt, retryable = exc.record, exc.retryable
                errors = [{"dimension": "transport", "message": str(exc)}]
            attempt.update(index=index, attempt_type=attempt_type, graph=graph, errors=errors, normalized=normalized)
            if intent is not None:
                attempt["intent"] = intent
            if attempt["attempt_type"] == "repair":
                attempt["repair_of"] = repair["index"]
            # El callback debe persistir antes de reintentar. Un error al persistir
            # se propaga: no se continúa fingiendo haber auditado la respuesta.
            if record_attempt:
                record_attempt(deepcopy(attempt))
            attempts.append(attempt)
            if not errors:
                return {**normalized, "attempts": attempts, "graph": graph}
            if not retryable:
                break
            if self.graph_version == "v3-minimal" and intent is not None:
                repair = {"index": index, "kind": "intent", "candidate": intent, "errors": errors}
            elif self.graph_version in {"v1", "v3"} and isinstance(graph, dict):
                repair = {"index": index, "kind": "graph", "graph": graph, "errors": errors}
        return {"status": "invalid", "contract": None, "graph": None, "attempts": attempts,
                "errors": attempts[-1]["errors"], "warnings": ["No se obtuvo interpretación válida; no se entregan preferencias puntuables"]}
