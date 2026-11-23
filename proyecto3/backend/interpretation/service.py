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
    build_v3_claim_messages,
    build_v3_relation_messages,
    build_v3_claim_repair_messages,
    build_v3_relation_repair_messages,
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
from backend.interpretation.generic_intent import (
    CLAIMS_SCHEMA, RELATIONS_SCHEMA,
    materialize_v3_claims, materialize_v3_relations, materialize_v3_graph,
)


class InferenceFailure(Exception):
    def __init__(self, message, record, *, retryable=True):
        super().__init__(message)
        self.record = record
        self.retryable = retryable


class OllamaClient:
    def __init__(self, url="http://localhost:11434/api/chat", model="qwen2.5:1.5b",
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
        if self.graph_version == "v3-minimal":
            return self._interpret_v3_minimal(query, record_attempt=record_attempt)
        return self._interpret_single_task(query, record_attempt=record_attempt)

    def _interpret_single_task(self, query, *, record_attempt=None):
        attempts = []
        repair = None
        for index in range(1, self.max_attempts + 1):
            retryable, graph, normalized, intent, errors = True, None, None, None, []
            try:
                repairing = self.graph_version in {"v1", "v3"} and repair is not None
                attempt_type = "repair" if repairing else "initial"
                if repairing:
                    if self.graph_version == "v3":
                        messages = (build_generic_graph_parse_repair_messages(query, repair["content"])
                                    if repair["kind"] == "parse"
                                    else build_generic_graph_repair_messages(query, repair["graph"], repair["errors"]))
                    else:
                        messages = build_graph_repair_messages(query, repair["graph"], repair["errors"])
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
                if self.graph_version == "v3":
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
                
                print("\n" + "=" * 70)
                print(f"CONSULTA: {query}")
                print(f"MODELO: {self.client.model}")
                print(f"VERSIÓN DEL GRAFO: {self.graph_version}")
                print(f"INTENTO: {index} ({attempt_type})")
                print("=" * 70)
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
                            if self.graph_version == "v3":
                                repair = {"index": index, "kind": "parse", "content": content,
                                          "errors": errors}
                        else:
                            graph = data
                            if self.graph_version == "v3":
                                graph = canonicalize_generic_graph_literals(graph, query)
                            checked = validate_generic_graph(graph, query) if self.graph_version == "v3" else (
                                validate_clause_graph(graph, query) if self.graph_version == "v2" else (
                                    validate_scoped_graph(graph, query) if self.graph_version == "v1.1" else (
                                        validate_minimal(graph, query) if self.graph_version == "v0" else validate_graph(graph, query))))
                            errors = checked["errors"]
                            if not errors:
                                try:
                                    normalized = self.normalizer.normalize_generic_graph(query, graph) if self.graph_version == "v3" else (
                                        self.normalizer.normalize_clause_graph(query, graph) if self.graph_version == "v2" else (
                                            self.normalizer.normalize_scoped_graph(query, graph) if self.graph_version == "v1.1" else (
                                                self.normalizer.normalize_minimal(query, graph) if self.graph_version == "v0" else self.normalizer.normalize(query, graph))))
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
            if record_attempt:
                record_attempt(deepcopy(attempt))
            attempts.append(attempt)
            if not errors:
                return {**normalized, "attempts": attempts, "graph": graph}
            if not retryable:
                break
            if self.graph_version in {"v1", "v3"} and isinstance(graph, dict):
                repair = {"index": index, "kind": "graph", "graph": graph, "errors": errors}
        return {"status": "invalid", "contract": None, "graph": None, "attempts": attempts,
                "errors": attempts[-1]["errors"], "warnings": ["No se obtuvo interpretación válida; no se entregan preferencias puntuables"]}

    

    def _interpret_v3_minimal(self, query, *, record_attempt=None):
        """Flujo V3 de dos tareas: claims/signals y relations,
        con materialización determinista en Python.
        """
        attempts = []

        def record(attempt):
            attempts.append(attempt)
            if record_attempt:
                record_attempt(deepcopy(attempt))

        # --- Tarea A: claims y signals ---
        claim_attempt = None
        claim_data = None
        claim_graph = None
        claim_nodes = None
        repair_claim = None

        for index in range(1, self.max_attempts + 1):
            repairing = claim_attempt is not None
            attempt_type = "claims_repair" if repairing else "claims_initial"

            if repairing:
                messages = build_v3_claim_repair_messages(
                    query,
                    repair_claim["candidate"],
                    repair_claim["errors"],
                )
            else:
                messages = build_v3_claim_messages(query)

            attempt = self.client.generate(messages, CLAIMS_SCHEMA)

            # Parsear la respuesta HTTP de Ollama.
            try:
                response = json.loads(attempt["raw_body"])

            except (ValueError, TypeError, KeyError):
                errors = [
                    {
                        "dimension": "parse",
                        "message": "La respuesta HTTP no contiene JSON válido",
                    }
                ]

                raw_body = attempt.get("raw_body", "")

                attempt.update(
                    index=index,
                    attempt_type=attempt_type,
                    graph=None,
                    errors=errors,
                    normalized=None,
                    intent=None,
                )

                record(attempt)

                repair_claim = {
                    "index": index,
                    "candidate": raw_body,
                    "errors": errors,
                }

                claim_attempt = attempt
                continue

            attempt["response"] = response

            # Extraer exclusivamente message.content.
            message = (
                response.get("message")
                if isinstance(response, dict)
                else None
            )

            content = (
                message.get("content")
                if isinstance(message, dict)
                else None
            )

            # Validar el contenido generado.
            if not isinstance(content, str):
                errors = [
                    {
                        "dimension": "protocol",
                        "message": "Falta message.content textual",
                    }
                ]

                candidate = response

            elif not content.strip():
                errors = [
                    {
                        "dimension": "empty",
                        "message": "Respuesta del modelo vacía",
                    }
                ]

                candidate = response

            else:
                # Parsear el JSON generado por el modelo.
                try:
                    data = json.loads(content)

                except ValueError:
                    errors = [
                        {
                            "dimension": "parse",
                            "message": "Contenido de message.content no es JSON válido",
                        }
                    ]

                    attempt.update(
                        index=index,
                        attempt_type=attempt_type,
                        graph=None,
                        errors=errors,
                        normalized=None,
                        intent=None,
                    )

                    record(attempt)

                    repair_claim = {
                        "index": index,
                        "candidate": content,
                        "errors": errors,
                    }

                    claim_attempt = attempt
                    continue

                # Materializar claims y signals.
                claim_data = data

                if not isinstance(data, dict):
                    errors = [
                        {
                            "dimension": "protocol",
                            "message": "La respuesta debe ser un objeto JSON",
                        }
                    ]

                    claim_graph = None
                    claim_nodes = None

                else:
                    claim_graph, claim_nodes = materialize_v3_claims(
                        data.get("claims", []),
                        data.get("signals", []),
                        query,
                    )

                    errors = (
                        []
                        if claim_graph is not None
                        else claim_nodes
                    )

                if not errors:
                    attempt.update(
                        index=index,
                        attempt_type=attempt_type,
                        graph=claim_graph,
                        errors=[],
                        normalized=None,
                        intent=data,
                    )

                    record(attempt)
                    claim_attempt = attempt
                    break

                attempt.update(
                    index=index,
                    attempt_type=attempt_type,
                    graph=claim_graph,
                    errors=errors,
                    normalized=None,
                    intent=data,
                )

                record(attempt)

                repair_claim = {
                    "index": index,
                    "candidate": data,
                    "errors": errors,
                }

                claim_attempt = attempt

        if claim_graph is None:
            return {
                "status": "invalid",
                "contract": None,
                "graph": None,
                "attempts": attempts,
                "errors": attempts[-1]["errors"],
                "warnings": [
                    "No se obtuvieron claims válidos; "
                    "no se entregan preferencias puntuables"
                ],
            }

        # --- Tarea B: relations ---
        relation_attempt = None
        relation_data = None
        final_graph = None
        repair_rel = None

        for index in range(1, self.max_attempts + 1):
            repairing = relation_attempt is not None
            attempt_type = "relations_repair" if repairing else "relations_initial"

            if repairing:
                messages = build_v3_relation_repair_messages(
                    query,
                    repair_rel["candidate"],
                    repair_rel["errors"],
                )
            else:
                messages = build_v3_relation_messages(
                    query,
                    claim_data.get("claims", []) if claim_data else [],
                )

            attempt = self.client.generate(messages, RELATIONS_SCHEMA)

            # Parsear la respuesta HTTP de Ollama.
            try:
                response = json.loads(attempt["raw_body"])

            except (ValueError, TypeError, KeyError):
                errors = [
                    {
                        "dimension": "parse",
                        "message": "La respuesta HTTP no contiene JSON válido",
                    }
                ]

                raw_body = attempt.get("raw_body", "")

                attempt.update(
                    index=index,
                    attempt_type=attempt_type,
                    graph=claim_graph,
                    errors=errors,
                    normalized=None,
                    intent=None,
                )

                record(attempt)

                repair_rel = {
                    "index": index,
                    "candidate": raw_body,
                    "errors": errors,
                }

                relation_attempt = attempt
                continue

            attempt["response"] = response

            # Extraer exclusivamente message.content.
            message = (
                response.get("message")
                if isinstance(response, dict)
                else None
            )

            content = (
                message.get("content")
                if isinstance(message, dict)
                else None
            )

            # Validar el contenido generado.
            if not isinstance(content, str):
                errors = [
                    {
                        "dimension": "protocol",
                        "message": "Falta message.content textual",
                    }
                ]

                candidate = response

            elif not content.strip():
                errors = [
                    {
                        "dimension": "empty",
                        "message": "Respuesta del modelo vacía",
                    }
                ]

                candidate = response

            else:
                # Parsear el JSON generado por el modelo.
                try:
                    data = json.loads(content)

                except ValueError:
                    errors = [
                        {
                            "dimension": "parse",
                            "message": "Contenido de message.content no es JSON válido",
                        }
                    ]

                    attempt.update(
                        index=index,
                        attempt_type=attempt_type,
                        graph=claim_graph,
                        errors=errors,
                        normalized=None,
                        intent=None,
                    )

                    record(attempt)

                    repair_rel = {
                        "index": index,
                        "candidate": content,
                        "errors": errors,
                    }

                    relation_attempt = attempt
                    continue

                # Materializar relaciones.
                relation_data = data

                if not isinstance(data, dict):
                    errors = [
                        {
                            "dimension": "protocol",
                            "message": "La respuesta debe ser un objeto JSON",
                        }
                    ]

                    final_graph = None

                else:
                    final_graph, rel_errors = materialize_v3_relations(
                        claim_graph,
                        data.get("relations", []),
                        query,
                        claim_nodes,
                    )

                    errors = rel_errors

                if not errors:
                    attempt.update(
                        index=index,
                        attempt_type=attempt_type,
                        graph=final_graph,
                        errors=[],
                        normalized=None,
                        intent=data,
                    )

                    record(attempt)
                    relation_attempt = attempt
                    break

                attempt.update(
                    index=index,
                    attempt_type=attempt_type,
                    graph=final_graph,
                    errors=errors,
                    normalized=None,
                    intent=data,
                )

                record(attempt)

                repair_rel = {
                    "index": index,
                    "candidate": data,
                    "errors": errors,
                }

                relation_attempt = attempt

        if final_graph is None:
            return {
                "status": "invalid",
                "contract": None,
                "graph": claim_graph,
                "attempts": attempts,
                "errors": attempts[-1]["errors"],
                "warnings": [
                    "No se obtuvieron relaciones válidas; "
                    "no se entregan preferencias puntuables"
                ],
            }

        # --- Validación V3 canónica ---
        checked = validate_generic_graph(final_graph, query)
        errors = checked["errors"]
        normalized = None

        if not errors:
            try:
                normalized = self.normalizer.normalize_generic_graph(
                    query,
                    final_graph,
                )

            except (OSError, ValueError) as exc:
                errors = [
                    {
                        "dimension": "normalization",
                        "message": str(exc),
                    }
                ]

            if normalized is not None and normalized["status"] == "invalid":
                errors = [
                    {
                        "dimension": "contract",
                        "message": str(normalized["errors"]),
                    }
                ]

        if errors:
            attempt = {
                "index": len(attempts) + 1,
                "attempt_type": "validation",
                "graph": final_graph,
                "errors": errors,
                "normalized": normalized,
                "intent": relation_data,
            }

            record(attempt)

            return {
                "status": "invalid",
                "contract": None,
                "graph": final_graph,
                "attempts": attempts,
                "errors": errors,
                "warnings": [
                    "No se obtuvo interpretación válida; "
                    "no se entregan preferencias puntuables"
                ],
            }

        return {
            **normalized,
            "attempts": attempts,
            "graph": final_graph,
        }

