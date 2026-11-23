from copy import deepcopy
from io import BytesIO
import json
from pathlib import Path
import urllib.error

import pytest

from backend.interpretation.prompts import build_graph_messages, graph_examples
from backend.interpretation.query_graph import validate_graph
from backend.interpretation.service import InterpretationService, OllamaClient
from experiments.llm02_graph_evaluation import materialize_clause_graph, materialize_graph, materialize_scoped_graph

FIXTURES = Path(__file__).parents[1] / "fixtures"
CASES = json.loads((FIXTURES / "llm02_graph_cases.json").read_text())["cases"]
INVALID = json.loads((FIXTURES / "llm02_invalid_outputs.json").read_text())["cases"]
CASE = CASES[0]
GRAPH = materialize_graph(CASE)


@pytest.mark.parametrize("query,graph", graph_examples())
def test_graph_prompt_examples_are_literal_and_valid(query, graph):
    assert validate_graph(graph, query)["errors"] == []


def test_graph_prompt_preserves_original_and_does_not_use_fixture_examples():
    query = "  PLAYA y cafe\u0301  "
    content = json.loads(build_graph_messages(query)[-1]["content"])
    assert content["original_query"] == query
    assert content["comparison_key"] != query
    assert not {q for q, _ in graph_examples()} & {c["query"] for c in CASES}


def response(graph=GRAPH, **extra):
    return json.dumps({"message": {"content": json.dumps(graph)}, "done_reason": "stop", **extra}).encode()


def install_transport(monkeypatch, replies):
    pending = iter(replies)
    requests = []
    def fake(request, timeout):
        requests.append(json.loads(request.data))
        reply = next(pending)
        if isinstance(reply, Exception):
            raise reply
        return BytesIO(reply)
    monkeypatch.setattr("urllib.request.urlopen", fake)
    return requests


@pytest.mark.parametrize("case", [c for c in INVALID if "body" in c or "transport" in c], ids=lambda c: c["id"])
def test_bad_model_outputs_and_transport_failures_are_recorded(case, monkeypatch):
    if "body" in case:
        body = json.dumps({"message": {"content": case["body"]}}).encode()
    elif case["transport"] == "truncated":
        body = response(done_reason="length")
    elif case["transport"] == "timeout":
        body = TimeoutError("prueba timeout")
    elif case["transport"] == "http_503":
        body = urllib.error.HTTPError("url", 503, "unavailable", {}, BytesIO(b"server failure"))
    else:
        body = b'{}'
    install_transport(monkeypatch, [body])
    saved = []
    result = InterpretationService(max_attempts=1).interpret(CASE["query"], record_attempt=saved.append)
    assert result["status"] == "invalid" and result["contract"] is None
    assert result["errors"][0]["dimension"] == case["kind"]
    assert len(saved) == 1
    if case.get("transport") == "http_503":
        assert saved[0]["raw_body"] == "server failure"


def test_retry_keeps_first_failure_and_second_success(monkeypatch):
    install_transport(monkeypatch, [b'{}', response()])
    saved = []
    result = InterpretationService().interpret(CASE["query"], record_attempt=saved.append)
    assert result["status"] == "ready"
    assert len(result["attempts"]) == len(saved) == 2
    assert saved[0]["errors"] and not saved[1]["errors"]


def test_v1_retries_with_a_repair_prompt_after_a_parseable_invalid_graph(monkeypatch):
    invalid = deepcopy(GRAPH)
    invalid["edges"] = [{"source": "missing", "target": "n0", "relation": "near", "evidence": "playa"}]
    requests = install_transport(monkeypatch, [response(invalid), response()])
    result = InterpretationService().interpret(CASE["query"])
    assert result["status"] == "ready"
    assert result["attempts"][0]["attempt_type"] == "initial"
    assert result["attempts"][1]["attempt_type"] == "repair"
    assert result["attempts"][1]["repair_of"] == 1
    repair_payload = json.loads(requests[1]["messages"][1]["content"])
    assert repair_payload["candidate_graph"] == invalid


def test_thinking_channel_is_used_when_content_is_empty(monkeypatch):
    body = json.dumps({
        "message": {"content": "", "thinking": json.dumps(GRAPH)},
        "done_reason": "stop",
    }).encode()
    install_transport(monkeypatch, [body])
    result = InterpretationService(max_attempts=1).interpret(CASE["query"])
    assert result["status"] == "ready"
    assert result["attempts"][0]["content_source"] == "thinking"


def test_v2_service_accepts_a_valid_clause_graph(monkeypatch):
    body = json.dumps({"message": {"content": json.dumps(materialize_clause_graph(CASE))},
                       "done_reason": "stop"}).encode()
    install_transport(monkeypatch, [body])
    result = InterpretationService(max_attempts=1, graph_version="v2").interpret(CASE["query"])
    assert result["status"] == "ready"
    assert result["clause_graph"] is not None


def test_v11_service_accepts_a_valid_scoped_graph(monkeypatch):
    body = json.dumps({"message": {"content": json.dumps(materialize_scoped_graph(CASE))},
                       "done_reason": "stop"}).encode()
    install_transport(monkeypatch, [body])
    result = InterpretationService(max_attempts=1, graph_version="v1.1").interpret(CASE["query"])
    assert result["status"] == "ready"
    assert result["scoped_graph"] is not None


def test_v0_service_builds_the_rec_contract_from_minimal_literals(monkeypatch):
    body = json.dumps({"message": {"content": json.dumps({"claims": [{"kind": "want", "quote": "playa"}], "signals": []})},
                       "done_reason": "stop"}).encode()
    install_transport(monkeypatch, [body])
    result = InterpretationService(max_attempts=1, graph_version="v0").interpret("Quiero playa")
    assert result["status"] == "ready"
    assert result["contract"]["preferences"][0]["attribute"] == "playa"


def test_v0_discards_an_unrecognized_signal_without_losing_a_valid_claim(monkeypatch):
    body = json.dumps({"message": {"content": json.dumps({"claims": [{"kind": "want", "quote": "playa"}], "signals": [{"kind": "flexible", "quote": "Quiero"}]})},
                       "done_reason": "stop"}).encode()
    install_transport(monkeypatch, [body])
    result = InterpretationService(max_attempts=1, graph_version="v0").interpret("Quiero playa")
    assert result["status"] == "ready"


def test_two_failures_do_not_make_up_preferences(monkeypatch):
    requests = install_transport(monkeypatch, [TimeoutError("timeout"), response(graph={})])
    result = InterpretationService().interpret(CASE["query"])
    assert len(requests) == 2 and result["status"] == "invalid"
    assert result["contract"] is None


def test_http_400_does_not_retry(monkeypatch):
    requests = install_transport(monkeypatch, [urllib.error.HTTPError("url", 400, "bad", {}, BytesIO(b"bad request"))])
    result = InterpretationService().interpret(CASE["query"])
    assert len(requests) == 1 and result["status"] == "invalid"


def test_clarification_is_not_a_transport_error_or_retry(monkeypatch):
    case = next(c for c in CASES if c["id"] == "g14")
    requests = install_transport(monkeypatch, [response(materialize_graph(case))])
    result = InterpretationService().interpret(case["query"])
    assert result["status"] == "needs_clarification" and len(requests) == 1


def test_wrong_graph_reference_is_recorded_then_retried(monkeypatch):
    graph = deepcopy(GRAPH)
    graph["edges"] = [{"source": "missing", "target": "n0", "relation": "near", "evidence": "playa"}]
    install_transport(monkeypatch, [response(graph), response()])
    result = InterpretationService().interpret(CASE["query"])
    assert result["status"] == "ready"
    assert result["attempts"][0]["errors"][0]["dimension"] == "references"


def test_audit_failure_stops_before_retry(monkeypatch):
    requests = install_transport(monkeypatch, [b'{}'])
    def fail(record):
        raise OSError("disco lleno")
    with pytest.raises(OSError, match="disco lleno"):
        InterpretationService().interpret(CASE["query"], record_attempt=fail)
    assert len(requests) == 1


def test_blank_query_does_not_call_model(monkeypatch):
    requests = install_transport(monkeypatch, [])
    assert InterpretationService().interpret("  ")["status"] == "invalid"
    assert requests == []


def test_retry_limit_and_runtime_parameters_are_explicit(monkeypatch):
    with pytest.raises(ValueError):
        InterpretationService(max_attempts=3)
    requests = install_transport(monkeypatch, [response()])
    InterpretationService(client=OllamaClient(max_tokens=1536)).interpret(CASE["query"])
    assert requests[0]["options"] == {"temperature": 0.0, "num_ctx": 8192, "num_predict": 1536}


def test_ollama_client_can_disable_thinking(monkeypatch):
    requests = install_transport(monkeypatch, [response()])
    InterpretationService(client=OllamaClient(think=False)).interpret(CASE["query"])
    assert requests[0]["think"] is False


def test_normalizer_resource_failure_is_not_repaired_by_another_llm_call(monkeypatch):
    requests = install_transport(monkeypatch, [response()])
    class MissingOntology:
        def normalize(self, query, graph):
            raise FileNotFoundError("ontología no disponible")
    result = InterpretationService(normalizer=MissingOntology()).interpret(CASE["query"])
    assert result["status"] == "invalid" and result["contract"] is None
    assert result["errors"][0]["dimension"] == "normalization"
    assert len(requests) == 1
