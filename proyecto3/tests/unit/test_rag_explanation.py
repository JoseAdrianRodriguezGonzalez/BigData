import json
from pathlib import Path

import pytest

from backend.rag.explanation import (
    EXPLANATION_SCHEMA,
    ExplanationContractError,
    ExplanationGenerator,
    parse_and_validate_explanation,
)


FIXTURE = Path(__file__).parents[1] / "fixtures" / "rag02_context_cases.json"


def _destination():
    return json.loads(FIXTURE.read_text(encoding="utf-8"))["destinations"][0]


def _output(**overrides):
    output = {
        "destination_id": "dest_001",
        "ranking": "top",
        "status": "grounded",
        "explanation": "El destino aparece en Top por la evidencia de playa tranquila.",
        "claims": [{
            "text": "La evidencia menciona una playa tranquila.",
            "preference_id": "p1",
            "evidence_ids": ["ev_playa"],
            "status": "supported",
        }],
    }
    output.update(overrides)
    return output


class _Client:
    def __init__(self, content):
        self.content = content
        self.calls = []

    def complete(self, messages, schema):
        self.calls.append((messages, schema))
        return self.content


def test_generator_returns_only_validated_traceable_explanation():
    client = _Client(json.dumps(_output()))

    result = ExplanationGenerator(client).generate(_destination(), "Quiero playa tranquila")

    assert result == _output()
    assert client.calls[0][1] == EXPLANATION_SCHEMA


@pytest.mark.parametrize("overrides, message", [
    ({"destination_id": "dest_other"}, "cambió destination_id"),
    ({"ranking": "bottom"}, "cambió ranking"),
    ({"claims": [{"text": "x", "preference_id": "p1", "evidence_ids": ["fake"], "status": "supported"}]}, "fuera del contexto"),
    ({"claims": [{"text": "x", "preference_id": "p1", "evidence_ids": [], "status": "supported"}]}, "debe citar evidencia"),
    ({"claims": [{"text": "x", "preference_id": "p1", "evidence_ids": ["ev_playa"], "status": "insufficient_evidence"}]}, "no puede citar"),
])
def test_validator_rejects_untraceable_or_changed_output(overrides, message):
    with pytest.raises(ExplanationContractError, match=message):
        parse_and_validate_explanation(json.dumps(_output(**overrides)), _destination())


def test_validator_rejects_invalid_json_and_unexpected_fields():
    with pytest.raises(ExplanationContractError, match="JSON válido"):
        parse_and_validate_explanation("no es json", _destination())
    with pytest.raises(ExplanationContractError, match="extras"):
        parse_and_validate_explanation(
            json.dumps(_output(extra="inventado")), _destination()
        )
