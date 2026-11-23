

import pytest

from backend.rag.budget import (
    ContextBudget,
    ContextBudgetError,
    ContextLimiter,
    estimate_tokens,
)


@pytest.fixture
def budget():
    return ContextBudget(
        model_context_tokens=8192,
        prompt_tokens=1000,
        completion_tokens=512,
    )


@pytest.fixture
def context():
    return {
        "status": "ready",
        "destinations": [
            {
                "destination_id": "dest_001",
                "town_name": "Playa Azul",
                "ranking": "top",
                "rank": 1,
                "rec_scores": {
                    "compatibility": 0.9,
                    "incompatibility": 0.1,
                    "coverage": 0.8,
                },
                "preferences": [
                    {
                        "preference_id": "pref_001",
                        "original_text": "Playa con agua cristalina",
                        "polarity": "positive",
                        "rec_status": "satisfied",
                        "evidence_ids": ["ev_001", "ev_002"],
                    },
                    {
                        "preference_id": "pref_002",
                        "original_text": "Clima cálido",
                        "polarity": "positive",
                        "rec_status": "satisfied",
                        "evidence_ids": ["ev_003"],
                    },
                ],
                "evidences": [
                    {
                        "source_id": "ev_001",
                        "text": "Agua cristalina.",
                        "preference_ids": ["pref_001"],
                        "assertions": ["affirmed"],
                    },
                    {
                        "source_id": "ev_002",
                        "text": "El agua es transparente.",
                        "preference_ids": ["pref_001"],
                        "assertions": ["affirmed"],
                    },
                    {
                        "source_id": "ev_003",
                        "text": "Temperatura cálida durante el verano.",
                        "preference_ids": ["pref_002"],
                        "assertions": ["affirmed"],
                    },
                ],
            }
        ],
    }


def test_estimate_tokens():
    assert estimate_tokens("") == 0
    assert estimate_tokens("1234") == 1
    assert estimate_tokens("12345") == 2


def test_budget_reserves_prompt_and_completion():
    budget = ContextBudget(8192, 1000, 512)

    assert budget.available_context_tokens == 6680


@pytest.mark.parametrize(
    "values",
    [
        (0, 0, 0),
        (8192, -1, 512),
        (8192, 1000, 8192),
        (True, 1000, 512),
    ],
)
def test_rejects_invalid_budget(values):
    with pytest.raises(ContextBudgetError):
        ContextBudget(*values)


def test_preserves_required_evidence(context, budget):
    result = ContextLimiter().apply(context, budget)
    destination = result["destinations"][0]

    assert "ev_001" in destination["included_evidence_ids"]
    assert "ev_003" in destination["included_evidence_ids"]


def test_does_not_modify_original_context(context, budget):
    original = {
        "status": context["status"],
        "destinations": [
            dict(context["destinations"][0])
        ],
    }

    ContextLimiter().apply(context, budget)

    assert "context_text" not in context["destinations"][0]
    assert "included_evidence_ids" not in context["destinations"][0]


def test_rejects_missing_evidence_reference(context, budget):
    context["destinations"][0]["preferences"][0]["evidence_ids"] = [
        "ev_missing"
    ]

    with pytest.raises(ContextBudgetError):
        ContextLimiter().apply(context, budget)


def test_rejects_duplicate_evidence_ids(context, budget):
    context["destinations"][0]["evidences"].append(
        dict(context["destinations"][0]["evidences"][0])
    )

    with pytest.raises(ContextBudgetError):
        ContextLimiter().apply(context, budget)


def test_rejects_invalid_evidence_text(context, budget):
    context["destinations"][0]["evidences"][0]["text"] = ""

    with pytest.raises(ContextBudgetError):
        ContextLimiter().apply(context, budget)




from backend.rag.budget import (
    ContextBudget,
    ContextBudgetError,
    ContextLimiter,
    estimate_tokens,
    _render_prefix,
    _render_evidence,
)


def test_rejects_when_required_evidence_does_not_fit(context):
    destination = context["destinations"][0]

    # Calculamos el espacio exacto del contexto base.
    prefix_tokens = estimate_tokens(_render_prefix(destination))

    # Primera evidencia obligatoria.
    required_id = destination["preferences"][0]["evidence_ids"][0]
    evidence = next(
        item for item in destination["evidences"]
        if item["source_id"] == required_id
    )
    evidence_tokens = estimate_tokens(_render_evidence(evidence))

    # El contexto base cabe, pero la primera evidencia esencial no.
    available_tokens = prefix_tokens + evidence_tokens - 1

    assert available_tokens >= prefix_tokens

    budget = ContextBudget(
        model_context_tokens=available_tokens,
        prompt_tokens=0,
        completion_tokens=0,
    )

    with pytest.raises(ContextBudgetError):
        ContextLimiter().apply(context, budget)

def test_non_ready_context_is_preserved(budget):
    context = {
        "status": "insufficient_evidence",
        "destinations": [],
    }

    result = ContextLimiter().apply(context, budget)

    assert result == context


def test_optional_evidence_is_omitted_when_budget_is_limited(context):
    destination = context["destinations"][0]

    # Se conserva una evidencia por preferencia, pero no la segunda
    # evidencia opcional de pref_001.
    destination["preferences"][0]["evidence_ids"] = ["ev_001", "ev_002"]

    full_budget = ContextBudget(8192, 1000, 512)
    full_result = ContextLimiter().apply(context, full_budget)
    full_destination = full_result["destinations"][0]

    optional_line = (
        "[ev_002] pref_001; affirmed; El agua es transparente."
    )
    optional_tokens = estimate_tokens(optional_line)

    current_tokens = full_destination["budget"]["estimated_context_tokens"]

    # Ajustamos el límite para que no quepa la evidencia opcional.
    limited_budget = ContextBudget(
        model_context_tokens=current_tokens + 1000 + 512 - optional_tokens,
        prompt_tokens=1000,
        completion_tokens=512,
    )

    result = ContextLimiter().apply(context, limited_budget)
    limited_destination = result["destinations"][0]

    assert "ev_001" in limited_destination["included_evidence_ids"]
    assert "ev_003" in limited_destination["included_evidence_ids"]
    assert "ev_002" in [
        item["source_id"]
        for item in limited_destination["omitted_evidence"]
    ]
