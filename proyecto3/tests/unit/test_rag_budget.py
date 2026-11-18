import copy

import pytest

from backend.rag.budget import ContextBudget, ContextBudgetError, ContextLimiter, estimate_tokens


def _context():
    return {
        "status": "ready",
        "destinations": [{
            "destination_id": "dest_001",
            "town_name": "Ejemplo",
            "ranking": "top",
            "rank": 1,
            "rec_scores": {"compatibility": 0.8, "incompatibility": None, "coverage": 1.0},
            "preferences": [
                {"preference_id": "p1", "original_text": "playa", "polarity": "positive",
                 "rec_status": "compatible_evidence", "evidence_ids": ["ev-1"]},
                {"preference_id": "p2", "original_text": "tranquilidad", "polarity": "positive",
                 "rec_status": "compatible_evidence", "evidence_ids": ["ev-2"]},
            ],
            "evidences": [
                {"source_id": "ev-1", "text": "Playa limpia y accesible.",
                 "preference_ids": ["p1"], "assertions": ["affirmed"]},
                {"source_id": "ev-2", "text": "El ambiente es tranquilo durante la semana.",
                 "preference_ids": ["p2"], "assertions": ["affirmed"]},
                {"source_id": "ev-extra", "text": "Texto adicional " * 40,
                 "preference_ids": ["p1"], "assertions": ["affirmed"]},
            ],
        }],
    }


def test_limiter_preserves_one_source_per_preference_and_marks_extra_as_omitted():
    context = _context()
    original = copy.deepcopy(context)
    limited = ContextLimiter().apply(context, ContextBudget(220, 60, 60))
    destination = limited["destinations"][0]

    assert destination["included_evidence_ids"] == ["ev-1", "ev-2"]
    assert destination["omitted_evidence"] == [{"source_id": "ev-extra", "reason": "context_budget"}]
    assert destination["budget"]["estimated_context_tokens"] <= 100
    assert context == original


def test_limiter_fails_instead_of_hiding_evidence_required_for_a_preference():
    with pytest.raises(ContextBudgetError, match="evidencia esencial"):
        ContextLimiter().apply(_context(), ContextBudget(150, 60, 60))


def test_budget_rejects_window_without_space_for_context():
    with pytest.raises(ContextBudgetError, match="no deja espacio"):
        ContextBudget(100, 70, 30)


def test_token_estimate_is_deterministic_and_conservative_for_nonempty_text():
    assert estimate_tokens("") == 0
    assert estimate_tokens("abcdef") == 2
