

import pytest

from backend.rag.evidence import (
    EvidenceCatalog,
    EvidenceContractError,
)


def make_evidence(
    source_id="ml_001",
    doc_id="doc_001",
    destination_id="dest_001",
    feature_id="feat_001",
    score=0.95,
):
    return {
        "id": source_id,
        "entity_type": "review",
        "content": "La playa tiene agua cristalina.",
        "score": score,
        "metadata": {
            "doc_id": doc_id,
            "destination_id": destination_id,
            "feature_id": feature_id,
        },
    }


def test_resolve_by_ml_id():
    catalog = EvidenceCatalog([make_evidence()])

    result = catalog.resolve("ml_001")

    assert result is not None
    assert result.source_id == "ml_001"


def test_resolve_by_rec_reference():
    catalog = EvidenceCatalog([make_evidence()])

    result = catalog.resolve(
        "doc_001",
        destination_id="dest_001",
        feature_id="feat_001",
    )

    assert result is not None
    assert result.source_id == "ml_001"


def test_resolve_respects_destination_and_feature():
    catalog = EvidenceCatalog([make_evidence()])

    result = catalog.resolve(
        "doc_001",
        destination_id="dest_999",
        feature_id="feat_001",
    )

    assert result is None


@pytest.mark.parametrize("score", [float("nan"), float("inf"), float("-inf"), True])
def test_rejects_invalid_scores(score):
    with pytest.raises(EvidenceContractError):
        EvidenceCatalog([make_evidence(score=score)])


def test_rejects_conflicting_duplicate_ids():
    first = make_evidence()
    second = make_evidence()
    second["content"] = "Contenido diferente."

    with pytest.raises(EvidenceContractError):
        EvidenceCatalog([first, second])
