import pytest

from backend.rag.evidence import EvidenceCatalog, EvidenceContractError


def _item(source_id="ev-1", text="Texto fuente", **metadata):
    return {
        "id": source_id,
        "entity_type": "evidence",
        "score": 0.82,
        "content": text,
        "metadata": {"destination_id": "dest_001", **metadata},
    }


def test_catalog_resolves_existing_rec_reference_without_another_search():
    catalog = EvidenceCatalog([_item()])

    recovered = catalog.resolve({"doc_id": "ev-1"})

    assert recovered is not None
    assert recovered.text == "Texto fuente"
    assert recovered.metadata["destination_id"] == "dest_001"
    assert catalog.resolve("missing") is None


def test_catalog_reads_evidence_nested_in_ml03_per_destination_response():
    response = {
        "results": {
            "destinations": [{
                "destination": {"id": "dest_001"},
                "features": [{"evidence": [_item("ev-2", "Fragmento original", feature_id="paisaje:playa")] }],
            }],
        },
    }

    recovered = EvidenceCatalog.from_ml_response(response).resolve("ev-2")

    assert recovered is not None
    assert recovered.metadata["feature_id"] == "paisaje:playa"
    assert recovered.text == "Fragmento original"


def test_catalog_resolves_rec_doc_id_against_real_ml_compound_identifier():
    catalog = EvidenceCatalog([{
        "id": "dest_001::paisaje:playa::review_42",
        "entity_type": "evidence",
        "score": 0.9,
        "content": "Fragmento original de reseña.",
        "metadata": {
            "destination_id": "dest_001",
            "feature_id": "paisaje:playa",
            "doc_id": "review_42",
        },
    }])

    recovered = catalog.resolve("review_42", "dest_001", "paisaje:playa")

    assert recovered is not None
    assert recovered.source_id == "dest_001::paisaje:playa::review_42"
    assert catalog.resolve("review_42", "dest_002", "paisaje:playa") is None


def test_catalog_rejects_conflicting_records_for_same_source_id():
    with pytest.raises(EvidenceContractError, match="contenido incompatible"):
        EvidenceCatalog([_item(), _item(text="Otro texto")])


def test_catalog_reports_invalid_ml_response_instead_of_inventing_source_text():
    with pytest.raises(EvidenceContractError, match="texto fuente"):
        EvidenceCatalog([_item(text="")])
