from pathlib import Path
import pipeline.embeddings.model_selection
from pipeline.ml01 import validate_candidates
import pytest


def test_validate_candidates():
    assert validate_candidates(pipeline.embeddings.model_selection.CANDIDATES_PATH) is True


def test_validate_candidates_missing_file():
    """Cuando el CSV no existe, retorna False."""
    path = Path("/home/angel/lo/que/sea")
    assert validate_candidates(path) is False

def test_validate_candidates_missing_column(tmp_path):
    """Cuando falta la columna relevance, lanza ValueError."""

    csv_file = tmp_path / "candidates.csv"
    csv_file.write_text("query_id,doc_id,score\nq1,d1,0.95\n")

    with pytest.raises(ValueError, match="columna obligatoria 'relevance'"):
        validate_candidates(csv_file)


def test_validate_candidates_partial_labels(tmp_path, capsys):
    """Cuando hay etiquetas vacías o NaN, retorna False."""

    csv_file = tmp_path / "candidates.csv"
    csv_file.write_text(
        "query_id,doc_id,relevance\n"
        "q1,d1,1\n"
        "q1,d2,2\n"
        "q2,d3,\n"
        "q2,d4,0\n"
        "q3,d5,NaN\n"
    )

    result = validate_candidates(csv_file)

    assert result is False

    captured = capsys.readouterr()
    assert "REVISIÓN MANUAL INCOMPLETA" in captured.out
    assert "Faltan 2 etiquetas" in captured.out

