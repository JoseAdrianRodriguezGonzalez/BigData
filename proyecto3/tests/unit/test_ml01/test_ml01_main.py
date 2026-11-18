from unittest.mock import patch
from pipeline.ml01 import main


@patch("pipeline.ml01.run_ml01_experiments")
def test_main_completed(mock_run, capsys):
    """Punto de entrada con resultado completado."""

    mock_run.return_value = True

    result = main()

    assert result is True
    mock_run.assert_called_once()

    captured = capsys.readouterr()
    assert "ML-01 finalizado correctamente" in captured.out
    assert "Tiempo total de ML-01" in captured.out


@patch("pipeline.ml01.run_ml01_experiments")
def test_main_pending(mock_run, capsys):
    """Punto de entrada con resultado pendiente de revisión manual."""

    mock_run.return_value = False

    result = main()

    assert result is False
    mock_run.assert_called_once()

    captured = capsys.readouterr()
    assert "ML-01 quedó pendiente de revisión manual" in captured.out
    assert "Tiempo total de ML-01" in captured.out
