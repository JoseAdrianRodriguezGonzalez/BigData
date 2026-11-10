from unittest.mock import patch, MagicMock
from pipeline.ml03 import execute_step


def test_execute_step(capsys):
    """Verifica que ejecuta la función y mide el tiempo."""

    called = MagicMock()

    def sample_function():
        called()

    execute_step("Paso de prueba", sample_function)

    captured = capsys.readouterr()
    assert "Paso de prueba" in captured.out
    assert "Etapa completada en" in captured.out
    called.assert_called_once()


@patch("pipeline.ml03.time")
def test_execute_step_records_elapsed(mock_time, capsys):
    """Verifica que la duración se calcula correctamente."""

    mock_time.perf_counter.side_effect = [100.0, 105.5]

    def sample_function():
        pass

    result, elapsed = execute_step("Paso cronometrado", sample_function)

    captured = capsys.readouterr()
    assert "5.50 segundos" in captured.out
    assert elapsed == 5.5


@patch("pipeline.ml03.time")
def test_execute_step_returns_result(mock_time):
    """Verifica que retorna el resultado de la función."""

    mock_time.perf_counter.side_effect = [0.0, 1.0]

    def sample_function():
        return "resultado"

    result, _ = execute_step("Paso", sample_function)

    assert result == "resultado"
