from unittest.mock import patch, MagicMock
from pipeline.ml01 import execute_step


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


@patch("pipeline.ml01.time")
def test_execute_step_records_elapsed(mock_time, capsys):
    """Verifica que la duración se calcula correctamente."""

    mock_time.time.side_effect = [100.0, 105.5]

    def sample_function():
        pass

    execute_step("Paso cronometrado", sample_function)

    captured = capsys.readouterr()
    assert "5.50 segundos" in captured.out
