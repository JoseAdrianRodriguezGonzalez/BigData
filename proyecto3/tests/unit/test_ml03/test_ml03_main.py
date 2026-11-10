from unittest.mock import patch, MagicMock
from types import SimpleNamespace
import pytest
from pipeline.ml03 import main


class TestMain:

    def _mock_args(self, **kwargs):
        defaults = {
            "mode": "per_destination",
            "device": None,
            "k_destinations": 5,
            "k_features": 3,
            "k_evidence": 3,
            "queries": None,
            "output_dir": MagicMock(),
        }
        defaults.update(kwargs)
        return SimpleNamespace(**defaults)

    @patch("pipeline.ml03.run_ml03")
    @patch("pipeline.ml03.validate_arguments")
    @patch("pipeline.ml03.parse_arguments")
    def test_main_completed(self, mock_parse, mock_validate, mock_run, capsys):
        """Punto de entrada con resultado completado."""

        mock_parse.return_value = self._mock_args()
        mock_run.return_value = True

        result = main()

        assert result is True
        mock_parse.assert_called_once()
        mock_validate.assert_called_once()
        mock_run.assert_called_once()

        captured = capsys.readouterr()
        assert "Tiempo total de ML-03" in captured.out

    @patch("pipeline.ml03.run_ml03")
    @patch("pipeline.ml03.validate_arguments")
    @patch("pipeline.ml03.parse_arguments")
    def test_main_validation_error(self, mock_parse, mock_validate, mock_run, capsys):
        """Punto de entrada con errores de validación."""

        mock_parse.return_value = self._mock_args()
        mock_run.return_value = False

        result = main()

        assert result is False

        captured = capsys.readouterr()
        assert "Tiempo total de ML-03" in captured.out

    @patch("pipeline.ml03.run_ml03")
    @patch("pipeline.ml03.validate_arguments")
    @patch("pipeline.ml03.parse_arguments")
    def test_main_passes_args_to_run(self, mock_parse, mock_validate, mock_run):
        """Los argumentos se pasan correctamente a run_ml03."""

        args = self._mock_args(mode="global", k_destinations=10)
        mock_parse.return_value = args
        mock_run.return_value = True

        main()

        mock_run.assert_called_once_with(args)
