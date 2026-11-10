from pathlib import Path
from unittest.mock import patch, MagicMock
import pytest

from pipeline.ml01 import run_ml01_experiments
import pipeline.embeddings.model_selection as model_selection


class TestRunMl01Experiments:

    @patch("pipeline.ml01.validate_candidates")
    @patch("pipeline.ml01.execute_step")
    def test_run_ml01_experiments_completed(
        self, mock_execute_step, mock_validate, capsys
    ):
        """Flujo completo con candidatos ya etiquetados retorna True."""

        mock_validate.return_value = True

        result = run_ml01_experiments()

        assert result is True

        # Se llamaron las 5 etapas: prepare_corpus, model_comparison,
        # relevance_evaluation, model_selection
        assert mock_execute_step.call_count == 4
        mock_validate.assert_called_once()

        captured = capsys.readouterr()
        assert "FLUJO EXPERIMENTAL ML-01 COMPLETADO" in captured.out

    @patch("pipeline.ml01.validate_candidates")
    @patch("pipeline.ml01.execute_step")
    def test_run_ml01_experiments_pending_validation(
        self, mock_execute_step, mock_validate, capsys
    ):
        """Se detiene por validación pendiente retorna False."""

        mock_validate.return_value = False

        result = run_ml01_experiments()

        assert result is False

        # Solo llega hasta validate_candidates, no ejecuta
        # relevance_evaluation ni model_selection
        assert mock_execute_step.call_count == 2

    @patch("pipeline.ml01.generate_relevance_candidates")
    @patch("pipeline.ml01.execute_step")
    def test_run_ml01_experiments_new_csv_pending(
        self, mock_execute_step, mock_generate, capsys
    ):
        """CSV nuevo generado, se detiene para revisión manual."""

        # Simular que el CSV no existe antes de generar
        with patch.object(Path, "is_file") as mock_is_file:
            # Primera llamada: CSV no existe (generar)
            # Segunda llamada: CSV sí existe después de generar
            mock_is_file.side_effect = [False, True]

            # validate_candidates retorna False (etiquetas incompletas)
            with patch("pipeline.ml01.validate_candidates") as mock_validate:
                mock_validate.return_value = False

                result = run_ml01_experiments()

                assert result is False
                mock_generate.main.assert_called_once()

                captured = capsys.readouterr()
                assert "REVISIÓN MANUAL PENDIENTE" in captured.out

    @patch("pipeline.ml01.generate_relevance_candidates")
    @patch("pipeline.ml01.execute_step")
    def test_run_ml01_experiments_missing_csv_after_generation(
        self, mock_execute_step, mock_generate
    ):
        """La generación no produce el CSV, lanza FileNotFoundError."""

        with patch.object(Path, "is_file", return_value=False):
            with pytest.raises(FileNotFoundError, match="no se encontró el archivo"):
                run_ml01_experiments()
