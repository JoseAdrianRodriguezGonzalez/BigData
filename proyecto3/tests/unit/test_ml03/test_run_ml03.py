from pathlib import Path
from unittest.mock import patch, MagicMock, PropertyMock
from types import SimpleNamespace
import pytest
from pipeline.ml03 import run_ml03


class TestRunMl03:

    def _make_args(self, **kwargs):
        defaults = {
            "mode": "per_destination",
            "device": None,
            "k_destinations": 5,
            "k_features": 3,
            "k_evidence": 3,
            "queries": ["Consulta de prueba"],
            "output_dir": Path("/tmp/test_ml03_output"),
        }
        defaults.update(kwargs)
        return SimpleNamespace(**defaults)

    def _make_mock_retriever(self):
        """Crea un mock de SemanticRetriever."""
        retriever = MagicMock()
        retriever.encoder.config = {
            "model_name": "test_model",
            "metric": "cosine",
        }
        retriever.encoder.dimension = 384
        retriever.encoder.device = "cpu"
        retriever.search.return_value = {
            "retrieval": {
                "mode": "per_destination",
                "timing_ms": {
                    "total": 100.0,
                    "encoding": 20.0,
                    "destination_ranking": 40.0,
                    "per_destination_retrieval": 40.0,
                },
            },
            "results": {
                "destinations": [
                    {
                        "destination": {"metadata": {"destination_id": "d1"}},
                        "features": [
                            {
                                "entity_type": "feature",
                                "metadata": {"destination_id": "d1", "feature_id": "f1"},
                                "evidence": [
                                    {
                                        "entity_type": "evidence",
                                        "metadata": {"destination_id": "d1", "feature_id": "f1"},
                                    },
                                ],
                            },
                        ],
                    },
                ],
            },
        }
        return retriever

    @patch("pipeline.ml03.SemanticRetriever")
    def test_run_ml03_success(self, mock_retriever_class, tmp_path, capsys):
        """Flujo completo exitoso retorna True."""

        retriever_mock = self._make_mock_retriever()
        mock_retriever_class.from_artifacts.return_value = retriever_mock

        args = self._make_args(output_dir=tmp_path)

        result = run_ml03(args)

        assert result is True
        mock_retriever_class.from_artifacts.assert_called_once()
        retriever_mock.search.assert_called_once()

        captured = capsys.readouterr()
        assert "ML-03 FINALIZADO CORRECTAMENTE" in captured.out

    @patch("pipeline.ml03.SemanticRetriever")
    def test_run_ml03_multiple_queries(self, mock_retriever_class, tmp_path):
        """Múltiples consultas se ejecutan todas."""

        retriever_mock = self._make_mock_retriever()
        mock_retriever_class.from_artifacts.return_value = retriever_mock

        args = self._make_args(
            queries=["Primera", "Segunda", "Tercera"],
            output_dir=tmp_path,
        )

        run_ml03(args)

        assert retriever_mock.search.call_count == 3

    @patch("pipeline.ml03.SemanticRetriever")
    def test_run_ml03_validation_error(self, mock_retriever_class, tmp_path, capsys):
        """Cuando la validación falla, retorna False."""

        retriever_mock = self._make_mock_retriever()
        retriever_mock.search.return_value = {
            "retrieval": {
                "mode": "per_destination",
                "timing_ms": {"total": 50.0, "encoding": 10.0, "destination_ranking": 20.0, "per_destination_retrieval": 20.0},
            },
            "results": {
                "destinations": [
                    {
                        "destination": {"metadata": {"destination_id": "d1"}},
                        "features": [
                            {
                                "entity_type": "feature",
                                "metadata": {"destination_id": "d_wrong", "feature_id": "f1"},
                                "evidence": [],
                            },
                        ],
                    },
                ],
            },
        }
        mock_retriever_class.from_artifacts.return_value = retriever_mock

        args = self._make_args(output_dir=tmp_path)

        result = run_ml03(args)

        assert result is False

        captured = capsys.readouterr()
        assert "ML-03 FINALIZADO CON ERRORES DE VALIDACIÓN" in captured.out

    @patch("pipeline.ml03.SemanticRetriever")
    def test_run_ml03_saves_files(self, mock_retriever_class, tmp_path):
        """Guarda los archivos JSON y CSV de resultados."""

        retriever_mock = self._make_mock_retriever()
        mock_retriever_class.from_artifacts.return_value = retriever_mock

        args = self._make_args(output_dir=tmp_path)

        run_ml03(args)

        assert (tmp_path / "retrieval_results.json").exists()
        assert (tmp_path / "evaluation_summary.json").exists()
        assert (tmp_path / "evaluation_metrics.csv").exists()

    @patch("pipeline.ml03.SemanticRetriever")
    def test_run_ml03_global_mode(self, mock_retriever_class, tmp_path):
        """Modo global funciona correctamente."""

        retriever_mock = self._make_mock_retriever()
        retriever_mock.search.return_value = {
            "retrieval": {
                "mode": "global",
                "timing_ms": {"total": 80.0, "encoding": 15.0, "destination_ranking": 30.0, "per_destination_retrieval": 35.0},
            },
            "results": {
                "destinations": [],
                "features": [{"entity_type": "feature"}],
                "evidence": [{"entity_type": "evidence"}],
            },
        }
        mock_retriever_class.from_artifacts.return_value = retriever_mock

        args = self._make_args(mode="global", output_dir=tmp_path)

        result = run_ml03(args)

        assert result is True
