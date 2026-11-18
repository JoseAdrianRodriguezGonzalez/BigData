from unittest.mock import patch, MagicMock
from types import SimpleNamespace
import pytest
from pipeline.ml02 import main


class TestMain:

    def _mock_args(self, **kwargs):
        defaults = {
            "dataset": "all",
            "batch_size": 32,
            "device": None,
            "limit": None,
            "max_batches": None,
            "no_resume": False,
            "output_dir": None,
        }
        defaults.update(kwargs)
        return SimpleNamespace(**defaults)

    @patch("pipeline.ml02.parse_arguments")
    def test_main_batch_size_invalid(self, mock_parse):
        """--batch-size <= 0 lanza ValueError."""

        mock_parse.return_value = self._mock_args(batch_size=0)

        with pytest.raises(ValueError, match="--batch-size debe ser mayor que cero"):
            main()

    @patch("pipeline.ml02.parse_arguments")
    def test_main_limit_invalid(self, mock_parse):
        """--limit <= 0 lanza ValueError."""

        mock_parse.return_value = self._mock_args(limit=0)

        with pytest.raises(ValueError, match="--limit debe ser mayor que cero"):
            main()

    @patch("pipeline.ml02.parse_arguments")
    def test_main_max_batches_invalid(self, mock_parse):
        """--max-batches <= 0 lanza ValueError."""

        mock_parse.return_value = self._mock_args(max_batches=0)

        with pytest.raises(ValueError, match="--max-batches debe ser mayor que cero"):
            main()

    @patch("pipeline.ml02.parse_arguments")
    def test_main_output_dir_all(self, mock_parse):
        """--output-dir con --dataset all lanza ValueError."""

        from pathlib import Path
        mock_parse.return_value = self._mock_args(
            dataset="all", output_dir=Path("/tmp/out")
        )

        with pytest.raises(ValueError, match="--output-dir requiere seleccionar un único conjunto"):
            main()

    @patch("pipeline.ml02.parse_arguments")
    @patch("pipeline.ml02.load_ml02_model")
    @patch("pipeline.ml02.process_dataset")
    def test_main_single_dataset(
        self, mock_process, mock_load_model, mock_parse, capsys
    ):
        """Flujo con un solo dataset y mock."""

        mock_parse.return_value = self._mock_args(dataset="documents")
        mock_load_model.return_value = (MagicMock(), {"dimension": 384})
        mock_process.return_value = True

        main()

        mock_process.assert_called_once()
        assert mock_process.call_args.kwargs["dataset_name"] == "documents"

        captured = capsys.readouterr()
        assert "ML-02 FINALIZADO" in captured.out

    @patch("pipeline.ml02.parse_arguments")
    @patch("pipeline.ml02.load_ml02_model")
    @patch("pipeline.ml02.process_dataset")
    def test_main_all_datasets(
        self, mock_process, mock_load_model, mock_parse, capsys
    ):
        """Flujo con todos los datasets y mock."""

        mock_parse.return_value = self._mock_args(dataset="all")
        mock_load_model.return_value = (MagicMock(), {"dimension": 384})
        mock_process.return_value = True

        main()

        # 4 datasets: documents, destinations, features, evidence
        assert mock_process.call_count == 4

        captured = capsys.readouterr()
        assert "ML-02 FINALIZADO" in captured.out

    @patch("pipeline.ml02.parse_arguments")
    @patch("pipeline.ml02.load_ml02_model")
    @patch("pipeline.ml02.process_dataset")
    def test_main_paused_on_max_batches(
        self, mock_process, mock_load_model, mock_parse, capsys
    ):
        """ML-02 se pausa cuando process_dataset retorna False."""

        mock_parse.return_value = self._mock_args(dataset="documents")
        mock_load_model.return_value = (MagicMock(), {"dimension": 384})
        mock_process.return_value = False

        main()

        captured = capsys.readouterr()
        assert "ML-02 PAUSADO" in captured.out
