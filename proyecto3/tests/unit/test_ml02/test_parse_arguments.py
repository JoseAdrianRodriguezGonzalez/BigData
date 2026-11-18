from unittest.mock import patch
import pytest
from pipeline.ml02 import parse_arguments


class TestParseArguments:

    def test_parse_arguments_defaults(self):
        """Valores por defecto de todos los argumentos."""

        with patch("sys.argv", ["ml02"]):
            args = parse_arguments()

        assert args.dataset == "all"
        assert args.batch_size == 32
        assert args.device is None
        assert args.limit is None
        assert args.max_batches is None
        assert args.no_resume is False
        assert args.output_dir is None

    def test_parse_arguments_custom_values(self):
        """Combinaciones personalizadas de argumentos."""

        with patch(
            "sys.argv",
            [
                "ml02",
                "--dataset", "documents",
                "--batch-size", "64",
                "--device", "cuda",
                "--limit", "10",
                "--max-batches", "5",
                "--no-resume",
            ],
        ):
            args = parse_arguments()

        assert args.dataset == "documents"
        assert args.batch_size == 64
        assert args.device == "cuda"
        assert args.limit == 10
        assert args.max_batches == 5
        assert args.no_resume is True

    def test_parse_arguments_output_dir(self):
        """Argumento --output-dir con ruta personalizada."""
        from pathlib import Path

        with patch(
            "sys.argv",
            ["ml02", "--output-dir", "/tmp/test_output"],
        ):
            args = parse_arguments()

        assert args.output_dir == Path("/tmp/test_output")

    def test_parse_arguments_invalid_dataset(self):
        """Dataset inválido lanza SystemExit."""

        with patch("sys.argv", ["ml02", "--dataset", "invalid"]):
            with pytest.raises(SystemExit):
                parse_arguments()
