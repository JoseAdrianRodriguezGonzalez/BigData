from pathlib import Path
from unittest.mock import MagicMock
from pipeline.ml02 import get_output_directory


class TestGetOutputDirectory:

    def _make_args(self, output_dir=None):
        args = MagicMock()
        args.output_dir = output_dir
        return args

    def test_get_output_directory_custom(self):
        """Con args.output_dir definido usa esa ruta."""

        args = self._make_args(output_dir=Path("/tmp/custom"))
        result = get_output_directory("documents", args, is_test=False)

        assert result == Path("/tmp/custom/documents")

    def test_get_output_directory_test(self):
        """Con is_test=True usa TEST_OUTPUT_DIR."""

        args = self._make_args(output_dir=None)
        result = get_output_directory("documents", args, is_test=True)

        assert result.name == "documents"
        assert "ml02_tests" in str(result)

    def test_get_output_directory_production(self):
        """Con is_test=False y sin output_dir usa EMBEDDINGS_DIR."""

        args = self._make_args(output_dir=None)
        result = get_output_directory("documents", args, is_test=False)

        assert result.name == "documents"
        assert "embeddings" in str(result)

    def test_get_output_directory_different_datasets(self):
        """Diferentes datasets producen subdirectorios distintos."""

        args = self._make_args(output_dir=None)

        for ds in ["documents", "destinations", "features", "evidence"]:
            result = get_output_directory(ds, args, is_test=False)
            assert result.name == ds
