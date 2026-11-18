from unittest.mock import patch, MagicMock
from pipeline.ml02 import build_test_metadata, build_dataset_metadata
from pipeline.embeddings.text_builder import EmbeddingInput


class TestBuildTestMetadata:

    def _make_data(self, count=3):
        return EmbeddingInput(
            ids=[f"id{i}" for i in range(count)],
            texts=[f"text{i}" for i in range(count)],
            metadata=[{"idx": i} for i in range(count)],
        )

    def _make_config(self):
        return {
            "model_name": "test_model",
            "model_id": "test/id",
            "dimension": 384,
            "normalized": True,
            "metric": "cosine",
        }

    def test_build_test_metadata(self):
        """Estructura y contenido de metadatos de prueba."""

        data = self._make_data(5)
        config = self._make_config()

        result = build_test_metadata(config, data, "documents")

        assert result["model_name"] == "test_model"
        assert result["model_id"] == "test/id"
        assert result["dim"] == 384
        assert result["normalized"] is True
        assert result["metric"] == "cosine"
        assert result["dataset_name"] == "documents"
        assert result["n_vectors"] == 5
        assert result["test_run"] is True
        assert result["standin"] is False
        assert "input_hash" in result
        assert "created_at" in result
        assert "prueba" in result["notes"].lower()


class TestBuildDatasetMetadata:

    def _make_data(self, count=3):
        return EmbeddingInput(
            ids=[f"id{i}" for i in range(count)],
            texts=[f"text{i}" for i in range(count)],
            metadata=[{"idx": i} for i in range(count)],
        )

    def _make_config(self):
        return {
            "model_name": "test_model",
            "model_id": "test/id",
            "dimension": 384,
            "normalized": True,
            "metric": "cosine",
        }

    def test_build_dataset_metadata_test(self):
        """Selección con is_test=True usa build_test_metadata."""

        data = self._make_data()
        config = self._make_config()

        result = build_dataset_metadata("documents", config, data, is_test=True)

        assert result["test_run"] is True

    def test_build_dataset_metadata_documents(self):
        """Selección para documents con is_test=False."""

        data = self._make_data()
        config = self._make_config()

        with patch(
            "pipeline.ml02.build_document_metadata"
        ) as mock_doc_meta:
            mock_doc_meta.return_value = {"source": "document_metadata"}

            result = build_dataset_metadata(
                "documents", config, data, is_test=False
            )

            mock_doc_meta.assert_called_once_with(config, data)
            assert result == {"source": "document_metadata"}

    def test_build_dataset_metadata_destinations(self):
        """Selección para destinations con is_test=False."""

        data = self._make_data()
        config = self._make_config()

        with patch(
            "pipeline.ml02.build_destination_metadata"
        ) as mock_dest_meta:
            mock_dest_meta.return_value = {"source": "destination_metadata"}

            result = build_dataset_metadata(
                "destinations", config, data, is_test=False
            )

            mock_dest_meta.assert_called_once_with(config, data)
            assert result == {"source": "destination_metadata"}

    def test_build_dataset_metadata_fallback(self):
        """Fallback para features/evidence con is_test=False."""

        data = self._make_data()
        config = self._make_config()

        result = build_dataset_metadata("features", config, data, is_test=False)

        # Fallback usa build_test_metadata pero sobrescribe test_run y notes
        assert result["test_run"] is False
        assert "features" in result["notes"]
