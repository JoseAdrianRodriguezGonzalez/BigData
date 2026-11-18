from unittest.mock import patch, MagicMock
import pandas as pd
import pytest
from pipeline.ml02 import build_dataset_inputs
from pipeline.embeddings.text_builder import EmbeddingInput


class TestBuildDatasetInputs:

    def test_build_dataset_inputs_documents(self):
        """Construcción de inputs para documents."""

        with patch(
            "pipeline.ml02.build_document_artifact"
        ) as mock_build_doc:
            expected = EmbeddingInput(
                ids=["d1", "d2"],
                texts=["texto1", "texto2"],
                metadata=[{}, {}],
            )
            mock_build_doc.return_value = expected

            result = build_dataset_inputs("documents")

            assert result == expected
            mock_build_doc.assert_called_once()

    def test_build_dataset_inputs_destinations(self):
        """Construcción para destinations."""

        mock_artifacts = MagicMock()
        mock_artifacts.destinations = pd.DataFrame({
            "destination_id": ["t1", "t2"],
            "town_id": [1, 2],
            "town_name": ["Pueblo A", "Pueblo B"],
            "region_name": ["Región 1", "Región 2"],
            "n_reviews": [100, 200],
            "profile_text": ["Perfil 1", "Perfil 2"],
        })

        with patch(
            "pipeline.ml02.load_artifacts", return_value=mock_artifacts
        ):
            result = build_dataset_inputs("destinations")

        assert isinstance(result, EmbeddingInput)
        assert len(result.ids) == 2

    def test_build_dataset_inputs_features(self):
        """Construcción para features."""

        mock_artifacts = MagicMock()
        mock_artifacts.features = pd.DataFrame({
            "destination_id": ["t1", "t1"],
            "town_id": [1, 1],
            "feature_id": ["f1", "f2"],
            "feature_category": ["gastronomía", "naturaleza"],
            "feature_value": ["Comida buena", "Playa limpia"],
            "affirmative_review_count": [10, 20],
            "negated_review_count": [1, 2],
            "ambiguous_review_count": [0, 0],
            "selected_evidence_count": [5, 5],
            "adjusted_score": [0.8, 0.9],
            "support_status": ["supported", "supported"],
        })

        with patch(
            "pipeline.ml02.load_artifacts", return_value=mock_artifacts
        ):
            result = build_dataset_inputs("features")

        assert isinstance(result, EmbeddingInput)
        assert len(result.ids) == 2

    def test_build_dataset_inputs_evidence(self):
        """Construcción para evidence."""

        mock_artifacts = MagicMock()
        mock_artifacts.evidence = pd.DataFrame({
            "destination_id": ["t1", "t1"],
            "feature_id": ["f1", "f2"],
            "doc_id": ["d1", "d2"],
            "town_id": [1, 1],
            "polarity": ["positive", "positive"],
            "assertion": ["A1", "A2"],
            "text_snippet": ["Evidencia 1", "Evidencia 2"],
            "source_language": ["es", "es"],
        })

        with patch(
            "pipeline.ml02.load_artifacts", return_value=mock_artifacts
        ):
            result = build_dataset_inputs("evidence")

        assert isinstance(result, EmbeddingInput)
        assert len(result.ids) == 2

    def test_build_dataset_inputs_unknown(self):
        """Dataset desconocido lanza ValueError."""

        with patch(
            "pipeline.ml02.load_artifacts"
        ):
            with pytest.raises(ValueError, match="Conjunto desconocido"):
                build_dataset_inputs("unknown_dataset")
