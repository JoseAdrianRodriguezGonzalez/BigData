from pathlib import Path
from unittest.mock import patch, MagicMock
import numpy as np
import pytest
from pipeline.ml02 import process_dataset
from pipeline.embeddings.text_builder import EmbeddingInput
from pipeline.embeddings.batch_generator import EmbeddingBatch


class TestProcessDataset:

    def _make_args(self, **kwargs):
        from types import SimpleNamespace
        defaults = {
            "limit": None,
            "batch_size": 32,
            "max_batches": None,
            "no_resume": False,
            "output_dir": None,
        }
        defaults.update(kwargs)
        return SimpleNamespace(**defaults)

    def _make_config(self):
        return {
            "model_name": "test_model",
            "model_id": "test/id",
            "dimension": 4,
            "normalized": True,
            "metric": "cosine",
            "document_prefix": "",
        }

    def _make_data(self, count=4):
        return EmbeddingInput(
            ids=[f"id{i}" for i in range(count)],
            texts=[f"text{i}" for i in range(count)],
            metadata=[{"idx": i} for i in range(count)],
        )

    def _make_mock_model(self, dim=4):
        model = MagicMock()

        def encode(texts, **kwargs):
            return np.ones((len(texts), dim), dtype=np.float32)

        model.encode = encode
        return model

    @patch("pipeline.ml02.build_dataset_inputs")
    @patch("pipeline.ml02.EmbeddingStore")
    @patch("pipeline.ml02.generate_embedding_batches")
    def test_process_dataset(
        self, mock_gen_batches, mock_store_cls, mock_build_inputs, tmp_path, capsys
    ):
        """Generación completa con mock del modelo."""

        data = self._make_data(4)
        config = self._make_config()
        args = self._make_args(output_dir=tmp_path)
        model = self._make_mock_model(4)

        mock_build_inputs.return_value = data

        # Mock del generator
        batch = EmbeddingBatch(
            ids=["id0", "id1", "id2", "id3"],
            texts=["text0", "text1", "text2", "text3"],
            metadata=[{"idx": i} for i in range(4)],
            vectors=np.ones((4, 4), dtype=np.float32),
        )
        mock_gen_batches.return_value = iter([batch])

        # Mock del store
        mock_store = MagicMock()
        mock_store.open.return_value = 0
        mock_store_cls.return_value = mock_store

        with patch("pipeline.ml02.build_dataset_metadata") as mock_meta:
            mock_meta.return_value = {"test": True}
            # Evitar la verificación de contrato para documents
            with patch(
                "pipeline.embeddings.check_embeddings.check_embeddings_contract",
                return_value=True
            ):
                result = process_dataset("documents", model, config, args)

        assert result is True
        mock_store.write_batch.assert_called_once()
        mock_store.finalize.assert_called_once()

    @patch("pipeline.ml02.build_dataset_inputs")
    def test_process_dataset_empty(self, mock_build_inputs):
        """Dataset sin registros lanza ValueError."""

        mock_build_inputs.return_value = EmbeddingInput(
            ids=[], texts=[], metadata=[]
        )

        config = self._make_config()
        args = self._make_args()
        model = self._make_mock_model()

        with pytest.raises(ValueError, match="No hay registros válidos"):
            process_dataset("documents", model, config, args)

    @patch("pipeline.ml02.build_dataset_inputs")
    @patch("pipeline.ml02.EmbeddingStore")
    @patch("pipeline.ml02.generate_embedding_batches")
    def test_process_dataset_max_batches(
        self, mock_gen_batches, mock_store_cls, mock_build_inputs, tmp_path
    ):
        """Pausa con --max-batches retorna False."""

        data = self._make_data(100)
        config = self._make_config()
        args = self._make_args(max_batches=2, output_dir=tmp_path)
        model = self._make_mock_model(4)

        mock_build_inputs.return_value = data

        # Generar 3 batches
        batches = []
        for i in range(3):
            batch = EmbeddingBatch(
                ids=[f"id{j}" for j in range(i * 10, (i + 1) * 10)],
                texts=[f"text{j}" for j in range(i * 10, (i + 1) * 10)],
                metadata=[{"idx": j} for j in range(i * 10, (i + 1) * 10)],
                vectors=np.ones((10, 4), dtype=np.float32),
            )
            batches.append(batch)

        mock_gen_batches.return_value = iter(batches)

        mock_store = MagicMock()
        mock_store.open.return_value = 0
        mock_store_cls.return_value = mock_store

        with patch("pipeline.ml02.build_dataset_metadata"):
            result = process_dataset("documents", model, config, args)

        assert result is False
        # Se procesaron solo 2 batches antes de pausar
        assert mock_store.write_batch.call_count == 2

    @patch("pipeline.ml02.build_dataset_inputs")
    @patch("pipeline.ml02.EmbeddingStore")
    def test_process_dataset_already_done(
        self, mock_store_cls, mock_build_inputs, tmp_path, capsys
    ):
        """Conjunto ya procesado, sin generar lotes."""

        data = self._make_data(4)
        config = self._make_config()
        args = self._make_args(output_dir=tmp_path)
        model = self._make_mock_model(4)

        mock_build_inputs.return_value = data

        mock_store = MagicMock()
        # start_index == len(data.ids) significa que ya está completo
        mock_store.open.return_value = len(data.ids)
        mock_store_cls.return_value = mock_store

        with patch("pipeline.ml02.build_dataset_metadata") as mock_meta:
            mock_meta.return_value = {"test": True}
            # Evitar la verificación de contrato para documents
            with patch(
                "pipeline.embeddings.check_embeddings.check_embeddings_contract",
                return_value=True
            ):
                result = process_dataset("documents", model, config, args)

        assert result is True

        captured = capsys.readouterr()
        assert "completamente procesado" in captured.out
