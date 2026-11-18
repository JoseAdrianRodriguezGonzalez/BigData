import pytest
from pipeline.ml02 import limit_dataset
from pipeline.embeddings.text_builder import EmbeddingInput


class TestLimitDataset:

    def _make_data(self, count=10):
        return EmbeddingInput(
            ids=[f"id{i}" for i in range(count)],
            texts=[f"text{i}" for i in range(count)],
            metadata=[{"idx": i} for i in range(count)],
        )

    def test_limit_dataset(self):
        """Reducción correcta con --limit."""

        data = self._make_data(10)
        result = limit_dataset(data, 5)

        assert len(result.ids) == 5
        assert result.ids == ["id0", "id1", "id2", "id3", "id4"]
        assert result.texts == ["text0", "text1", "text2", "text3", "text4"]

    def test_limit_dataset_none(self):
        """Sin límite retorna el dato original."""

        data = self._make_data(10)
        result = limit_dataset(data, None)

        assert result is data

    def test_limit_dataset_zero(self):
        """--limit <= 0 lanza ValueError."""

        data = self._make_data(10)

        with pytest.raises(ValueError, match="--limit debe ser mayor que cero"):
            limit_dataset(data, 0)

        with pytest.raises(ValueError, match="--limit debe ser mayor que cero"):
            limit_dataset(data, -1)

    def test_limit_dataset_exceeds_length(self):
        """Límite mayor que el tamaño usa el tamaño real."""

        data = self._make_data(5)
        result = limit_dataset(data, 100)

        assert len(result.ids) == 5
