import csv
from pathlib import Path
from pipeline.ml03 import build_evaluation_row, build_summary, save_metrics_csv


class TestBuildEvaluationRow:

    def _make_response(self):
        return {
            "retrieval": {
                "mode": "per_destination",
                "timing_ms": {
                    "total": 150.5,
                    "encoding": 30.2,
                    "destination_ranking": 50.1,
                    "per_destination_retrieval": 70.2,
                },
            },
            "results": {"destinations": []},
        }

    def _make_validation(self):
        return {
            "n_destinations": 5,
            "n_features": 10,
            "n_evidence": 15,
            "valid": True,
            "invalid_associations": 0,
        }

    def test_build_evaluation_row(self):
        """Extrae métricas de una consulta."""

        response = self._make_response()
        validation = self._make_validation()

        row = build_evaluation_row("Consulta prueba", response, validation)

        assert row["query"] == "Consulta prueba"
        assert row["mode"] == "per_destination"
        assert row["total_ms"] == 150.5
        assert row["encoding_ms"] == 30.2
        assert row["destination_ranking_ms"] == 50.1
        assert row["per_destination_retrieval_ms"] == 70.2
        assert row["n_destinations"] == 5
        assert row["n_features"] == 10
        assert row["n_evidence"] == 15
        assert row["valid"] is True
        assert row["invalid_associations"] == 0

    def test_build_evaluation_row_missing_timing(self):
        """Sin timing, los valores son 0.0."""

        response = {"retrieval": {}}
        validation = self._make_validation()

        row = build_evaluation_row("Sin timing", response, validation)

        assert row["total_ms"] == 0.0
        assert row["encoding_ms"] == 0.0


class TestBuildSummary:

    def _make_row(self, total_ms=100.0, valid=True, **kwargs):
        row = {
            "total_ms": total_ms,
            "valid": valid,
            "n_destinations": 5,
            "n_features": 10,
            "n_evidence": 15,
            "invalid_associations": 0,
        }
        row.update(kwargs)
        return row

    def test_build_summary_empty(self):
        """Sin filas, retorna ceros."""

        result = build_summary([])

        assert result["n_queries"] == 0
        assert result["mean_total_ms"] == 0.0
        assert result["total_destinations"] == 0

    def test_build_summary_single_row(self):
        """Una fila válida."""

        rows = [self._make_row(total_ms=100.0)]

        result = build_summary(rows)

        assert result["n_queries"] == 1
        assert result["valid_queries"] == 1
        assert result["invalid_queries"] == 0
        assert result["mean_total_ms"] == 100.0
        assert result["median_total_ms"] == 100.0
        assert result["min_total_ms"] == 100.0
        assert result["max_total_ms"] == 100.0
        assert result["total_destinations"] == 5
        assert result["total_features"] == 10
        assert result["total_evidence"] == 15

    def test_build_summary_multiple_rows(self):
        """Múltiples filas con tiempos distintos."""

        rows = [
            self._make_row(total_ms=100.0, valid=True),
            self._make_row(total_ms=200.0, valid=True),
            self._make_row(total_ms=150.0, valid=False, invalid_associations=2),
        ]

        result = build_summary(rows)

        assert result["n_queries"] == 3
        assert result["valid_queries"] == 2
        assert result["invalid_queries"] == 1
        assert result["mean_total_ms"] == round((100 + 200 + 150) / 3, 3)
        assert result["median_total_ms"] == 150.0
        assert result["min_total_ms"] == 100.0
        assert result["max_total_ms"] == 200.0
        assert result["invalid_associations"] == 2

    def test_build_summary_aggregates_counts(self):
        """Los conteos se suman correctamente."""

        rows = [
            self._make_row(n_destinations=3, n_features=6, n_evidence=9),
            self._make_row(n_destinations=2, n_features=4, n_evidence=3),
        ]

        result = build_summary(rows)

        assert result["total_destinations"] == 5
        assert result["total_features"] == 10
        assert result["total_evidence"] == 12


class TestSaveMetricsCsv:

    def _make_rows(self):
        return [
            {"query": "q1", "total_ms": 100.0, "valid": True},
            {"query": "q2", "total_ms": 200.0, "valid": False},
        ]

    def test_save_metrics_csv_creates_file(self, tmp_path):
        """Guarda las métricas por consulta en CSV."""

        path = tmp_path / "metrics.csv"
        rows = self._make_rows()

        save_metrics_csv(path, rows)

        assert path.exists()
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            written_rows = list(reader)

        assert len(written_rows) == 2
        assert written_rows[0]["query"] == "q1"

    def test_save_metrics_csv_empty_rows(self, tmp_path):
        """Sin filas, no escribe nada."""

        path = tmp_path / "empty.csv"
        save_metrics_csv(path, [])

        assert not path.exists()

    def test_save_metrics_csv_creates_parent_dirs(self, tmp_path):
        """Crea los directorios padres si no existen."""

        path = tmp_path / "sub" / "metrics.csv"
        rows = self._make_rows()

        save_metrics_csv(path, rows)

        assert path.exists()
