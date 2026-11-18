from unittest.mock import patch
from types import SimpleNamespace
import pytest
from pipeline.ml03 import parse_arguments, validate_arguments


class TestParseArguments:

    def test_parse_arguments_defaults(self):
        """Valores por defecto de todos los argumentos."""

        with patch("sys.argv", ["ml03"]):
            args = parse_arguments()

        assert args.mode == "per_destination"
        assert args.device is None
        assert args.k_destinations == 5
        assert args.k_features == 3
        assert args.k_evidence == 3
        assert args.queries is None

    def test_parse_arguments_custom_values(self):
        """Combinaciones personalizadas de argumentos."""

        with patch(
            "sys.argv",
            [
                "ml03",
                "--mode", "global",
                "--device", "cuda",
                "--k-destinations", "10",
                "--k-features", "5",
                "--k-evidence", "4",
                "--query", "Consulta de prueba",
            ],
        ):
            args = parse_arguments()

        assert args.mode == "global"
        assert args.device == "cuda"
        assert args.k_destinations == 10
        assert args.k_features == 5
        assert args.k_evidence == 4
        assert args.queries == ["Consulta de prueba"]

    def test_parse_arguments_multiple_queries(self):
        """Múltiples --query se acumulan en la lista."""

        with patch(
            "sys.argv",
            [
                "ml03",
                "--query", "Primera consulta",
                "--query", "Segunda consulta",
            ],
        ):
            args = parse_arguments()

        assert args.queries == ["Primera consulta", "Segunda consulta"]

    def test_parse_arguments_invalid_mode(self):
        """Modo inválido lanza SystemExit."""

        with patch("sys.argv", ["ml03", "--mode", "invalid"]):
            with pytest.raises(SystemExit):
                parse_arguments()


class TestValidateArguments:

    def _make_args(self, **kwargs):
        defaults = {
            "k_destinations": 5,
            "k_features": 3,
            "k_evidence": 3,
            "queries": None,
        }
        defaults.update(kwargs)
        return SimpleNamespace(**defaults)

    def test_validate_arguments_defaults(self):
        """Con valores por defecto, asigna DEFAULT_QUERIES."""

        args = self._make_args()
        validate_arguments(args)

        assert len(args.queries) == 5
        assert args.queries[0] == "Busco un destino tranquilo con atractivos naturales"

    def test_validate_arguments_custom_queries(self):
        """Consultas personalizadas se filtran y limpian."""

        args = self._make_args(queries=["  Consulta con espacios  ", "Otra"])
        validate_arguments(args)

        assert args.queries == ["Consulta con espacios", "Otra"]

    def test_validate_arguments_empty_queries(self):
        """Consultas vacías o solo espacios lanzan ValueError."""

        args = self._make_args(queries=["", "  "])
        with pytest.raises(ValueError, match="ninguna consulta contiene texto"):
            validate_arguments(args)

    def test_validate_arguments_k_destinations_zero(self):
        """k_destinations <= 0 lanza ValueError."""

        args = self._make_args(k_destinations=0)
        with pytest.raises(ValueError, match="k_destinations debe ser un entero positivo"):
            validate_arguments(args)

    def test_validate_arguments_k_features_negative(self):
        """k_features negativo lanza ValueError."""

        args = self._make_args(k_features=-1)
        with pytest.raises(ValueError, match="k_features debe ser un entero positivo"):
            validate_arguments(args)

    def test_validate_arguments_k_evidence_bool(self):
        """k_evidence booleano lanza ValueError."""

        args = self._make_args(k_evidence=True)
        with pytest.raises(ValueError, match="k_evidence debe ser un entero positivo"):
            validate_arguments(args)
