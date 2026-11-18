import json
from pathlib import Path
from types import SimpleNamespace
from pipeline.ml03 import save_json, get_search_kwargs


class TestSaveJson:

    def test_save_json_creates_file(self, tmp_path):
        """Guarda un objeto como JSON UTF-8."""

        path = tmp_path / "sub" / "data.json"
        data = {"clave": "valor", "numero": 42}

        save_json(path, data)

        assert path.exists()
        with path.open("r", encoding="utf-8") as f:
            loaded = json.load(f)
        assert loaded == data

    def test_save_json_creates_parent_dirs(self, tmp_path):
        """Crea los directorios padres si no existen."""

        path = tmp_path / "a" / "b" / "c" / "file.json"
        save_json(path, {"test": True})

        assert path.exists()
        assert path.parent.exists()

    def test_save_json_unicode(self, tmp_path):
        """Guarda caracteres Unicode sin escape."""

        path = tmp_path / "unicode.json"
        data = {"texto": "Ñoño café ñandú"}

        save_json(path, data)

        content = path.read_text(encoding="utf-8")
        assert "Ñoño" in content
        assert "café" in content

    def test_save_json_indent(self, tmp_path):
        """El JSON se guarda con indentación de 2 espacios."""

        path = tmp_path / "indented.json"
        save_json(path, {"a": [1, 2, 3]})

        content = path.read_text(encoding="utf-8")
        assert "  " in content  # indentación de 2 espacios


class TestGetSearchKwargs:

    def _make_args(self, **kwargs):
        defaults = {
            "k_destinations": 5,
            "k_features": 3,
            "k_evidence": 3,
        }
        defaults.update(kwargs)
        return SimpleNamespace(**defaults)

    def test_get_search_kwargs_defaults(self):
        """Construye los parámetros de recuperación por defecto."""

        args = self._make_args()
        result = get_search_kwargs(args)

        assert result == {
            "k_destinations": 5,
            "k_features": 3,
            "k_evidence": 3,
            "include_reviews": False,
        }

    def test_get_search_kwargs_custom(self):
        """Valores personalizados se reflejan en los kwargs."""

        args = self._make_args(k_destinations=10, k_features=7, k_evidence=2)
        result = get_search_kwargs(args)

        assert result["k_destinations"] == 10
        assert result["k_features"] == 7
        assert result["k_evidence"] == 2
        assert result["include_reviews"] is False
