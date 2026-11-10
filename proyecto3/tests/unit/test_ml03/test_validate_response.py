import pytest
from pipeline.ml03 import validate_response


class TestValidateResponse:

    def _make_valid_response(self, mode="per_destination"):
        """Construye una respuesta válida para prueba."""
        if mode == "per_destination":
            return {
                "results": {
                    "destinations": [
                        {
                            "destination": {
                                "metadata": {"destination_id": "dest1"}
                            },
                            "features": [
                                {
                                    "entity_type": "feature",
                                    "metadata": {
                                        "destination_id": "dest1",
                                        "feature_id": "feat1",
                                    },
                                    "evidence": [
                                        {
                                            "entity_type": "evidence",
                                            "metadata": {
                                                "destination_id": "dest1",
                                                "feature_id": "feat1",
                                            },
                                        },
                                    ],
                                },
                            ],
                        },
                    ],
                },
            }
        else:  # global
            return {
                "results": {
                    "features": [
                        {"entity_type": "feature", "metadata": {"feature_id": "f1"}},
                    ],
                    "evidence": [
                        {"entity_type": "evidence", "metadata": {"evidence_id": "e1"}},
                    ],
                },
            }

    # ---- Estructura inválida ----

    def test_validate_response_no_results(self):
        """Cuando no hay 'results', retorna inválido."""

        result = validate_response({}, "per_destination")

        assert result["valid"] is False

    def test_validate_response_results_not_dict(self):
        """Cuando 'results' no es un dict, retorna inválido."""

        result = validate_response({"results": []}, "per_destination")

        assert result["valid"] is False
        assert "no es un objeto" in result["errors"][0]

    def test_validate_response_destinations_not_list(self):
        """Cuando 'destinations' no es una lista, retorna inválido."""

        result = validate_response(
            {"results": {"destinations": "no_list"}}, "per_destination"
        )

        assert result["valid"] is False
        assert "no es una lista" in result["errors"][0]

    # ---- Modo per_destination válido ----

    def test_validate_response_per_destination_valid(self):
        """Respuesta válida en modo per_destination."""

        response = self._make_valid_response("per_destination")
        result = validate_response(response, "per_destination")

        assert result["valid"] is True
        assert result["n_destinations"] == 1
        assert result["n_features"] == 1
        assert result["n_evidence"] == 1
        assert result["invalid_associations"] == 0

    def test_validate_response_per_destination_multiple(self):
        """Múltiples destinos, características y evidencias."""

        response = {
            "results": {
                "destinations": [
                    {
                        "destination": {"metadata": {"destination_id": "d1"}},
                        "features": [
                            {
                                "entity_type": "feature",
                                "metadata": {"destination_id": "d1", "feature_id": "f1"},
                                "evidence": [
                                    {
                                        "entity_type": "evidence",
                                        "metadata": {"destination_id": "d1", "feature_id": "f1"},
                                    },
                                    {
                                        "entity_type": "evidence",
                                        "metadata": {"destination_id": "d1", "feature_id": "f1"},
                                    },
                                ],
                            },
                            {
                                "entity_type": "feature",
                                "metadata": {"destination_id": "d1", "feature_id": "f2"},
                                "evidence": [],
                            },
                        ],
                    },
                    {
                        "destination": {"metadata": {"destination_id": "d2"}},
                        "features": [],
                    },
                ],
            },
        }

        result = validate_response(response, "per_destination")

        assert result["valid"] is True
        assert result["n_destinations"] == 2
        assert result["n_features"] == 2
        assert result["n_evidence"] == 2

    # ---- Modo per_destination con errores ----

    def test_validate_response_invalid_destination_block(self):
        """Un bloque de destino que no es dict genera error."""

        response = {
            "results": {
                "destinations": ["no_es_un_dict"],
            },
        }

        result = validate_response(response, "per_destination")

        assert result["valid"] is False
        assert result["invalid_associations"] == 0

    def test_validate_response_missing_destination_object(self):
        """Un bloque sin objeto 'destination' genera error."""

        response = {
            "results": {
                "destinations": [
                    {"features": []},
                ],
            },
        }

        result = validate_response(response, "per_destination")

        assert result["valid"] is False
        assert "no contiene un objeto 'destination'" in result["errors"][0]

    def test_validate_response_features_not_list(self):
        """La propiedad 'features' que no es lista genera error."""

        response = {
            "results": {
                "destinations": [
                    {
                        "destination": {"metadata": {"destination_id": "d1"}},
                        "features": "no_list",
                    },
                ],
            },
        }

        result = validate_response(response, "per_destination")

        assert result["valid"] is False
        assert "no es una lista" in result["errors"][0]

    def test_validate_response_invalid_feature(self):
        """Una característica que no es dict genera error."""

        response = {
            "results": {
                "destinations": [
                    {
                        "destination": {"metadata": {"destination_id": "d1"}},
                        "features": ["no_es_dict"],
                    },
                ],
            },
        }

        result = validate_response(response, "per_destination")

        assert result["valid"] is False
        assert result["invalid_associations"] == 1

    def test_validate_response_wrong_entity_type_feature(self):
        """entity_type incorrecto en característica genera error."""

        response = {
            "results": {
                "destinations": [
                    {
                        "destination": {"metadata": {"destination_id": "d1"}},
                        "features": [
                            {
                                "entity_type": "wrong_type",
                                "metadata": {"destination_id": "d1", "feature_id": "f1"},
                                "evidence": [],
                            },
                        ],
                    },
                ],
            },
        }

        result = validate_response(response, "per_destination")

        assert result["valid"] is False
        assert "entity_type incorrecto" in result["errors"][0]

    def test_validate_response_feature_wrong_destination(self):
        """Característica asociada a destino distinto genera error."""

        response = {
            "results": {
                "destinations": [
                    {
                        "destination": {"metadata": {"destination_id": "d1"}},
                        "features": [
                            {
                                "entity_type": "feature",
                                "metadata": {"destination_id": "d2", "feature_id": "f1"},
                                "evidence": [],
                            },
                        ],
                    },
                ],
            },
        }

        result = validate_response(response, "per_destination")

        assert result["valid"] is False
        assert result["invalid_associations"] == 1
        assert "asociada a un destino distinto" in result["errors"][0]

    def test_validate_response_evidence_not_list(self):
        """La propiedad 'evidence' que no es lista genera error."""

        response = {
            "results": {
                "destinations": [
                    {
                        "destination": {"metadata": {"destination_id": "d1"}},
                        "features": [
                            {
                                "entity_type": "feature",
                                "metadata": {"destination_id": "d1", "feature_id": "f1"},
                                "evidence": "no_list",
                            },
                        ],
                    },
                ],
            },
        }

        result = validate_response(response, "per_destination")

        assert result["valid"] is False
        assert "no es una lista" in result["errors"][0]

    def test_validate_response_invalid_evidence(self):
        """Una evidencia que no es dict genera error."""

        response = {
            "results": {
                "destinations": [
                    {
                        "destination": {"metadata": {"destination_id": "d1"}},
                        "features": [
                            {
                                "entity_type": "feature",
                                "metadata": {"destination_id": "d1", "feature_id": "f1"},
                                "evidence": ["no_es_dict"],
                            },
                        ],
                    },
                ],
            },
        }

        result = validate_response(response, "per_destination")

        assert result["valid"] is False
        assert result["invalid_associations"] == 1

    def test_validate_response_evidence_wrong_destination(self):
        """Evidencia asociada a destino distinto genera error."""

        response = {
            "results": {
                "destinations": [
                    {
                        "destination": {"metadata": {"destination_id": "d1"}},
                        "features": [
                            {
                                "entity_type": "feature",
                                "metadata": {"destination_id": "d1", "feature_id": "f1"},
                                "evidence": [
                                    {
                                        "entity_type": "evidence",
                                        "metadata": {
                                            "destination_id": "d2",
                                            "feature_id": "f1",
                                        },
                                    },
                                ],
                            },
                        ],
                    },
                ],
            },
        }

        result = validate_response(response, "per_destination")

        assert result["valid"] is False
        assert result["invalid_associations"] == 1

    def test_validate_response_evidence_wrong_feature(self):
        """Evidencia asociada a característica distinta genera error."""

        response = {
            "results": {
                "destinations": [
                    {
                        "destination": {"metadata": {"destination_id": "d1"}},
                        "features": [
                            {
                                "entity_type": "feature",
                                "metadata": {"destination_id": "d1", "feature_id": "f1"},
                                "evidence": [
                                    {
                                        "entity_type": "evidence",
                                        "metadata": {
                                            "destination_id": "d1",
                                            "feature_id": "f2",
                                        },
                                    },
                                ],
                            },
                        ],
                    },
                ],
            },
        }

        result = validate_response(response, "per_destination")

        assert result["valid"] is False
        assert result["invalid_associations"] == 1
        assert "asociada a una característica distinta" in result["errors"][0]

    # ---- Modo global ----

    def test_validate_response_global_valid(self):
        """Respuesta válida en modo global."""

        response = self._make_valid_response("global")
        result = validate_response(response, "global")

        assert result["valid"] is True
        assert result["n_features"] == 1
        assert result["n_evidence"] == 1

    def test_validate_response_global_features_not_list(self):
        """En modo global, features no lista genera error."""

        response = {
            "results": {
                "destinations": [],
                "features": "not_a_list",
                "evidence": [],
            },
        }

        result = validate_response(response, "global")

        assert result["valid"] is False
        assert "no es una lista" in result["errors"][0]

    def test_validate_response_global_evidence_not_list(self):
        """En modo global, evidence no lista genera error."""

        response = {
            "results": {
                "destinations": [],
                "features": [],
                "evidence": "not_a_list",
            },
        }

        result = validate_response(response, "global")

        assert result["valid"] is False

    def test_validate_response_empty_destinations(self):
        """Destinos vacíos es válido con conteo cero."""

        response = {"results": {"destinations": []}}
        result = validate_response(response, "per_destination")

        assert result["valid"] is True
        assert result["n_destinations"] == 0
        assert result["n_features"] == 0
        assert result["n_evidence"] == 0
