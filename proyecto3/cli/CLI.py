

import sys
import os
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import questionary

from lingua import LanguageDetectorBuilder, Language

from pipeline.embeddings.embedding_store import EMBEDDINGS_DIR
from pipeline.embeddings.model_loader import load_ml02_model
from pipeline.paths import ARTIFACTS_DIR

from backend.fallback.semantic_retriever import SemanticFallbackRetriever
from backend.fallback.explanation_generator import FallbackExplanationGenerator
#######animacion 

from rich.console import Console
from rich.status import Status

console = Console()


def run_with_status(message: str, function, *args, **kwargs):
    """Ejecuta una función mostrando una animación de carga."""

    with console.status(
        f"[bold cyan]{message}[/bold cyan]",
        spinner="dots",
    ):
        result = function(*args, **kwargs)

    return result

# ============================================================
# CONFIGURACIÓN
# ============================================================

project_root = Path(__file__).resolve().parent.parent

if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))


detector = LanguageDetectorBuilder.from_all_languages().build()

model, config = load_ml02_model()

docs_path = ARTIFACTS_DIR / "data03_docs.parquet"
docs = pd.read_parquet(docs_path)

vectors_path = EMBEDDINGS_DIR / "documents" / "vectors.npy"
doc_embeddings = np.load(vectors_path)

if config.get("normalized", True):
    norms = np.linalg.norm(
        doc_embeddings,
        axis=1,
        keepdims=True,
    )
    norms = np.where(norms == 0, 1, norms)
    doc_embeddings = doc_embeddings / norms


fallback_retriever = SemanticFallbackRetriever(
    model=model,
    docs=docs,
    doc_embeddings=doc_embeddings,
    normalized=config.get("normalized", True),
)


# ============================================================
# VALIDACIONES
# ============================================================

def _check_ollama() -> bool:
    """Comprueba si el servidor local de Ollama está disponible."""

    try:
        with urllib.request.urlopen(
            "http://localhost:11434",
            timeout=3,
        ):
            return True

    except Exception:
        return False


def validator(text: str):
    if not text.replace(" ", ""):
        return "No pongas solo espacios vacíos."

    if len(text.replace(" ", "")) < 15:
        return "Escribe más, por favor."

    if detector.detect_language_of(text) != Language.SPANISH:
        return "Escribe en español, por favor."

    return True


# ============================================================
# RECUPERACIÓN SEMÁNTICA Y EXPLICACIONES
# ============================================================

def _run_fallback_query(
    query: str,
    generate_explanations: bool = True,
):
    """
    Recupera destinos mediante ML-02 y genera explicaciones
    individuales mediante Ollama cuando está disponible.
    """


    # --------------------------------------------------------
    # 1. Recuperación de destinos
    # --------------------------------------------------------

    try:
        destinations = run_with_status(
            "Recuperando y buscando..",
            fallback_retriever.retrieve,
            query=query,
            top_k=5,
            evidence_per_destination=3,
        )

    except Exception as exc:
        print(f"Error durante la recuperación semántica: {exc}")
        return

    top_destinations = destinations.get("top", [])
    bottom_destinations = destinations.get("bottom", [])

    if not top_destinations and not bottom_destinations:
        print("No se encontraron destinos con evidencias disponibles.")
        return

    # --------------------------------------------------------
    # 2. Generación de explicaciones
    # --------------------------------------------------------

    explanations = {}

    if generate_explanations:

        try:
            explanation_generator = FallbackExplanationGenerator(
                model=os.getenv("OLLAMA_MODEL"),
            )

            explanations = run_with_status(
                "Generando explicaciones con Ollama...",
                explanation_generator.explain,
                query=query,
                destinations=destinations,
            )

            if not isinstance(explanations, dict):
                explanations = {}

        except Exception as exc:
            print(f"⚠ No se pudieron generar explicaciones: {exc}")
            print("Se mostrarán las evidencias recuperadas por ML-02.")
            explanations = {}

    else:
        print(
            "\n⚠ Ollama no está disponible. "
            "Se mostrarán únicamente las evidencias de ML-02."
        )

    # --------------------------------------------------------
    # 3. Impresión de resultados
    # --------------------------------------------------------

    print(f"\nTu consulta: {query}")

    def print_destinations(
        items: list[dict],
        title: str,
    ) -> None:
        print(f"\n{title}")

        if not items:
            print("No hay suficientes destinos disponibles.")
            return

        for position, destination in enumerate(items, start=1):

            town = destination.get("town_name", "Destino desconocido")
            region = destination.get("region_name", "Región desconocida")
            score = destination.get("score", 0.0)
            destination_key = destination.get("destination_key")

            print(
                f"\n{position}. {town} ({region}) "
                f"[Porcentaje: {score:.4f}]"
            )

            # ------------------------------------------------
            # Explicación de Ollama
            # ------------------------------------------------

            explanation = explanations.get(destination_key)

            if isinstance(explanation, dict):
                explanation = explanation.get("explanation", "")

            if explanation:
                print(f"\n   💡 Explicación de Ollama:")
                print(f"      {explanation}")
            else:
                print("\n   💡 Explicación: No disponible.")

            # ------------------------------------------------
            # Evidencias originales de ML-02
            # ------------------------------------------------

            evidence = destination.get("evidence", [])

            if evidence:
                print("\n   📚 Evidencias recuperadas por ML-02:")

                for index, item in enumerate(evidence, start=1):

                    doc_id = item.get("doc_id")
                    similarity = item.get("similarity")
                    text = item.get("text", "").strip()

                    similarity_str = (
                        f"{similarity:.4f}"
                        if similarity is not None
                        else "N/D"
                    )

                    print(
                        f"\n      Evidencia {index} "
                        f"[Porcentaje: {similarity_str}]"
                    )

                    if text:
                        print(
                            "      "
                            + text.replace("\n", "\n      ")
                        )
                    else:
                        print("      Sin texto disponible.")

            else:
                print(
                    "\n   ⚠ No hay reseñas disponibles "
                    "para justificar este resultado."
                )

    # --------------------------------------------------------
    # 4. TOP-5 y BOTTOM-5
    # --------------------------------------------------------

    print_destinations(
        top_destinations,
        "TOP-5: Destinos mejor relacionados con tu consulta",
    )

    print_destinations(
        bottom_destinations,
        "BOTTOM-5: Destinos menos relacionados con tu consulta",
    )

    # --------------------------------------------------------
    # 5. Consideraciones metodológicas
    # --------------------------------------------------------

    print(
        "\nNota:"
        "\n- ML-02 recupera y ordena los destinos mediante similitud semántica."
        "\n- Las evidencias corresponden a reseñas originales del dataset."
        "\n- Ollama genera explicaciones a partir de las evidencias."
        "\n- Las explicaciones no modifican el ranking."
        "\n- Una menor similitud no demuestra incompatibilidad "
        "con las preferencias del usuario."
    )


# ============================================================
# MENÚ
# ============================================================

def menu():

    respuesta = questionary.select(
        "¿Qué quieres hacer?",
        [
            "1. Ingresar consulta",
            "2. ¿Qué es un Pueblo Mágico?",
            "3. Salir",
        ],
        qmark="->",
        style=questionary.Style([
            ("separator", "fg:#6C6C6C"),
            ("qmark", "fg:#FF9D00 bold"),
            ("question", "fg:#00FF00"),
            ("selected", "fg:#5F819D"),
            ("pointer", "fg:#FF9D00 bold"),
            ("answer", "fg:#5F819D bold"),
        ]),
    ).ask()

    if respuesta == "1. Ingresar consulta":

        query = questionary.text(
            "Describe tu lugar turístico ideal",
            validate=validator,
            qmark="*",
        ).ask()

        if query is None:
            return menu()

        # Todas las consultas utilizan ML-02.
        # Ollama se utiliza únicamente para generar explicaciones.

        ollama_available = _check_ollama()

        _run_fallback_query(
            query=query,
            generate_explanations=ollama_available,
        )

        return menu()

    elif respuesta == "2. ¿Qué es un Pueblo Mágico?":

        questionary.print(
            "Un Pueblo Mágico es un sitio con símbolos y leyendas, "
            "poblados con historia que en muchos casos han sido "
            "escenario de hechos trascendentes para nuestro país, "
            "son lugares que muestran la identidad nacional en cada "
            "uno de sus rincones, con una magia que emana de sus "
            "atractivos; visitarlos es una oportunidad para descubrir "
            "el encanto de México."
        )

        questionary.print(
            "Información obtenida de SECTUR.",
            "italic",
        )

        questionary.print(
            "Link: https://www.gob.mx/sectur/articulos/pueblos-magicos-206528"
        )

        return menu()

    elif respuesta == "3. Salir" or respuesta is None:
        print("¡Hasta luego!")
        return


# ============================================================
# MAIN
# ============================================================

def main():
    menu()


if __name__ == "__main__":
    main()

