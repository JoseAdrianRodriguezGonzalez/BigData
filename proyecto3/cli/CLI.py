import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

import urllib.request

import numpy as np
import pandas as pd
import questionary
from lingua import LanguageDetectorBuilder, Language

from pipeline.embeddings.embedding_store import EMBEDDINGS_DIR
from pipeline.embeddings.model_loader import load_ml02_model
from pipeline.paths import ARTIFACTS_DIR

from backend.infrastructure.cli_semantic_provider import CLISemanticProvider
from backend.infrastructure.profile_repository import LocalProfileRepository
from backend.interpretation.service import InterpretationService
from backend.rag.budget import ContextBudget
from backend.rag.pipeline import RagPipeline
from backend.recommendation.engine import RecommendationEngine, ScoringWeights

detector = LanguageDetectorBuilder.from_all_languages().build()
model, config = load_ml02_model()
docs_path = ARTIFACTS_DIR / "data03_docs.parquet"
docs = pd.read_parquet(docs_path)
vectors_path = EMBEDDINGS_DIR / "documents" / "vectors.npy"
doc_embeddings = np.load(vectors_path)
if config.get("normalized", True):
    norms = np.linalg.norm(doc_embeddings, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1, norms)
    doc_embeddings = doc_embeddings / norms


def _check_ollama():
    try:
        urllib.request.urlopen("http://localhost:11434", timeout=3)
        return True
    except Exception:
        return False


def _load_stack():
    if not _check_ollama():
        return None

    repo = LocalProfileRepository()
    repo.load(ARTIFACTS_DIR)
    provider = CLISemanticProvider(model, docs, doc_embeddings, config)

    interpreter = InterpretationService()
    engine = RecommendationEngine(repo, provider, ScoringWeights(semantic=0.5, structured=0.5))

    rag_pipeline = RagPipeline.with_ollama(
        ContextBudget(model_context_tokens=4096, prompt_tokens=1024, completion_tokens=1024)
    )

    return {
        "interpreter": interpreter,
        "engine": engine,
        "rag_pipeline": rag_pipeline,
    }


_stack = _load_stack()


def validator(text: str):
    if not text.replace(" ", ""):
        return "No pongas solo espacios vacios"
    if len(text.replace(" ", "")) < 15:
        return "Escribe mas porfavor"
    if not (detector.detect_language_of(text) == Language.SPANISH):
        return "Escribe en espaniol porfavor"
    return True


def _build_ml_response(recommendation):
    destinations_ml = []
    all_destinations = recommendation.get("top", []) + recommendation.get("bottom", [])

    for dest in all_destinations:
        destination_id = dest.get("destination_id")
        if not destination_id:
            continue

        features_by_id = {}
        for pr in dest.get("preference_results", []):
            feature_id = pr.get("feature_id")
            if not feature_id:
                continue

            if feature_id not in features_by_id:
                features_by_id[feature_id] = []

            for ev in pr.get("evidence", []):
                doc_id = ev.get("doc_id")
                text = ev.get("text", "")
                assertion = ev.get("assertion", "affirmed")
                similarity = ev.get("similarity")

                evidence_id = f"{destination_id}::{feature_id}::{doc_id}"
                evidence_item = {
                    "id": evidence_id,
                    "entity_type": "evidence",
                    "score": float(similarity) if similarity is not None else None,
                    "content": text,
                    "metadata": {
                        "doc_id": doc_id,
                        "destination_id": destination_id,
                        "feature_id": feature_id,
                        "assertion": assertion,
                    },
                }
                features_by_id[feature_id].append(evidence_item)

        features_list = []
        for feature_id, evidences in features_by_id.items():
            features_list.append({"feature_id": feature_id, "evidence": evidences})

        destinations_ml.append({"destination_id": destination_id, "features": features_list})

    return {"results": {"destinations": destinations_ml}}




def _run_stack_query(query):
    interpreter = _stack["interpreter"]
    engine = _stack["engine"]
    rag_pipeline = _stack["rag_pipeline"]

    print("Interpretando tu consulta con el LLM...")
    interpretation = interpreter.interpret(query)

    if interpretation["status"] == "invalid":
        print("No pude entender tu consulta. Intenta de nuevo.")
        print(f"Errores: {interpretation.get('errors', [])}")
        return

    contract = interpretation.get("contract")
    if contract is None:
        print("No se pudo extraer un contrato de preferencias.")
        return

    if interpretation["status"] == "needs_clarification":
        unresolved = contract.get("unresolved", [])
        if unresolved:
            print("Algunas partes de tu consulta no se pudieron interpretar completamente:")
            for item in unresolved:
                print(f"  ⚠ '{item.get('original_text', '')}' — {item.get('reason', '')}")
            print("Se procesarán las preferencias que sí se entendieron.")

    unsupported = contract.get("unsupported_conditions", [])
    for item in unsupported:
        print(f"⚠ No se puede garantizar esta condición: '{item.get('original_text', '')}'")

    if not contract.get("preferences") and not unsupported:
        print("Ninguna preferencia se pudo mapear a la ontología, usando búsqueda vectorial directa...")
        _run_fallback_query(query)
        return

    print("Procesando recomendaciones con el engine...")
    resultado = engine.recommend(contract)

    if resultado["status"] != "ready":
        print("No se pudo procesar la recomendación.")
        print(f"Errores: {resultado.get('errors', [])}")
        return

    top = resultado["top"]
    bottom = resultado["bottom"]

    ml_response = _build_ml_response(resultado)

    # Ejecutar RAG para generar explicaciones
    print("Generando explicaciones con RAG...")
    rag_result = rag_pipeline.run(resultado, ml_response)
    print(rag_result)
    # Crear un mapa de explicaciones por destino
    explanations_by_dest = {}
    if rag_result.get("destinations"):
        for dest_exp in rag_result["destinations"]:
            dest_id = dest_exp.get("destination_id")
            explanation = dest_exp.get("explanation")
            if dest_id and explanation:
                explanations_by_dest[dest_id] = explanation

    print(f'\nTu consulta: {query}')

    if top:
        print("\nLos 5 destinos mas compatibles contigo son:")
        for i, dest in enumerate(top, 1):
            compat = dest.get("compatibility")
            compat_str = f" ({compat:.2f})" if compat is not None else ""
            print(f"  {i}. {dest['town_name']} ({dest['region']}){compat_str}")

            dest_id = dest.get("destination_id")
            if dest_id and dest_id in explanations_by_dest:
                exp = explanations_by_dest[dest_id]
                if isinstance(exp, dict):
                    exp_text = exp.get("explanation", "")
                else:
                    exp_text = str(exp)
                if exp_text:
                    print(f"     💡 {exp_text[:300]}")
            else:
                # Fallback: mostrar snippets de evidencia
                pref_results = dest.get("preference_results", [])
                for pr in pref_results:
                    evidence = pr.get("evidence", [])
                    if evidence:
                        snippet = evidence[0].get("text", "")[:150]
                        if snippet:
                            print(f"      → {snippet}...")
                            break
    else:
        print("\nNo se encontraron destinos compatibles con evidencia suficiente.")

    if bottom:
        print("\nLos 5 menos compatibles son:")
        for i, dest in enumerate(bottom, 1):
            incompat = dest.get("incompatibility")
            incompat_str = f" ({incompat:.2f})" if incompat is not None else ""
            print(f"  {i}. {dest['town_name']} ({dest['region']}){incompat_str}")

            dest_id = dest.get("destination_id")
            if dest_id and dest_id in explanations_by_dest:
                exp = explanations_by_dest[dest_id]
                if isinstance(exp, dict):
                    exp_text = exp.get("explanation", "")
                else:
                    exp_text = str(exp)
                if exp_text:
                    print(f"     💡 {exp_text[:300]}")

    warnings = resultado.get("warnings", [])
    rag_warnings = rag_result.get("warnings", [])
    all_warnings = warnings + rag_warnings
    if all_warnings:
        print("\nAdvertencias:")
        for w in all_warnings:
            print(f"  ⚠ {w}")



def _run_fallback_query(query):
    """Ejecuta la consulta usando búsqueda vectorial directa (fallback sin Ollama)."""
    query_emb = model.encode(
        query,
        normalize_embeddings=config.get("normalized", True)
    )

    similarities = doc_embeddings @ query_emb

    top_indices_pos = np.argsort(similarities)[::-1][:5]
    top_indices_neg = np.argsort(similarities)[:5]

    top_5 = []
    bottom_5 = []
    for rank, idx in enumerate(top_indices_pos, start=1):
        doc_row = docs.iloc[idx]
        part = f"[{rank}] {doc_row['town_name']} ({doc_row['region_name']})"
        top_5.append(part)

    for rank, idx in enumerate(top_indices_neg, start=1):
        doc_row = docs.iloc[idx]
        part = f"[{rank}] {doc_row['town_name']} ({doc_row['region_name']})"
        bottom_5.append(part)

    print(f'tu query inicial: {query}')
    print("los 5 destinos mas compatibles contigo son: ")
    for i in range(5):
        print(f"{i + 1}: {top_5[i]}")

    print("y los 5 menos compatibles son: ")
    for i in range(5):
        print(f"{i + 1}: {bottom_5[i]}")


def menu():
    respuesta = questionary.select(
        "Que quieres hacer?",
        [
            "1. Ingresar consulta",
            "2. Que es un pueblo magico?",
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
        ])
    ).ask()

    if respuesta == "1. Ingresar consulta":
        question = questionary.text("Describe tu lugar turistico ideal", validate=validator, qmark="*")
        query = question.ask()

        if _stack is not None:
            _run_stack_query(query)
        else:
            print("Ollama no disponible, usando busqueda vectorial directa...")
            _run_fallback_query(query)

        print("que quieres hacer ahora?")
        menu()
    elif respuesta == "2. Que es un pueblo magico?":
        questionary.print("Un Pueblo Mágico es un sitio con símbolos y leyendas, poblados con historia que en muchos casos han sido escenario de \n"
                          "hechos trascendentes para nuestro país, son lugares que muestran la identidad nacional en cada uno de sus rincones, \n"
                          "con una magia que emana de sus atractivos; visitarlos es una oportunidad para descubrir el encanto de México")
        questionary.print("informacion obtenida del sectur", "italic")
        questionary.print("link: https://www.gob.mx/sectur/articulos/pueblos-magicos-206528")
        menu()
    elif respuesta == "3. Salir":
        exit()


def main():
    menu()


if __name__ == "__main__":
    main()
