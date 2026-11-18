"""Comparación real de listas/grafo, con auditoría por intento y por etapa."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.interpretation import prompts
from backend.interpretation.normalizer import PreferenceNormalizer
from backend.interpretation.query_graph import validate_graph
from backend.interpretation.segmentation import SEGMENTATION_SCHEMA
from backend.interpretation.service import InferenceFailure, InterpretationService, OllamaClient
from experiments.llm02_graph_evaluation import (
    compare_clause_graph, compare_contract, compare_graph, compare_relations, compare_scoped_graph, expected_lists, graph_as_lists, lists_as_graph,
)
from experiments.llm02_prompt_check import evaluar, limpiar

CASES_PATH = ROOT / "tests/fixtures/llm02_graph_cases.json"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("graph", "lists"), default="graph")
    parser.add_argument("--graph-version", choices=("v0", "v1", "v1.1", "v2"), default="v1")
    parser.add_argument("--group", choices=("development", "reserved"), default="development")
    parser.add_argument("--model", default="qwen2.5:1.5b")
    parser.add_argument("--url", default="http://localhost:11434/api/chat")
    parser.add_argument("--repetitions", type=int, default=1)
    parser.add_argument("--attempts", type=int, choices=(1, 2), default=1)
    parser.add_argument("--label", default="comparison")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "experiments/llm02_graph_outputs")
    args = parser.parse_args()
    if args.repetitions < 1 or (args.mode == "lists" and args.attempts != 1) or (args.mode == "lists" and args.graph_version != "v1"):
        parser.error("repetitions debe ser positivo; la referencia lists usa un intento")
    fixture_bytes = CASES_PATH.read_bytes()
    cases = [c for c in json.loads(fixture_bytes)["cases"]
             if (c["group"] == "reserved") == (args.group == "reserved")]
    directory = args.output_dir / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ") + f"-{args.label}-{args.mode}")
    directory.mkdir(parents=True, exist_ok=False)
    def write(name, value):
        with (directory / name).open("x") as file:
            json.dump(value, file, ensure_ascii=False, indent=2)
    sources = ["backend/interpretation/prompts.py", "backend/interpretation/text.py",
               "backend/interpretation/query_graph.py", "backend/interpretation/normalizer.py",
               "backend/interpretation/service.py", "backend/interpretation/segmentation.py",
               "backend/recommendation/preferences.py", "pipeline/feature_extraction/destination_ontology.json",
               "pipeline/preprocessing/documents/town_map.py", "experiments/llm02_graph_evaluation.py",
               "experiments/llm02_prompt_check.py", "experiments/llm02_graph_check.py"]
    metadata = {"mode": args.mode, "graph_version": args.graph_version, "group": args.group, "model": args.model, "attempts": args.attempts,
                "repetitions": args.repetitions, "cases": cases, "max_tokens": 1536,
                "fixture_sha256": hashlib.sha256(fixture_bytes).hexdigest(),
                "git_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                "sources": {p: (ROOT / p).read_text() for p in sources}}
    client = OllamaClient(url=args.url, model=args.model, max_tokens=1536)
    try:
        import urllib.request
        with urllib.request.urlopen(args.url.rsplit("/", 1)[0] + "/tags", timeout=10) as response:
            metadata["runtime_models"] = json.load(response)
    except (OSError, ValueError) as exc:
        metadata["runtime_models_error"] = str(exc)
    write("metadata.json", metadata)
    normalizer = PreferenceNormalizer()
    service = InterpretationService(client=client, normalizer=normalizer, max_attempts=args.attempts, graph_version=args.graph_version)
    totals, dimensions = Counter(), Counter()
    for repetition in range(1, args.repetitions + 1):
        for case in cases:
            prefix = f"{case['id']}-r{repetition}"
            graph, normalized, common_errors = None, None, []
            if args.mode == "graph":
                result = service.interpret(case["query"], record_attempt=lambda a: write(f"{prefix}-attempt{a['index']}.json", a))
                graph = result.get("graph")
                extraction_errors = ([] if args.graph_version == "v0" else (compare_clause_graph(case, graph) if args.graph_version == "v2" else (compare_scoped_graph(case, graph) if args.graph_version == "v1.1" else compare_graph(case, graph)))) if graph is not None else result["errors"]
                if graph is not None:
                    common_errors = [] if args.graph_version in {"v0", "v2"} else evaluar(graph_as_lists(graph), case["query"], expected_lists(case))
                    normalized = {k: v for k, v in result.items() if k != "attempts"}
                else:
                    common_errors = extraction_errors
            else:
                try:
                    attempt = client.generate(prompts.build_interpretation_messages(case["query"]), SEGMENTATION_SCHEMA)
                except InferenceFailure as exc:
                    attempt = exc.record
                    common_errors = [{"dimension": "transport", "message": str(exc)}]
                else:
                    try:
                        response = json.loads(attempt["raw_body"])
                        data = json.loads(limpiar(response["message"]["content"]))
                        attempt["parsed"] = data
                        common_errors = evaluar(data, case["query"], expected_lists(case))
                        if response.get("done_reason") == "length":
                            common_errors.append({"dimension": "truncation", "message": "Generación truncada"})
                        try:
                            graph = lists_as_graph(case["query"], data)
                        except ValueError as exc:
                            attempt["adapter_error"] = str(exc)
                    except (ValueError, KeyError, TypeError) as exc:
                        common_errors = [{"dimension": "parse_or_protocol", "message": str(exc)}]
                attempt["errors"] = common_errors
                write(f"{prefix}-attempt1.json", attempt)
                result = {"attempts": [attempt]}
                extraction_errors = common_errors
                if graph is not None and validate_graph(graph, case["query"])["valid"]:
                    normalized = normalizer.normalize(case["query"], graph)
            relation_errors = compare_relations(case, graph) if args.graph_version in {"v1", "v1.1"} and graph is not None and not extraction_errors else ([] if args.graph_version in {"v0", "v2"} and graph is not None and not extraction_errors else [
                {"dimension": "relations", "message": "Sin grafo validado para comprobar relaciones"}]
            )
            contract_errors = compare_contract(case, normalized) if normalized is not None else [
                {"dimension": "contract", "message": "Sin contrato validado"}]
            # Extraer bien, representar relaciones y convertir son criterios separados.
            errors = extraction_errors + relation_errors + contract_errors
            record = {"case": case, "repetition": repetition, "mode": args.mode,
                      "common_errors": common_errors, "extraction_errors": extraction_errors,
                      "relation_errors": relation_errors, "contract_errors": contract_errors,
                      "normalized": normalized, "passed": not errors, "errors": errors,
                      "attempt_count": len(result["attempts"]),
                      "elapsed_seconds": sum(a.get("elapsed_seconds", 0) for a in result["attempts"])}
            write(f"{prefix}-result.json", record)
            totals["total"] += 1
            totals["passed"] += not errors
            totals["common_passed"] += not common_errors
            totals["relations_passed"] += not relation_errors
            totals["contract_passed"] += not contract_errors
            if any(attempt.get("attempt_type") == "repair" for attempt in result.get("attempts", [])):
                totals["repair_attempted"] += 1
                totals["repair_succeeded"] += not result.get("errors")
            dimensions.update({e["dimension"] for e in errors})
            print(f"[{'PASS' if not errors else 'FAIL'}] {prefix}: common={not common_errors}, relations={not relation_errors}, contract={not contract_errors}", flush=True)
            for error in errors:
                print(f"  {error['dimension']}: {error['message']}", flush=True)
    summary = {**totals, "failed": totals["total"] - totals["passed"], "error_dimensions": dict(dimensions)}
    write("summary.json", summary)
    print(directory, summary, flush=True)
    return bool(summary["failed"])


if __name__ == "__main__":
    sys.exit(main())
