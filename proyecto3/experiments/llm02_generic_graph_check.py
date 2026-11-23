"""Ejecuta el extractor V3 y conserva intentos para auditoría."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.interpretation.service import InterpretationService, OllamaClient
from experiments.llm02_generic_graph_evaluation import compare_generic_graph

CASES_PATH = ROOT / "tests" / "fixtures" / "llm02_generic_relation_cases.json"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", choices=("development", "reserved"), default="development")
    parser.add_argument("--model", default="hf.co/Lepopardo/qwen3-travel-style:Q4_K_M")
    parser.add_argument("--url", default="http://localhost:11434/api/chat")
    parser.add_argument("--attempts", type=int, choices=(1, 2), default=2)
    parser.add_argument("--think", action=argparse.BooleanOptionalAction, default=False,
                        help="Solicita a Qwen3 una respuesta final estructurada sin thinking.")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "experiments" / "llm02_generic_graph_outputs")
    args = parser.parse_args()
    fixture = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    cases = [case for case in fixture["cases"] if case["group"] == args.group]
    directory = args.output_dir / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    directory.mkdir(parents=True, exist_ok=False)
    service = InterpretationService(client=OllamaClient(url=args.url, model=args.model, think=args.think), max_attempts=args.attempts, graph_version="v3")
    records, dimensions = [], Counter()
    for case in cases:
        result = service.interpret(case["query"])
        errors = compare_generic_graph(case, result["graph"]) if result["graph"] else result["errors"]
        records.append({"case_id": case["id"], "query": case["query"], "result": result, "errors": errors, "passed": not errors})
        dimensions.update(error["dimension"] for error in errors)
    summary = {"total": len(records), "passed": sum(item["passed"] for item in records), "failed": sum(not item["passed"] for item in records), "error_dimensions": dict(dimensions)}
    output = directory / "result.json"
    output.write_text(json.dumps({"model": args.model, "group": args.group, "records": records, "summary": summary}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(output)
    return 0 if not summary["failed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
