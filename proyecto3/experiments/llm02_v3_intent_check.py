"""Evalúa Qwen3 V3 contra casos humanos de ayuda o reservados."""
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
from experiments.llm02_v3_intent_cases import compare_intent_case, load_intent_cases


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", choices=("help", "reserved"), default="reserved")
    parser.add_argument("--mode", choices=("minimal", "direct"), default="minimal")
    parser.add_argument("--model", default="hf.co/Lepopardo/qwen3-travel-style:Q4_K_M")
    parser.add_argument("--url", default="http://localhost:11434/api/chat")
    parser.add_argument("--attempts", type=int, choices=(1, 2), default=2)
    parser.add_argument("--think", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "experiments" / "llm02_v3_intent_outputs")
    args = parser.parse_args()
    document = ROOT / "temporal" / ("ejemplos_ayuda.md" if args.suite == "help" else "pruebas_reservadas.md")
    cases = load_intent_cases(document)
    directory = args.output_dir / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    directory.mkdir(parents=True, exist_ok=False)
    service = InterpretationService(OllamaClient(url=args.url, model=args.model, think=args.think),
                                    max_attempts=args.attempts,
                                    graph_version="v3-minimal" if args.mode == "minimal" else "v3")
    records, dimensions = [], Counter()
    for index, case in enumerate(cases, 1):
        result = service.interpret(case["query"])
        errors = compare_intent_case(case, result["graph"])
        records.append({"case_id": index, "case": case, "result": result, "errors": errors,
                        "passed": not errors})
        dimensions.update(error["dimension"] for error in errors)
    summary = {"total": len(records), "passed": sum(item["passed"] for item in records),
               "failed": sum(not item["passed"] for item in records), "error_dimensions": dict(dimensions)}
    output = directory / "result.json"
    output.write_text(json.dumps({"model": args.model, "suite": args.suite, "mode": args.mode, "think": args.think,
                                  "records": records, "summary": summary}, ensure_ascii=False, indent=2) + "\n",
                      encoding="utf-8")
    print(output)
    return 0 if not summary["failed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
