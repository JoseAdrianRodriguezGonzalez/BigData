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
from experiments.llm02_v3_intent_cases import compare_case_fields, load_intent_cases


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
    summary_counter = {
        "claims_passed": 0, "claims_failed": 0,
        "signals_passed": 0, "signals_failed": 0,
        "relations_passed": 0, "relations_failed": 0,
        "graph_passed": 0, "graph_failed": 0,
    }
    for index, case in enumerate(cases, 1):
        result = service.interpret(case["query"])
        graph = result.get("graph")
        fields = compare_case_fields(case, graph)
        record = {
            "case_id": index,
            "case": case,
            "result": result,
            "fields": fields,
        }
        # Contar aprobados/rechazados por etapa.
        for key in ("claims", "signals", "relations"):
            if fields[key]["passed"]:
                summary_counter[f"{key}_passed"] += 1
            else:
                summary_counter[f"{key}_failed"] += 1
                dimensions.update(e["dimension"] for e in fields[key]["errors"])
        if fields["graph_valid"]:
            summary_counter["graph_passed"] += 1
        else:
            summary_counter["graph_failed"] += 1
        records.append(record)
    summary = {
        "total": len(records),
        "claims": {"passed": summary_counter["claims_passed"], "failed": summary_counter["claims_failed"]},
        "signals": {"passed": summary_counter["signals_passed"], "failed": summary_counter["signals_failed"]},
        "relations": {"passed": summary_counter["relations_passed"], "failed": summary_counter["relations_failed"]},
        "graph": {"passed": summary_counter["graph_passed"], "failed": summary_counter["graph_failed"]},
        "error_dimensions": dict(dimensions),
    }
    output = directory / "result.json"
    output.write_text(json.dumps({"model": args.model, "suite": args.suite, "mode": args.mode, "think": args.think,
                                  "summary": summary, "records": records}, ensure_ascii=False, indent=2) + "\n",
                      encoding="utf-8")
    print(output)
    return 0 if summary["graph"]["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
