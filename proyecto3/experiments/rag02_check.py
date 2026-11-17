"""Ejecuta RAG-02 con un contexto controlado y conserva el resultado completo."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.rag.explanation import ExplanationGenerator
from backend.rag.ollama import OllamaExplanationClient


DEFAULT_FIXTURE = ROOT / "tests" / "fixtures" / "rag02_context_cases.json"
DEFAULT_OUTPUT_DIR = ROOT / "experiments" / "rag02_outputs"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fixture", type=Path, default=DEFAULT_FIXTURE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--model", default="qwen2.5:1.5b")
    args = parser.parse_args()

    fixture = json.loads(args.fixture.read_text(encoding="utf-8"))
    generator = ExplanationGenerator(OllamaExplanationClient(model=args.model))
    results = []
    for destination in fixture["destinations"]:
        try:
            output = generator.generate(destination, fixture.get("original_query"))
            results.append({"outcome": "pass", "output": output})
        except Exception as error:  # The runner records every failure for review.
            results.append({
                "outcome": "fail",
                "error_type": type(error).__name__,
                "error": str(error),
                "destination_id": destination.get("destination_id"),
            })

    args.output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    output_path = args.output_dir / f"{stamp}-controlled.json"
    output_path.write_text(json.dumps({
        "fixture": str(args.fixture.relative_to(ROOT)),
        "model": args.model,
        "results": results,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(output_path)
    return 0 if all(item["outcome"] == "pass" for item in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
