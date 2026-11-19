"""Evalúa fidelidad RAG-04 sobre casos anotados y conserva el reporte."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.rag.fidelity import evaluate_cases


DEFAULT_FIXTURE = ROOT / "tests" / "fixtures" / "rag04_fidelity_cases.json"
DEFAULT_OUTPUT_DIR = ROOT / "experiments" / "rag04_outputs"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fixture", type=Path, default=DEFAULT_FIXTURE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    fixture = json.loads(args.fixture.read_text(encoding="utf-8"))
    report = evaluate_cases(fixture.get("cases", []))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    output_path = args.output_dir / f"{stamp}-fidelity.json"
    output_path.write_text(json.dumps({
        "fixture": str(args.fixture.relative_to(ROOT)),
        **report,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(output_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
