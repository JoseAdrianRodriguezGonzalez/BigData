"""Evaluación de #174 con expectativas fijas y registro inmutable por corrida."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.interpretation import prompts
from backend.interpretation.segmentation import LISTAS, SEGMENTATION_SCHEMA, validate_segmentation

CASES_PATH = ROOT / "tests/fixtures/llm02_interpretation_cases.json"


def limpiar(texto):
    texto = texto.strip()
    if texto.startswith("```") and texto.endswith("```"):
        texto = texto.split("\n", 1)[-1].rsplit("```", 1)[0]
    return texto.strip()


def evaluar(data, consulta, esperado, *, legacy=False):
    errors = validate_segmentation(data, consulta, legacy=legacy)
    if any(e["dimension"] == "structure" for e in errors):
        return errors
    for key in (*LISTAS, "no_resueltas"):
        actual = [x["texto"] if key == "no_resueltas" else x for x in data[key]]
        actual = [x for x in actual if isinstance(x, str)]
        anchors = esperado.get(key, [])
        for anchor in anchors:
            if not any(anchor in text for text in actual):
                errors.append({"dimension": "extraction", "message": f"{key}: falta {anchor!r}"})
        # Las expectativas son mínimas, pero no se permite llenar otras listas
        # ni agregar conceptos ajenos. Se tolera agrupar anclas en un fragmento.
        for text in actual:
            if not any(anchor in text or text in anchor for anchor in anchors):
                errors.append({"dimension": "classification", "message": f"{key}: inesperado {text!r}"})
    expected_signals = esperado.get("senales", [])
    if legacy:
        if expected_signals:
            errors.append({"dimension": "unsupported", "message": "El prompt inicial no representa señales vinculadas"})
        return errors
    actual = data["senales"]
    def matches(signal, expected):
        return (signal.get("texto") == expected["texto"] and signal.get("tipo") == expected["tipo"]
                and isinstance(signal.get("preferencia"), str)
                and expected["preferencia"] in signal["preferencia"])
    for expected in expected_signals:
        if not any(matches(s, expected) for s in actual):
            errors.append({"dimension": "signal_scope", "message": f"Falta señal vinculada: {expected!r}"})
    for signal in actual:
        if not any(matches(signal, s) for s in expected_signals):
            errors.append({"dimension": "signal_scope", "message": f"Señal inesperada: {signal!r}"})
    return errors


def validar(data, consulta, anclas):
    """Compatibilidad con pruebas iniciales; devuelve mensajes de error."""
    return [e["message"] for e in evaluar(data, consulta, anclas)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--modelo", default="qwen2.5:1.5b")
    parser.add_argument("--url", default="http://localhost:11434/api/chat")
    parser.add_argument("--format", action="store_true")
    parser.add_argument("--legacy", action="store_true", help="Solo antes de cambiar el prompt inicial")
    parser.add_argument("--group", choices=("development", "reserved", "examples"), default="development")
    parser.add_argument("--repetitions", type=int, default=1)
    parser.add_argument("--label", default="check")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "experiments/llm02_outputs")
    args = parser.parse_args()
    if args.repetitions < 1:
        parser.error("repetitions debe ser positivo")
    fixture_bytes = CASES_PATH.read_bytes()
    cases = [c for c in json.loads(fixture_bytes)["cases"] if c["group"] == args.group]
    if args.group == "examples":
        cases = [{"id": f"e{i}", "group": "examples", "query": q,
                  "expected": {**{k: d[k] for k in LISTAS},
                               "no_resueltas": [x["texto"] for x in d["no_resueltas"]],
                               "senales": d.get("senales", [])}}
                 for i, (q, d) in enumerate(prompts.ejemplos_del_prompt(), 1)]
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    run_dir = args.output_dir / f"{timestamp}-{args.label}"
    run_dir.mkdir(parents=True, exist_ok=False)
    configuration = {"model": args.modelo, "stream": False, "keep_alive": "15m",
                     "options": {"temperature": 0.0, "num_ctx": 8192, "num_predict": 512}}
    if args.format:
        schema = json.loads(json.dumps(SEGMENTATION_SCHEMA))
        if args.legacy:
            schema["properties"].pop("senales")
            schema["required"].remove("senales")
        configuration["format"] = schema
    try:
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        revision = None
    metadata = {"started_at": timestamp, "configuration": configuration, "legacy": args.legacy,
                "group": args.group, "repetitions": args.repetitions, "git_revision": revision,
                "fixture_sha256": hashlib.sha256(fixture_bytes).hexdigest(),
                "prompt_source": Path(prompts.__file__).read_text(),
                "evaluator_source": Path(__file__).read_text(),
                "validator_source": (ROOT / "backend/interpretation/segmentation.py").read_text(),
                "cases": cases, "url": args.url}
    metadata["prompt_sha256"] = hashlib.sha256(metadata["prompt_source"].encode()).hexdigest()
    try:
        with urllib.request.urlopen(args.url.rsplit("/", 1)[0] + "/tags", timeout=10) as response:
            metadata["runtime_models"] = json.load(response)
    except (OSError, ValueError) as exc:
        metadata["runtime_models_error"] = str(exc)
    (run_dir / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2))
    counts, dimensions = Counter(), Counter()
    for repetition in range(1, args.repetitions + 1):
        for case in cases:
            payload = {**configuration, "messages": prompts.build_interpretation_messages(case["query"])}
            record = {"case": case, "repetition": repetition, "request": payload}
            start = time.monotonic()
            raw_body = ""
            try:
                req = urllib.request.Request(args.url, data=json.dumps(payload).encode(),
                                             headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=120) as response:
                    raw_body = response.read().decode()
                record["raw_http_body"] = raw_body
                response_data = json.loads(raw_body)
                record["response"] = response_data
                content = response_data["message"]["content"]
                try:
                    data = json.loads(limpiar(content))
                except ValueError as exc:
                    errors = [{"dimension": "parse", "message": str(exc)}]
                else:
                    record["parsed"] = data
                    errors = evaluar(data, case["query"], case["expected"], legacy=args.legacy)
                if response_data.get("done_reason") == "length":
                    errors.append({"dimension": "truncation", "message": "Generación truncada"})
            except (OSError, ValueError, KeyError, TypeError) as exc:
                record["raw_http_body"] = raw_body
                errors = [{"dimension": "transport_or_protocol", "message": str(exc)}]
            record.update(elapsed_seconds=time.monotonic() - start, errors=errors, passed=not errors)
            # Exclusive creation: no overwrite and every response is saved before continuing.
            with (run_dir / f"{case['id']}-r{repetition}.json").open("x") as file:
                json.dump(record, file, ensure_ascii=False, indent=2)
            counts["total"] += 1
            counts["passed"] += not errors
            dimensions.update({e["dimension"] for e in errors})
            print(f"[{'FAIL' if errors else 'PASS'}] {case['id']} r{repetition}: {case['query']}", flush=True)
            for error in errors:
                print(f"  {error['dimension']}: {error['message']}", flush=True)
    summary = {**counts, "failed": counts["total"] - counts["passed"],
               "cases_with_error_dimension": dict(dimensions), "run_dir": str(run_dir)}
    (run_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return 1 if summary["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
