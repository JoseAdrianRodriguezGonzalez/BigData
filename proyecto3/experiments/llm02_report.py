"""Genera un inventario auditable de TODAS las corridas guardadas de #174."""
import argparse
from collections import Counter
import json
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[1]


def cell(value):
    return str(value).replace("|", "\\|").replace("\n", " ")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, default=ROOT / "experiments/llm02_outputs")
    parser.add_argument("--output", type=Path, default=ROOT / "docs/llm-02-prompt-runs.md")
    args = parser.parse_args()
    lines = ["# #174 — Inventario completo de corridas", "",
             "Generado con `python3 experiments/llm02_report.py`. No filtra fallos ni selecciona la mejor repetición.", "",
             "Los ejemplos no miden generalización. Las expectativas son juicios de referencia propuestos, no evaluación externa.", ""]
    incomplete = []
    total = passed = 0
    for directory in sorted(args.input_dir.iterdir()):
        if not directory.is_dir():
            continue
        metadata = json.loads((directory / "metadata.json").read_text())
        records = [json.loads(p.read_text()) for p in sorted(directory.glob("*-r*.json"))]
        count = len(records)
        expected_count = len(metadata["cases"]) * metadata["repetitions"]
        ok = sum(r["passed"] for r in records)
        total += count
        passed += ok
        dimensions = Counter(d for r in records for d in {e["dimension"] for e in r["errors"]})
        if count != expected_count or not (directory / "summary.json").exists():
            incomplete.append(directory.name)
        lines.extend([
            f"## {directory.name}", "",
            f"- Grupo: `{metadata['group']}`; schema: `{bool(metadata['configuration'].get('format'))}`; legacy: `{metadata['legacy']}`.",
            f"- Resultado: **{ok}/{count}**; fallos: **{count - ok}**; solicitudes previstas: {expected_count}.",
            f"- Prompt SHA-256: `{metadata['prompt_sha256']}`.",
            f"- Fixture SHA-256: `{metadata['fixture_sha256']}`.",
            f"- Casos con error por dimensión (pueden solaparse): `{dict(sorted(dimensions.items()))}`.",
            f"- Mediana de duración: {statistics.median(r['elapsed_seconds'] for r in records):.3f} s." if records else "- Sin respuestas guardadas.",
            f"- Archivo completo: `experiments/llm02_outputs/{directory.name}/`.", "",
            "| Caso | Repetición | Resultado | Errores |", "|---|---|---|---|",
        ])
        for r in records:
            errors = "; ".join(f"{e['dimension']}: {e['message']}" for e in r["errors"])
            lines.append(f"| {r['case']['id']} | {r['repetition']} | {'PASS' if r['passed'] else 'FAIL'} | {cell(errors)} |")
        lines.append("")
    lines.extend(["## Integridad del inventario", "",
                  f"- Respuestas guardadas: {total}; PASS: {passed}; FAIL: {total - passed}.",
                  "- Corridas incompletas: " + (", ".join(incomplete) if incomplete else "ninguna") + ".",
                  "- El total mezcla desarrollo, ejemplos, versiones y repeticiones; **no es una métrica de calidad del modelo**.", ""])
    args.output.write_text("\n".join(lines))
    print(f"Reporte generado: {args.output}; {total} respuestas, {total - passed} fallidas")
    return bool(incomplete)


if __name__ == "__main__":
    raise SystemExit(main())
