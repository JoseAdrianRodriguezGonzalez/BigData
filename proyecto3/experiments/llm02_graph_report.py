"""Inventario completo de corridas del grafo/listas y sus fallos por etapa."""
import argparse
from collections import Counter
import json
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[1]


def cell(text):
    return str(text).replace("|", "\\|").replace("\n", " ")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, default=ROOT / "experiments/llm02_graph_outputs")
    parser.add_argument("--output", type=Path, default=ROOT / "docs/llm-02-graph-runs.md")
    args = parser.parse_args()
    lines = ["# LLM-02 — Inventario de evaluación de grafo y listas", "",
             "Generado por `python3 experiments/llm02_graph_report.py`. Incluye todos los casos y fallos de todas las versiones.", "",
             "La extracción común es la métrica comparable; el oráculo de grafo verifica además nodos/apariciones exactos.",
             "Las relaciones near/in se comprueban por separado. El adaptador de listas no las inventa.",
             "Las expectativas son propuestas pendientes de revisión humana, no evaluación externa.", ""]
    totals, incomplete = Counter(), []
    for directory in sorted(args.input_dir.iterdir()):
        if not directory.is_dir() or not (directory / "metadata.json").exists():
            continue
        metadata = json.loads((directory / "metadata.json").read_text())
        records = [json.loads(p.read_text()) for p in sorted(directory.glob("*-result.json"))]
        calculated = {"total": len(records), "passed": sum(r["passed"] for r in records),
                      "common_passed": sum(not r["common_errors"] for r in records),
                      "relations_passed": sum(not r["relation_errors"] for r in records),
                      "contract_passed": sum(not r["contract_errors"] for r in records)}
        calculated["failed"] = calculated["total"] - calculated["passed"]
        expected_count = len(metadata["cases"]) * metadata["repetitions"]
        summary_path = directory / "summary.json"
        summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
        attempts = list(directory.glob("*-attempt*.json"))
        complete = (calculated["total"] == expected_count and all(summary.get(k) == v for k, v in calculated.items())
                    and len(attempts) == sum(r["attempt_count"] for r in records))
        if not complete:
            incomplete.append(directory.name)
        totals.update({"responses": calculated["total"], "passed": calculated["passed"],
                       "failed": calculated["failed"], "attempts": len(attempts)})
        false_ready = sum(not r["passed"] and r.get("normalized") is not None
                          and r["normalized"]["status"] == "ready" for r in records)
        lines.extend([f"## {directory.name}", "",
            f"- Modo: `{metadata['mode']}`; grupo: `{metadata['group']}`; repeticiones: {metadata['repetitions']}; máximo de intentos: {metadata['attempts']}.",
            f"- Extracción común: **{calculated['common_passed']}/{calculated['total']}**.",
            f"- Relaciones near/in: **{calculated['relations_passed']}/{calculated['total']}** (incluye casos sin relaciones).",
            f"- Contrato y estado esperados: **{calculated['contract_passed']}/{calculated['total']}**.",
            f"- Criterio completo de este modo: **{calculated['passed']}/{calculated['total']}**; FAIL: {calculated['failed']}.",
            f"- Salidas normalizadas ready que fallan el oráculo: **{false_ready}**. Aceptación estructural no demuestra comprensión.",
            f"- Mediana de latencia: {statistics.median(r['elapsed_seconds'] for r in records):.3f} s." if records else "- Sin resultados.",
            f"- Intentos conservados: {len(attempts)}; integridad: {'completa' if complete else 'INCOMPLETA'}.",
            f"- Fixture SHA-256: `{metadata['fixture_sha256']}`.",
            f"- Fuentes, parámetros, solicitudes y respuestas originales: `experiments/llm02_graph_outputs/{directory.name}/`.", "",
            "| Caso | Repetición | Común | Relaciones | Contrato | Completo | Errores |",
            "|---|---|---|---|---|---|---|"])
        for record in records:
            # Incluir la proyección común además del oráculo de grafo, sin ocultar fallos.
            messages = dict.fromkeys((e["dimension"], e["message"])
                                     for e in record["errors"] + record["common_errors"])
            errors = "; ".join(f"{dimension}: {message}" for dimension, message in messages)
            flags = [not record["common_errors"], not record["relation_errors"], not record["contract_errors"], record["passed"]]
            lines.append(f"| {record['case']['id']} | {record['repetition']} | " + " | ".join("PASS" if x else "FAIL" for x in flags) + f" | {cell(errors)} |")
        lines.append("")
    lines.extend(["## Control de integridad", "", f"- Totales: `{dict(totals)}`.",
                  "- Corridas incompletas: " + (", ".join(incomplete) if incomplete else "ninguna") + ".",
                  "- Los totales mezclan versiones, grupos y repeticiones; no son una métrica agregada de calidad.", ""])
    args.output.write_text("\n".join(lines))
    print(args.output, dict(totals), "incomplete=", incomplete)
    return bool(incomplete)


if __name__ == "__main__":
    raise SystemExit(main())
