
"""Muestra los destinos recuperados por ML-03."""

import json
from pathlib import Path


def mostrar_destinos():
    # Ruta del archivo de resultados de ML-03
    ruta = Path("artifacts/ml03/retrieval_results.json")

    if not ruta.exists():
        print(f"No se encontró el archivo: {ruta}")
        print("Primero ejecuta: python -m pipeline.ml03")
        return

    # Cargar resultados
    with open(ruta, "r", encoding="utf-8") as archivo:
        data = json.load(archivo)

    # Recorrer consultas
    for resultado in data["queries"]:
        response = resultado["response"]

        print("\n" + "=" * 70)
        print("CONSULTA:", response["query"])
        print("=" * 70)

        destinos = response["results"]["destinations"]

        if not destinos:
            print("No se encontraron destinos.")
            continue

        # Mostrar destinos recuperados
        for i, destino in enumerate(destinos, 1):
            info = destino["destination"]

            print(f"\n{i}. {info.get('content', 'Sin descripción')}")
            print(f"   ID: {info.get('id', 'No disponible')}")
            print(f"   Score: {info.get('score', 'No disponible')}")

        # Estado de validación
        validacion = resultado.get("validation", {})
        print("\nValidación:", "Correcta" if validacion.get("valid") else "Con errores")

    print("\n" + "=" * 70)
    print("CONSULTA DE DESTINOS FINALIZADA")
    print("=" * 70)


if __name__ == "__main__":
    mostrar_destinos()
