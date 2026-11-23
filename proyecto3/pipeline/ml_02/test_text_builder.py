
from pipeline.embeddings.text_builder import build_all_inputs


def main():

    data = build_all_inputs()

    print("\n" + "=" * 65)
    print("MUESTRAS DE TEXTOS")
    print("=" * 65)

    samples = [
        ("DOCUMENTO", data.documents),
        ("DESTINO", data.destinations),
        ("CARACTERÍSTICA", data.features),
        ("EVIDENCIA", data.evidence),
    ]

    for name, artifact in samples:

        print(f"\n{name}")
        print("-" * 65)

        if artifact.ids:
            print("ID:", artifact.ids[0])
            print("Texto:", artifact.texts[0])
            print("Metadatos:", artifact.metadata[0])
        else:
            print("No hay registros disponibles.")


if __name__ == "__main__":
    main()
