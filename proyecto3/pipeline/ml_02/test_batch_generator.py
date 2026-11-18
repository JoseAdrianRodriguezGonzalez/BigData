
from pipeline.embeddings.text_builder import build_document_artifact
from pipeline.embeddings.batch_generator import generate_single_batch


def main():

    # Preparamos únicamente los documentos.
    documents = build_document_artifact()

    # Seleccionamos cinco registros para la prueba.
    test_data = type(documents)(
        ids=documents.ids[:5],
        texts=documents.texts[:5],
        metadata=documents.metadata[:5],
    )

    batch = generate_single_batch(
        data=test_data,
        batch_size=5,
    )

    if batch is None:
        raise RuntimeError("No se generó ningún embedding.")

    print("\n" + "=" * 65)
    print("PRUEBA DE GENERACIÓN DE EMBEDDINGS")
    print("=" * 65)

    print("Cantidad de vectores:", len(batch.ids))
    print("Forma:", batch.vectors.shape)
    print("Tipo:", batch.vectors.dtype)
    print("Primer ID:", batch.ids[0])
    print(
        "Norma del primer vector:",
        float((batch.vectors[0] ** 2).sum() ** 0.5)
    )

    print("\nPrueba completada.")


if __name__ == "__main__":
    main()
