from pipeline.embeddings.model_loader import load_ml02_model


def main():
    model, config = load_ml02_model()

    print("\n" + "=" * 65)
    print("PRUEBA DE ML-02")
    print("=" * 65)

    print("Modelo:", config["model_name"])
    print("Dimensión:", model.get_embedding_dimension())

    test_text = "passage: Este es un texto de prueba."

    embedding = model.encode(
        [test_text],
        normalize_embeddings=config["normalized"],
        convert_to_numpy=True,
    )

    print("Forma del embedding:", embedding.shape)
    print("Tipo de dato:", embedding.dtype)


if __name__ == "__main__":
    main()