
""" Genera embeddings para documentos, destinos, características y evidencias
    El modelo se carga una sola vez y se reutiliza durante toda la ejecución """

import argparse
import hashlib
from datetime import datetime, timezone
from pathlib import Path

from pipeline.embeddings.config import BATCH_SIZE
from pipeline.embeddings.model_loader import load_ml02_model
from pipeline.embeddings.text_builder import (
    EmbeddingInput,
    build_document_artifact,
    build_destination_inputs,
    build_feature_inputs,
    build_evidence_inputs,
)
from pipeline.embeddings.batch_generator import generate_embedding_batches
from pipeline.embeddings.embedding_store import (
    EmbeddingStore,
    build_document_metadata,
    build_destination_metadata,
    EMBEDDINGS_DIR,
)
from pipeline.embeddings.load_artifacts import load_artifacts


# ============================================================
# CONFIGURACIÓN
# ============================================================

DATASET_NAMES = (
    "documents",
    "destinations",
    "features",
    "evidence",
)

TEST_OUTPUT_DIR = EMBEDDINGS_DIR.parent / "ml02_tests"


# ============================================================
# ARGUMENTOS
# ============================================================

def parse_arguments():

    parser = argparse.ArgumentParser(
        description="Generación de embeddings mediante ML-02."
    )

    parser.add_argument(
        "--max-batches",
        type=int,
        default=None,
        help=(
            "Detiene la ejecución después de N lotes, "
            "sin finalizar el almacenamiento."
        ),
    )

    parser.add_argument(
        "--dataset",
        choices=[
            "documents",
            "destinations",
            "features",
            "evidence",
            "all",
        ],
        default="all",
        help="Conjunto que se procesará.",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=BATCH_SIZE,
        help=f"Tamaño de lote. Predeterminado: {BATCH_SIZE}.",
    )

    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Dispositivo para SentenceTransformer, por ejemplo cpu o cuda.",
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limita la cantidad de registros para pruebas.",
    )

    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="No permite reanudar un procesamiento anterior.",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directorio base alternativo para guardar los resultados.",
    )

    return parser.parse_args()


# ============================================================
# CONSTRUCCIÓN DE ENTRADAS
# ============================================================

def build_dataset_inputs(dataset_name):
    """Prepara únicamente el conjunto solicitado."""

    if dataset_name == "documents":
        return build_document_artifact()

    artifacts = load_artifacts()

    if dataset_name == "destinations":
        data, skipped = build_destination_inputs(
            artifacts.destinations
        )

    elif dataset_name == "features":
        data, skipped = build_feature_inputs(
            artifacts.features
        )

    elif dataset_name == "evidence":
        data, skipped = build_evidence_inputs(
            artifacts.evidence
        )

    else:
        raise ValueError(
            f"Conjunto desconocido: {dataset_name}"
        )

    print(
        f"Registros omitidos por texto vacío: {skipped:,}"
    )

    return data


def limit_dataset(data, limit):
    """Crea una entrada reducida para pruebas."""

    if limit is None:
        return data

    if limit <= 0:
        raise ValueError("--limit debe ser mayor que cero.")

    limit = min(limit, len(data.ids))

    return EmbeddingInput(
        ids=data.ids[:limit],
        texts=data.texts[:limit],
        metadata=data.metadata[:limit],
    )


# ============================================================
# METADATOS
# ============================================================

def build_test_metadata(config, data, dataset_name):
    """Metadatos para pruebas que no representan entregas oficiales."""

    digest = hashlib.sha256()

    for identifier, text in zip(data.ids, data.texts):
        digest.update(str(identifier).encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(text).encode("utf-8"))
        digest.update(b"\0")

    return {
        "model_name": config["model_name"],
        "model_id": config["model_id"],
        "dim": int(config["dimension"]),
        "normalized": config["normalized"],
        "metric": config["metric"],
        "dataset_name": dataset_name,
        "n_vectors": len(data.ids),
        "input_hash": digest.hexdigest(),
        "created_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "standin": False,
        "test_run": True,
        "notes": (
            "Resultado de prueba limitada de ML-02. "
            "No constituye una entrega oficial."
        ),
    }


def build_dataset_metadata(dataset_name, config, data, is_test):
    """Selecciona los metadatos correspondientes al conjunto."""

    if is_test:
        return build_test_metadata(
            config,
            data,
            dataset_name,
        )

    if dataset_name == "documents":
        return build_document_metadata(
            config,
            data,
        )

    if dataset_name == "destinations":
        return build_destination_metadata(
            config,
            data,
        )

    return build_test_metadata(
        config,
        data,
        dataset_name,
    ) | {
        "test_run": False,
        "notes": (
            f"Embeddings de {dataset_name} generados por ML-02."
        ),
    }


# ============================================================
# RUTAS
# ============================================================

def get_output_directory(dataset_name, args, is_test):
    """Determina el directorio de salida."""

    if args.output_dir is not None:
        base_dir = args.output_dir

    elif is_test:
        base_dir = TEST_OUTPUT_DIR

    else:
        base_dir = EMBEDDINGS_DIR

    return base_dir / dataset_name


# ============================================================
# PROCESAMIENTO
# ============================================================

def process_dataset(
    dataset_name,
    model,
    config,
    args,
):
    """Genera y almacena los embeddings de un conjunto."""

    print("\n" + "=" * 70)
    print(f"PROCESANDO: {dataset_name.upper()}")
    print("=" * 70)

    # 1. Preparar los datos.
    data = build_dataset_inputs(dataset_name)

    if not data.ids:
        raise ValueError(
            f"No hay registros válidos para {dataset_name}."
        )

    original_count = len(data.ids)

    is_test = args.limit is not None

    data = limit_dataset(data, args.limit)

    print(f"Registros preparados: {original_count:,}")
    print(f"Registros a procesar: {len(data.ids):,}")
    print(f"Tamaño del lote: {args.batch_size}")

    # 2. Configurar almacenamiento.
    output_dir = get_output_directory(
        dataset_name,
        args,
        is_test,
    )

    store = EmbeddingStore(
        dataset_name=dataset_name,
        data=data,
        config=config,
        output_dir=output_dir,
        batch_size=args.batch_size,
    )

    # 3. Abrir o reanudar.
    start_index = store.open(
        resume=not args.no_resume
    )

    # 4. Generar solamente los lotes pendientes.
    if start_index < len(data.ids):

        remaining_data = EmbeddingInput(
            ids=data.ids[start_index:],
            texts=data.texts[start_index:],
            metadata=data.metadata[start_index:],
        )

        generator = generate_embedding_batches(
            model=model,
            config=config,
            data=remaining_data,
            batch_size=args.batch_size,
        )

        processed = start_index
        batches_processed = 0

        for batch in generator:

            store.write_batch(
                start=processed,
                batch=batch,
            )

            processed += len(batch.ids)
            batches_processed += 1

            percentage = (
                processed / len(data.ids)
            ) * 100

            print(
                f"\rProgreso: {processed:,}/{len(data.ids):,} "
                f"({percentage:.2f}%)",
                end="",
                flush=True,
            )

            if (
                args.max_batches is not None
                and batches_processed >= args.max_batches
                and processed < len(data.ids)
            ):
                print("\n\nEjecución pausada intencionalmente.")
                print(
                    f"Vectores almacenados: "
                    f"{processed}/{len(data.ids)}"
                )
                print(
                    "El almacenamiento temporal se conserva "
                    "para reanudar."
                )

                return False

        print()

    else:
        print("El conjunto ya está completamente procesado.")

    # 5. Construir metadatos.
    metadata = build_dataset_metadata(
        dataset_name,
        config,
        data,
        is_test,
    )

    # 6. Publicar artefactos.
    store.finalize(metadata)

    # 7. Validar entregas oficiales.
    if not is_test and dataset_name in {
        "documents",
        "destinations",
    }:

        from pipeline.embeddings.check_embeddings import (
            check_embeddings_contract,
            check_destination_embeddings_contract,
        )

        if dataset_name == "documents":
            valid = check_embeddings_contract(
                target_dir=output_dir,
            )

        else:
            valid = check_destination_embeddings_contract(
                target_dir=output_dir,
            )

        if not valid:
            raise RuntimeError(
                f"El contrato de {dataset_name} no fue aprobado."
            )

    print(
        f"\nConjunto {dataset_name} completado correctamente."
    )

    print(f"Directorio: {output_dir}")

    return True


# ============================================================
# EJECUTOR PRINCIPAL
# ============================================================

def main():

    args = parse_arguments()

    # Validar argumentos antes de cargar el modelo.
    if args.batch_size <= 0:
        raise ValueError(
            "--batch-size debe ser mayor que cero."
        )

    if args.limit is not None and args.limit <= 0:
        raise ValueError(
            "--limit debe ser mayor que cero."
        )

    if args.max_batches is not None and args.max_batches <= 0:
        raise ValueError(
            "--max-batches debe ser mayor que cero."
        )

    if (
        args.output_dir is not None
        and args.dataset == "all"
    ):
        raise ValueError(
            "--output-dir requiere seleccionar un único conjunto."
        )

    datasets = (
        DATASET_NAMES
        if args.dataset == "all"
        else (args.dataset,)
    )

    print("\n" + "=" * 70)
    print("EJECUTOR ML-02")
    print("=" * 70)

    print("Conjuntos:", ", ".join(datasets))
    print("Batch size:", args.batch_size)
    print("Dispositivo:", args.device or "automático")
    print("Límite:", args.limit or "sin límite")
    print("Máximo de lotes:", args.max_batches or "sin límite")

    # El modelo se carga una sola vez.
    model, config = load_ml02_model(
        device=args.device
    )

    print("\nModelo listo para generar embeddings.")

    for dataset_name in datasets:

        completed = process_dataset(
            dataset_name=dataset_name,
            model=model,
            config=config,
            args=args,
        )

        if completed is False:
            print(
                "\nML-02 PAUSADO. Puedes reanudar con el "
                "mismo comando sin --max-batches."
            )
            return

    print("\n" + "=" * 70)
    print("ML-02 FINALIZADO")
    print("=" * 70)


if __name__ == "__main__":
    main()


"""(uni) ruve1@RUVELAPTOP:/mnt/c/Users/ruve1/Desktop/Abi/Universidad/7mo_semestre/Grandes_Volumenes_Datos/proyecto3$ python -m pipeline.ml02.run_ml02 --dataset all

======================================================================
EJECUTOR ML-02
======================================================================
Conjuntos: documents, destinations, features, evidence
Batch size: 32
Dispositivo: automático
Límite: sin límite
Máximo de lotes: sin límite

=================================================================
CARGANDO MODELO PARA ML-02
=================================================================
Modelo: multilingual_e5_small
Identificador: intfloat/multilingual-e5-small
Dimensión esperada: 384
Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.
Loading weights: 100%|████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 199/199 [00:00<00:00, 474.17it/s]
Dimensión comprobada: 384
Modelo cargado correctamente.

Modelo listo para generar embeddings.

======================================================================
PROCESANDO: DOCUMENTS
======================================================================

=================================================================
DOCUMENTOS PREPARADOS PARA ML-02
=================================================================
Registros originales: 207,834
Documentos válidos: 207,834
Documentos omitidos: 0
Campo textual: embedding_text
Registros preparados: 207,834
Registros a procesar: 207,834
Tamaño del lote: 32
Nuevo almacenamiento: documents
Progreso: 37,184/207,834 (17.89%)^[[9;34R

Progreso: 207,834/207,834 (100.00%)
Embeddings finalizados: /mnt/c/Users/ruve1/Desktop/Abi/Universidad/7mo_semestre/Grandes_Volumenes_Datos/proyecto3/artifacts/embeddings/documents/vectors.npy
EMBEDDINGS: verificando contrato en /mnt/c/Users/ruve1/Desktop/Abi/Universidad/7mo_semestre/Grandes_Volumenes_Datos/proyecto3/artifacts/embeddings/documents
EMBEDDINGS: meta.json valido (modelo: multilingual_e5_small, dim: 384)
EMBEDDINGS: matriz valida con forma (207834, 384) float32
EMBEDDINGS: alineacion criptografica confirmada (docs_hash: b3da599c3de2b08fd4685638ba7352431b3cb987)
EMBEDDINGS: alineacion de textos confirmada (texts_hash: 6589c2d83b4135fef5a59a00e059fc3c918b526f)
EMBEDDINGS: contrato aprobado

Conjunto documents completado correctamente.
Directorio: /mnt/c/Users/ruve1/Desktop/Abi/Universidad/7mo_semestre/Grandes_Volumenes_Datos/proyecto3/artifacts/embeddings/documents

======================================================================
PROCESANDO: DESTINATIONS
======================================================================
Registros omitidos por texto vacío: 0
Registros preparados: 40
Registros a procesar: 40
Tamaño del lote: 32
Nuevo almacenamiento: destinations
Progreso: 40/40 (100.00%)
Embeddings finalizados: /mnt/c/Users/ruve1/Desktop/Abi/Universidad/7mo_semestre/Grandes_Volumenes_Datos/proyecto3/artifacts/embeddings/destinations/town_vectors.npy
DESTINATION EMBEDDINGS: verificando contrato en /mnt/c/Users/ruve1/Desktop/Abi/Universidad/7mo_semestre/Grandes_Volumenes_Datos/proyecto3/artifacts/embeddings/destinations
DESTINATION EMBEDDINGS: alineacion criptografica confirmada (498817fe10d5fe45bdeb662ff9007fbf695c930c61a81e967ac786abd22aec81)
DESTINATION EMBEDDINGS: contrato aprobado

Conjunto destinations completado correctamente.
Directorio: /mnt/c/Users/ruve1/Desktop/Abi/Universidad/7mo_semestre/Grandes_Volumenes_Datos/proyecto3/artifacts/embeddings/destinations

======================================================================
PROCESANDO: FEATURES
======================================================================
Registros omitidos por texto vacío: 0
Registros preparados: 1,360
Registros a procesar: 1,360
Tamaño del lote: 32
Nuevo almacenamiento: features
Progreso: 1,360/1,360 (100.00%)
Embeddings finalizados: /mnt/c/Users/ruve1/Desktop/Abi/Universidad/7mo_semestre/Grandes_Volumenes_Datos/proyecto3/artifacts/embeddings/features/vectors.npy

Conjunto features completado correctamente.
Directorio: /mnt/c/Users/ruve1/Desktop/Abi/Universidad/7mo_semestre/Grandes_Volumenes_Datos/proyecto3/artifacts/embeddings/features

======================================================================
PROCESANDO: EVIDENCE
======================================================================
Registros omitidos por texto vacío: 0
Registros preparados: 5,184
Registros a procesar: 5,184
Tamaño del lote: 32
Nuevo almacenamiento: evidence
Progreso: 5,184/5,184 (100.00%)
Embeddings finalizados: /mnt/c/Users/ruve1/Desktop/Abi/Universidad/7mo_semestre/Grandes_Volumenes_Datos/proyecto3/artifacts/embeddings/evidence/vectors.npy

Conjunto evidence completado correctamente.
Directorio: /mnt/c/Users/ruve1/Desktop/Abi/Universidad/7mo_semestre/Grandes_Volumenes_Datos/proyecto3/artifacts/embeddings/evidence

======================================================================
ML-02 FINALIZADO
======================================================================"""