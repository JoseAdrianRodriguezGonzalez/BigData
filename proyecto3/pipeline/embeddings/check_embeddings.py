#verificador del contrato de entrega de embeddings
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from pipeline.preprocessing.documents.config import (
    OUTPUT_DESTINATIONS_PATH,
    OUTPUT_DOCS_PATH,
)
from pipeline.destination_profiles.profile_builder import compute_destinations_hash
from pipeline.preprocessing.documents.validate import validate_docs

OFFICIAL_DOCS_COUNT = 207834
OFFICIAL_DOCS_HASH = "b3da599c3de2b08fd4685638ba7352431b3cb987"
OFFICIAL_TEXTS_HASH = "6589c2d83b4135fef5a59a00e059fc3c918b526f"
OFFICIAL_DESTINATIONS_COUNT = 40

REQUIRED_META_KEYS = [
    "model_name",
    "dim",
    "normalized",
    "metric",
    "text_field",
    "docs_hash",
    "texts_hash",
    "n_vectors",
    "created_at",
    "standin",
    "notes",
]

REQUIRED_DESTINATION_META_KEYS = [
    "model_name",
    "dim",
    "normalized",
    "metric",
    "destinations_hash",
    "n_vectors",
    "created_at",
    "standin",
    "notes",
]

ALLOWED_METRICS = {"cosine", "dot", "euclidean"}


def check_embeddings_contract(
    target_dir: Path | str,
    docs_path: Path | str = OUTPUT_DOCS_PATH,
    expected_count: int = OFFICIAL_DOCS_COUNT,
    norm_atol: float = 1e-3,
    allow_standin: bool = False,
) -> bool:
    target_dir = Path(target_dir)
    docs_path = Path(docs_path)
    print(f"EMBEDDINGS: verificando contrato en {target_dir}")

    if not target_dir.exists():
        print(f"Error: directorio no existe {target_dir}")
        return False

    vectors_file = target_dir / "vectors.npy"
    meta_file = target_dir / "meta.json"

    if not vectors_file.exists():
        print(f"Error: falta vectors.npy en {target_dir}")
        return False

    if not meta_file.exists():
        print(f"Error: falta meta.json en {target_dir}")
        return False

    # 1. Validar claves requeridas en meta.json
    try:
        with open(meta_file, "r", encoding="utf-8") as f:
            meta = json.load(f)
    except Exception as e:
        print(f"Error: no se pudo parsear meta.json: {e}")
        return False

    missing_keys = [k for k in REQUIRED_META_KEYS if k not in meta]
    if missing_keys:
        print(f"Error: faltan claves requeridas en meta.json: {missing_keys}")
        return False

    # Validaciones semÃ¡nticas y de tipos en propiedades de meta.json
    if not isinstance(meta["model_name"], str) or len(meta["model_name"].strip()) == 0:
        print("Error: model_name debe ser una cadena no vacÃ­a")
        return False

    if type(meta["dim"]) is not int or meta["dim"] <= 0:
        print("Error: dim debe ser un entero positivo")
        return False

    if type(meta["n_vectors"]) is not int or meta["n_vectors"] != expected_count:
        print(
            f"Error: n_vectors ({meta['n_vectors']}) no coincide con el volumen esperado ({expected_count})"
        )
        return False

    if type(meta["normalized"]) is not bool:
        print("Error: normalized debe ser estrictamente de tipo booleano")
        return False

    if not isinstance(meta["metric"], str) or meta["metric"] not in ALLOWED_METRICS:
        print(
            f"Error: metric '{meta.get('metric')}' no admitida. Opciones: {ALLOWED_METRICS}"
        )
        return False

    if not isinstance(meta["text_field"], str) or len(meta["text_field"].strip()) == 0:
        print("Error: text_field debe ser una cadena no vacÃ­a")
        return False

    if not isinstance(meta["docs_hash"], str) or len(meta["docs_hash"]) != 40:
        print("Error: docs_hash debe ser un hash SHA-1 hexadecimal de 40 caracteres")
        return False

    if not isinstance(meta["texts_hash"], str) or len(meta["texts_hash"]) != 40:
        print("Error: texts_hash debe ser un hash SHA-1 hexadecimal de 40 caracteres")
        return False

    if type(meta["standin"]) is not bool:
        print("Error: standin debe ser estrictamente de tipo booleano")
        return False

    if meta["standin"] and not allow_standin:
        print("Error: embeddings marcados como standin=True no están permitidos (allow_standin=False)")
        return False

    try:
        datetime.fromisoformat(meta["created_at"])
    except Exception:
        print(
            f"Error: created_at '{meta['created_at']}' no tiene formato ISO 8601 vÃ¡lido"
        )
        return False

    if not isinstance(meta["notes"], str):
        print("Error: notes debe ser de tipo cadena")
        return False

    print(
        f"EMBEDDINGS: meta.json valido (modelo: {meta['model_name']}, dim: {meta['dim']})"
    )

    # 2. Validar estructura fÃ­sica de vectors.npy
    try:
        vectors = np.load(vectors_file, mmap_mode="r")
    except Exception as e:
        print(f"Error: no se pudo cargar vectors.npy: {e}")
        return False

    if vectors.ndim != 2:
        print(f"Error: vectors.npy debe ser 2D, encontrada dimension {vectors.ndim}")
        return False

    n_rows, dim = vectors.shape
    if dim != meta["dim"]:
        print(
            f"Error: discrepancia dimension: vectors.npy {dim}, meta.json {meta['dim']}"
        )
        return False

    if n_rows != expected_count:
        print(
            f"Error: discrepancia filas: vectors.npy {n_rows}, esperado {expected_count}"
        )
        return False

    # VerificaciÃ³n estricta de tipo float32 sin downcasting silencioso
    if vectors.dtype != np.float32:
        print(
            f"Error: tipo de dato debe ser estrictamente float32, encontrado {vectors.dtype}"
        )
        return False

    print(f"EMBEDDINGS: matriz valida con forma ({n_rows}, {dim}) float32")

    # 3. Validar ausencia de NaN e Inf y normalizaciÃ³n en toda la matriz por bloques
    chunk_size = 50000
    is_normalized = meta["normalized"]

    for start in range(0, n_rows, chunk_size):
        end = min(start + chunk_size, n_rows)
        chunk = np.array(vectors[start:end])

        if np.isnan(chunk).any():
            print(f"Error: valores NaN detectados en el bloque de filas {start}:{end}")
            return False

        if np.isinf(chunk).any():
            print(
                f"Error: valores infinitos detectados en el bloque de filas {start}:{end}"
            )
            return False

        if is_normalized:
            norms = np.linalg.norm(chunk, axis=1)
            if not np.allclose(norms, 1.0, atol=norm_atol):
                print(
                    f"Error: normas L2 fuera de tolerancia ({norm_atol}) en bloque {start}:{end}"
                )
                return False

    # 4. Validar contra el archivo de documentos
    if not docs_path.exists():
        print(
            f"Error: documento de referencia no encontrado en {docs_path}. ValidaciÃ³n criptogrÃ¡fica bloqueada."
        )
        return False

    try:
        df_docs = pd.read_parquet(docs_path)
    except Exception as e:
        print(f"Error al leer {docs_path}: {e}")
        return False

    try:
        validate_docs(df_docs, expected_count=expected_count)
    except Exception as e:
        print(f"Error de validaciÃ³n del dataset de documentos: {e}")
        return False

    text_col = meta["text_field"]
    if text_col not in df_docs.columns:
        print(f"Error: columna text_field='{text_col}' no encontrada en {docs_path}")
        return False

    # Validar alineaciÃ³n criptogrÃ¡fica docs_hash
    real_docs_hash = hashlib.sha1(
        "".join(df_docs["doc_id"].tolist()).encode("utf-8")
    ).hexdigest()
    if meta["docs_hash"] != real_docs_hash:
        print(
            f"Error: docs_hash de meta.json ({meta['docs_hash']}) no coincide con documentos ({real_docs_hash})"
        )
        return False
    print(
        f"EMBEDDINGS: alineacion criptografica confirmada (docs_hash: {real_docs_hash})"
    )

    # Validar texts_hash
    real_texts_hash = hashlib.sha1(
        "".join(df_docs[text_col].tolist()).encode("utf-8")
    ).hexdigest()
    if meta["texts_hash"] != real_texts_hash:
        print(
            f"Error: texts_hash de meta.json ({meta['texts_hash']}) no coincide con textos reales ({real_texts_hash})"
        )
        return False
    print(
        f"EMBEDDINGS: alineacion de textos confirmada (texts_hash: {real_texts_hash})"
    )

    # Si estamos en modo de producciÃ³n oficial, verificar contra los hashes oficiales inmutables
    if expected_count == OFFICIAL_DOCS_COUNT:
        if real_docs_hash != OFFICIAL_DOCS_HASH:
            print(
                f"Error: docs_hash no coincide con el valor oficial inmutable de producciÃ³n ({OFFICIAL_DOCS_HASH})"
            )
            return False
        if real_texts_hash != OFFICIAL_TEXTS_HASH:
            print(
                f"Error: texts_hash no coincide con el valor oficial inmutable de producciÃ³n ({OFFICIAL_TEXTS_HASH})"
            )
            return False

    print("EMBEDDINGS: contrato aprobado")
    return True


def check_destination_embeddings_contract(
    target_dir: Path | str,
    destinations_path: Path | str = OUTPUT_DESTINATIONS_PATH,
    expected_count: int = OFFICIAL_DESTINATIONS_COUNT,
    norm_atol: float = 1e-3,
    allow_standin: bool = False,
) -> bool:
    # Valida el contrato de entrega para embeddings de los 40 Pueblos MÃ¡gicos (dependencia de Miembro 2)
    target_dir = Path(target_dir)
    destinations_path = Path(destinations_path)
    print(f"DESTINATION EMBEDDINGS: verificando contrato en {target_dir}")

    if not target_dir.exists():
        print(f"Error: directorio no existe {target_dir}")
        return False

    vectors_file = target_dir / "town_vectors.npy"
    meta_file = target_dir / "meta.json"

    if not vectors_file.exists():
        print(f"Error: falta town_vectors.npy en {target_dir}")
        return False

    if not meta_file.exists():
        print(f"Error: falta meta.json en {target_dir}")
        return False

    # 1. Validar claves requeridas en meta.json
    try:
        with open(meta_file, "r", encoding="utf-8") as f:
            meta = json.load(f)
    except Exception as e:
        print(f"Error: no se pudo parsear meta.json: {e}")
        return False

    missing_keys = [k for k in REQUIRED_DESTINATION_META_KEYS if k not in meta]
    if missing_keys:
        print(
            f"Error: faltan claves requeridas en meta.json de destinos: {missing_keys}"
        )
        return False

    if not isinstance(meta["model_name"], str) or len(meta["model_name"].strip()) == 0:
        print("Error: model_name debe ser una cadena no vacÃ­a")
        return False

    if type(meta["dim"]) is not int or meta["dim"] <= 0:
        print("Error: dim debe ser un entero positivo")
        return False

    if type(meta["n_vectors"]) is not int or meta["n_vectors"] != expected_count:
        print(
            f"Error: n_vectors ({meta['n_vectors']}) no coincide con el volumen esperado ({expected_count})"
        )
        return False

    if type(meta["normalized"]) is not bool:
        print("Error: normalized debe ser estrictamente de tipo booleano")
        return False

    if not isinstance(meta["metric"], str) or meta["metric"] not in ALLOWED_METRICS:
        print(
            f"Error: metric '{meta.get('metric')}' no admitida. Opciones: {ALLOWED_METRICS}"
        )
        return False

    if (
        not isinstance(meta["destinations_hash"], str)
        or len(meta["destinations_hash"]) != 64
    ):
        print(
            "Error: destinations_hash debe ser un hash SHA-256 hexadecimal de 64 caracteres"
        )
        return False

    if "standin" not in meta or type(meta["standin"]) is not bool:
        print("Error: standin debe ser estrictamente de tipo booleano en meta.json")
        return False

    if meta["standin"] and not allow_standin:
        print("Error: embeddings de destino standin=True no están permitidos (allow_standin=False)")
        return False

    if "destination_ids" not in meta or not isinstance(meta["destination_ids"], list):
        print("Error: destination_ids es obligatorio en meta.json y debe ser una lista de identificadores canónicos")
        return False

    d_ids = meta["destination_ids"]
    if len(d_ids) != expected_count:
        print(f"Error: destination_ids en meta.json debe ser una lista de {expected_count} identificadores")
        return False

    if len(set(d_ids)) != len(d_ids):
        print("Error: destination_ids contiene identificadores duplicados")
        return False

    # 2. Cargar y verificar matriz de vectores
    try:
        vectors = np.load(vectors_file)
    except Exception as e:
        print(f"Error al cargar town_vectors.npy: {e}")
        return False

    if vectors.dtype != np.float32:
        print(
            f"Error: tipo de dato incompatible en town_vectors.npy: {vectors.dtype}. Requiere float32"
        )
        return False

    if vectors.ndim != 2:
        print(f"Error: town_vectors.npy debe ser 2D, encontrado ndim={vectors.ndim}")
        return False

    if vectors.shape[0] != expected_count:
        print(
            f"Error: cantidad de vectores incorrecta ({vectors.shape[0]}), se esperaban {expected_count}"
        )
        return False

    if vectors.shape[1] != meta["dim"]:
        print(
            f"Error: dimension en vectors ({vectors.shape[1]}) no coincide con meta.json ({meta['dim']})"
        )
        return False

    if np.isnan(vectors).any() or np.isinf(vectors).any():
        print("Error: town_vectors.npy contiene valores NaN o infinitos")
        return False

    if meta["normalized"]:
        norms = np.linalg.norm(vectors, axis=1)
        max_dev = np.max(np.abs(norms - 1.0))
        if max_dev > norm_atol:
            print(
                f"Error: vectores no cumplen norma unitaria (max desviaciÃ³n: {max_dev:.6f})"
            )
            return False

    # 3. Validar alineación criptográfica con destinations_path
    if destinations_path.exists():
        df_dest = pd.read_parquet(destinations_path)
        real_dest_hash = compute_destinations_hash(df_dest)
        if meta["destinations_hash"] != real_dest_hash:
            print(
                f"Error: destinations_hash de meta.json ({meta['destinations_hash']}) "
                f"no coincide con los perfiles reales ({real_dest_hash})"
            )
            return False

        real_ids = df_dest["destination_id"].tolist()
        if meta["destination_ids"] != real_ids:
            print("Error: destination_ids en meta.json no coincide con el orden exacto de destinations.parquet")
            return False

        print(
            f"DESTINATION EMBEDDINGS: alineacion criptografica confirmada ({real_dest_hash})"
        )
    else:
        if not allow_standin:
            print(
                f"Error: {destinations_path} no existe y es obligatorio para validar vectores de destino en producción (allow_standin=False)"
            )
            return False

    print("DESTINATION EMBEDDINGS: contrato aprobado")
    return True


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(
            "Uso: python -m pipeline.embeddings.check_embeddings [--destinations] <ruta_carpeta_embeddings>"
        )
        sys.exit(1)
    if sys.argv[1] == "--destinations":
        if len(sys.argv) < 3:
            print(
                "Uso: python -m pipeline.embeddings.check_embeddings --destinations <ruta_carpeta_embeddings>"
            )
            sys.exit(1)
        folder = sys.argv[2]
        success = check_destination_embeddings_contract(folder)
    else:
        folder = sys.argv[1]
        success = check_embeddings_contract(folder)
    sys.exit(0 if success else 1)
