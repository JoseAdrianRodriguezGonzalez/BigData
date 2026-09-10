import argparse
import json
import os

import pandas as pd

from engine import train_val_test_split, ModelTuner, get_models_for_dataset
from models import MODEL_REGISTRY
from preprocessing.samplers import balanced_sampling


def parse_args():
    parser = argparse.ArgumentParser(
        description="Optimización de hiperparámetros con Optuna."
    )

    parser.add_argument(
        "--data_path",
        type=str,
        required=True,
        help="Ruta al archivo CSV o Parquet procesado."
    )

    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        choices=["epsilon", "higgs", "kdd", "rlcp"],
        help="Nombre del dataset."
    )

    parser.add_argument(
        "--target_col",
        type=str,
        required=True,
        help="Nombre de la columna objetivo."
    )

    parser.add_argument(
        "--n_trials",
        type=int,
        default=20,
        help="Número de trials de Optuna por modelo."
    )

    parser.add_argument(
        "--tuning_fraction",
        type=float,
        default=0.10,
        help="Fracción del train utilizada para tuning."
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        default="artifacts/tuning",
        help="Directorio para guardar los mejores parámetros."
    )

    return parser.parse_args()


def load_dataset(file_path: str) -> pd.DataFrame:

    if file_path.endswith(".parquet"):
        return pd.read_parquet(file_path)

    return pd.read_csv(file_path)

import pyarrow.parquet as pq
import pandas as pd


def load_epsilon_tuning_data(
    file_path,
    target_col,
    n_train=30_000,
    n_val=30_000,
    batch_size=10_000,
    random_state=42,
):

    parquet_file = pq.ParquetFile(file_path)

    train_parts = []
    val_parts = []

    train_remaining = n_train
    val_remaining = n_val

    for batch in parquet_file.iter_batches(
        batch_size=batch_size
    ):

        df = batch.to_pandas()

        # Mezclar el batch
        df = df.sample(
            frac=1,
            random_state=random_state
        )

        if train_remaining > 0:

            n = min(
                train_remaining,
                len(df)
            )

            train_parts.append(
                df.iloc[:n]
            )

            train_remaining -= n

            df = df.iloc[n:]


        if val_remaining > 0 and len(df) > 0:

            n = min(
                val_remaining,
                len(df)
            )

            val_parts.append(
                df.iloc[:n]
            )

            val_remaining -= n


        if (
            train_remaining <= 0
            and val_remaining <= 0
        ):
            break


    train_df = pd.concat(
        train_parts,
        ignore_index=True
    )

    val_df = pd.concat(
        val_parts,
        ignore_index=True
    )

    X_train = train_df.drop(
        columns=[target_col]
    )

    y_train = train_df[target_col]

    X_val = val_df.drop(
        columns=[target_col]
    )

    y_val = val_df[target_col]

    return (
        X_train,
        y_train,
        X_val,
        y_val,
    )
import numpy as np


def epsilon_inputs_to_numpy(series):

    X = np.stack(
        series.to_numpy()
    )

    if X.ndim == 3 and X.shape[-1] == 1:
        X = X.squeeze(-1)

    return X.astype(
        np.float32,
        copy=False
    )
def epsilon_pipeline(args):

    print("\n--- Pipeline especial para EPSILON ---")

    # ============================================================
    # LOAD / STREAM
    # ============================================================

    # Leer Parquet por batches
    # Construir los subconjuntos necesarios
    # SIN cargar todo Epsilon en memoria.


    # ============================================================
    # TRAIN / VALIDATION
    # ============================================================
    
    X_tune, y_tune, X_val, y_val = (
        load_epsilon_tuning_data(
            args.data_path,
            args.target_col,
            n_train=30_000,
            n_val=30_000,
            batch_size=10_000,
        )
    )
    # Construir:
    #
    # X_tune
    # y_tune
    # X_val
    # y_val
    #
    # mediante procesamiento por batches.


    X_tune = epsilon_inputs_to_numpy(
        X_tune["inputs"]
    )

    y_tune =  y_tune.to_numpy()
    # ============================================================
    # MODELOS
    # ============================================================

    target_models = get_models_for_dataset(
        args.dataset
    )

    print(
        f"\nModelos a optimizar: {target_models}"
    )

    summary_results = {}


    # ============================================================
    # TUNING
    # ============================================================

    for model_name in target_models:

        if model_name not in MODEL_REGISTRY:

            print(
                f"Saltando {model_name}, "
                f"no registrado en MODEL_REGISTRY."
            )

            continue


        print(
            f"\n>>> Optimizando "
            f"{model_name.upper()} "
            f"({args.n_trials} trials)..."
        )


        wrapper = MODEL_REGISTRY[
            model_name
        ]()

        tuner = ModelTuner(
            model_wrapper=wrapper
        )
      

        result = tuner.tune(
            X_train=X_tune,
            y_train=y_tune,
            X_val=X_val,
            y_val=y_val,
            n_trials=args.n_trials
        )


        print(
            f"\nMejor Macro-F1 validation: "
            f"{result['best_score']:.4f}"
        )

        print(
            f"Mejores parámetros: "
            f"{result['best_params']}"
        )


        summary_results[model_name] = {
            "best_f1_macro": result["best_score"],
            "best_params": result["best_params"],
            "tuning_samples": len(X_tune),
            "validation_samples": len(X_val),
        }


    save_results(
        summary_results,
        args
    )
def save_results(summary_results, args):

    output_file = os.path.join(
        args.output_dir,
        f"{args.dataset}_best_params.json"
    )

    with open(output_file, "w") as f:

        json.dump(
            summary_results,
            f,
            indent=4
        )

    print(
        f"\nResultados guardados en:"
        f"\n{output_file}"
    )


def standard_pipeline(args):


    # ============================================================
    # LOAD
    # ============================================================

    df = load_dataset(args.data_path)

    print(f"Dataset: {df.shape}")

    X = df.drop(columns=[args.target_col])
    y = df[args.target_col]


    # ============================================================
    # TRAIN / VALIDATION / TEST
    # ============================================================

    X_train, X_val, X_test, y_train, y_val, y_test = (
        train_val_test_split(X, y)
    )

    print(
        f"\nInstancias:"
        f"\n  Train: {len(X_train):,}"
        f"\n  Val:   {len(X_val):,}"
        f"\n  Test:  {len(X_test):,}"
    )


    # ============================================================
    # MODELOS
    # ============================================================

    target_models = get_models_for_dataset(
        args.dataset
    )

    print(
        f"\nModelos a optimizar: {target_models}"
    )


    summary_results = {}


    # ============================================================
    # TUNING
    # ============================================================

    for model_name in target_models:

        if model_name not in MODEL_REGISTRY:

            print(
                f"Saltando {model_name}, "
                f"no registrado en MODEL_REGISTRY."
            )

            continue


        print(
            f"\n>>> Optimizando "
            f"{model_name.upper()} "
            f"({args.n_trials} trials)..."
        )


        # --------------------------------------------------------
        # Crear conjunto de tuning
        # --------------------------------------------------------

        train_data = X_train.copy()

        train_data[args.target_col] = (
            y_train.values
        )


        tuning_data = balanced_sampling(
            train_data,
            frac=args.tuning_fraction,
            target_col=args.target_col,
            random_state=42
        )


        X_tune = tuning_data.drop(
            columns=[args.target_col]
        )

        y_tune = tuning_data[args.target_col]


        print(
            f"Train completo: {len(X_train):,}"
        )

        print(
            f"Train tuning:  {len(X_tune):,}"
        )


        # --------------------------------------------------------
        # Tuner
        # --------------------------------------------------------

        wrapper = MODEL_REGISTRY[
            model_name
        ]()

        tuner = ModelTuner(
            model_wrapper=wrapper
        )


        # IMPORTANTE:
        # ahora el tuner recibe validation explícitamente
        result = tuner.tune(
            X_train=X_tune,
            y_train=y_tune,
            X_val=X_val,
            y_val=y_val,
            n_trials=args.n_trials
        )


        print(
            f"\nMejor Macro-F1 validation: "
            f"{result['best_score']:.4f}"
        )

        print(
            f"Mejores parámetros: "
            f"{result['best_params']}"
        )


        summary_results[model_name] = {

            "best_f1_macro": result[
                "best_score"
            ],

            "best_params": result[
                "best_params"
            ],

            "tuning_fraction": (
                args.tuning_fraction
            ),

            "tuning_samples": len(X_tune),

            "validation_samples": len(X_val)
        }


    # ============================================================
    # GUARDAR RESULTADOS
    # ============================================================

    output_file = os.path.join(
        args.output_dir,
        f"{args.dataset}_best_params.json"
    )


    with open(output_file, "w") as f:

        json.dump(
            summary_results,
            f,
            indent=4
        )


    print(
        f"\nResultados guardados en:"
        f"\n{output_file}"
    )



def main():

    args = parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    print(
        f"\n--- Iniciando Tuning para "
        f"{args.dataset.upper()} ---"
    )

    if args.dataset == "epsilon":
        epsilon_pipeline(args)

    else:
        standard_pipeline(args)


if __name__ == "__main__":
    main()



'''
ejemplo de ejecucion

python run_tuning.py --data_path data/KDD/sampling_20_cleaned.csv --dataset kdd --target_col label --n_trials 20

'''
