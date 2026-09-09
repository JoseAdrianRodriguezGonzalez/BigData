import argparse
import json
import os
import pandas as pd

from engine import train_val_test_split, ModelTuner, get_models_for_dataset
from models import MODEL_REGISTRY


def parse_args():
    parser = argparse.ArgumentParser(description="Optimizacion de hiperparametros con Optuna.")
    parser.add_argument("--data_path", type=str, required=True, help="Ruta al archivo CSV o Parquet procesado.")
    parser.add_argument("--dataset", type=str, required=True, choices=["epsilon", "higgs", "kdd", "rlcp"], help="Nombre del dataset.")
    parser.add_argument("--target_col", type=str, required=True, help="Nombre de la columna objetivo.")
    parser.add_argument("--n_trials", type=int, default=30, help="Número de iteraciones de busqueda por modelo.")
    parser.add_argument("--output_dir", type=str, default="artifacts/tuning", help="Directorio para guardar los mejores parametros.")
    return parser.parse_args()


def load_dataset(file_path: str) -> pd.DataFrame:
    if file_path.endswith(".parquet"):
        return pd.read_parquet(file_path)
    return pd.read_csv(file_path)


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    print(f"\n--- Iniciando Tuning para el Dataset: {args.dataset.upper()} ---")
    df = load_dataset(args.data_path)
    
    X = df.drop(columns=[args.target_col])
    y = df[args.target_col]

    # Partición estratificada 70/10/20
    X_train, X_val, X_test, y_train, y_val, y_test = train_val_test_split(X, y)
    print(f"Instancias -> Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")

    target_models = get_models_for_dataset(args.dataset)
    print(f"Modelos a optimizar: {target_models}")

    summary_results = {}

    for model_name in target_models:
        if model_name not in MODEL_REGISTRY:
            print(f"Saltando {model_name}, no registrado en MODEL_REGISTRY.")
            continue

        print(f"\n>>> Optimizando {model_name.upper()} ({args.n_trials} trials)...")
        wrapper = MODEL_REGISTRY[model_name]()
        tuner = ModelTuner(model_wrapper=wrapper)
        
        # El tuner realiza validacion cruzada estratificada sobre el 70% de train
        result = tuner.tune(X_train, y_train, n_trials=args.n_trials)

        print(f"Mejor F1-weighted: {result['best_score']:.4f}")
        print(f"Mejores parámetros: {result['best_params']}")

        summary_results[model_name] = {
            "best_f1_cv": result["best_score"],
            "best_params": result["best_params"]
        }

    output_file = os.path.join(args.output_dir, f"{args.dataset}_best_params.json")
    with open(output_file, "w") as f:
        json.dump(summary_results, f, indent=4)

    print(f"\nResultados guardados en: {output_file}")


if __name__ == "__main__":
    main()

'''
ejemplo de ejecucion

python run_tuning.py --data_path data/KDD/sampling_20_cleaned.csv --dataset kdd --target_col label --n_trials 20

'''
