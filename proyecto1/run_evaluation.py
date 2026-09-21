import argparse
import json
import os
import pandas as pd

from engine import train_val_test_split, ModelTrainer
from evaluation import compute_classification_metrics, run_scaling_benchmark, diagnose_bias_variance
from models import MODEL_REGISTRY
from utils import plot_learning_curves, plot_confusion_matrix, plot_roc_pr_curves


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluacion de modelos, escalamiento y curvas de aprendizaje.")
    parser.add_argument("--data_path", type=str, required=True, help="Ruta al archivo CSV o Parquet procesado.")
    parser.add_argument("--dataset", type=str, required=True, choices=["epsilon", "higgs", "kdd", "rlcp"], help="Nombre del dataset.")
    parser.add_argument("--target_col", type=str, required=True, help="Nombre de la columna objetivo.")
    parser.add_argument("--model", type=str, required=True, help="Nombre del modelo a evaluar (ej: randomforest, xgboost, svm).")
    parser.add_argument("--params_file", type=str, default=None, help="Archivo JSON con mejores hiperparametros (opcional).")
    parser.add_argument("--output_dir", type=str, default="reports", help="Directorio para guardar reportes y graficas.")
    return parser.parse_args()


def load_dataset(file_path: str) -> pd.DataFrame:
    if file_path.endswith(".parquet"):
        return pd.read_parquet(file_path)
    return pd.read_csv(file_path)


def main():
    args = parse_args()
    plots_dir = os.path.join(args.output_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)

    model_key = args.model.lower()
    if model_key not in MODEL_REGISTRY:
        raise ValueError(f"Modelo '{args.model}' no soportado. Opciones: {list(MODEL_REGISTRY.keys())}")

    print(f"\nIniciando Evaluacion y Escalamiento: {model_key.upper()} en {args.dataset.upper()} ---")
    df = load_dataset(args.data_path)
    X = df.drop(columns=[args.target_col])
    y = df[args.target_col]

    # Particion estratificada 70/10/20
    X_train, X_val, X_test, y_train, y_val, y_test = train_val_test_split(X, y)
# Duplicados exactos entre train y test
    feature_cols = X_train.columns


# ============================================================
# Eliminar duplicados entre TRAIN y TEST
# ============================================================


    train_hash = pd.util.hash_pandas_object(
        X_train[feature_cols],
        index=False
    )

    test_hash = pd.util.hash_pandas_object(
        X_test[feature_cols],
        index=False
    )

    train_hash_set = set(train_hash)

    duplicate_mask = test_hash.isin(train_hash_set)

    n_duplicates = duplicate_mask.sum()

    print("\nControl de duplicados TRAIN/TEST:")
    print(f"Duplicados encontrados en TEST: {n_duplicates:,}")

    if n_duplicates > 0:
        print(
            f"Porcentaje eliminado del TEST: "
            f"{100 * n_duplicates / len(X_test):.2f}%"
        )

        X_test = X_test.loc[~duplicate_mask].copy()
        y_test = y_test.loc[~duplicate_mask].copy()

    print(f"TEST después de eliminar duplicados: {len(X_test):,}")
    # Carga o inicializacion de parametros
    best_params = {}
    if args.params_file and os.path.exists(args.params_file):
        with open(args.params_file, "r") as f:
            all_params = json.load(f)
            best_params = all_params.get(model_key, {}).get("best_params", {})
        print(f"Cargados parametros optimizados desde {args.params_file}: {best_params}")
    else:
        print("No se proporciono archivo de parametros. Se usaran valores predeterminados o vacios para la construccion.")

    wrapper = MODEL_REGISTRY[model_key]()

    # 1. Benchmark de Escalamiento (Curvas de aprendizaje N = 100, 500, 1000, etc.)
    print("\n>>> Ejecutando pruebas de escalamiento y tiempos de computo...")
    scaling_df = run_scaling_benchmark(
        model_wrapper=wrapper,
        params=best_params,
        X_train_full=X_train,
        y_train_full=y_train,
        X_val=X_val,
        y_val=y_val
    )
    print("\nResultados del Escalamiento:")
    print(scaling_df.to_string(index=False))

    # Guardar CSV de escalabilidad
    scaling_csv = os.path.join(args.output_dir, f"{args.dataset}_{model_key}_scaling.csv")
    scaling_df.to_csv(scaling_csv, index=False)

    # Diagnostico de sesgo/varianza y saturacion
    diagnosis = diagnose_bias_variance(scaling_df)
    print("\nDiagnostico de Rendimiento / Saturacion:")
    for k, v in diagnosis.items():
        print(f"  - {k}: {v}")

    # 2. Generacion de Graficas de Aprendizaje
    curve_plot_path = os.path.join(plots_dir, f"{args.dataset}_{model_key}_learning_curve.png")
    plot_learning_curves(scaling_df, save_path=curve_plot_path)
    print(f"\nGráfica de curva de aprendizaje guardada en: {curve_plot_path}")

    # 3. Entrenamiento con todo el Train y Evaluacion sobre Test (20% no visto)
    print("\n>>> Entrenando modelo final con todo el set de Train (70%) y evaluando en Test (20%)...")
    trainer = ModelTrainer(model_wrapper=wrapper, params=best_params)
    fitted_model = trainer.train(X_train, y_train)

    test_metrics = compute_classification_metrics(fitted_model, X_test, y_test)
    print("\nReporte de Clasificacion en Conjunto de Test:")
    print(test_metrics["classification_report_text"])
    test_path = os.path.join(args.output_dir,f"{args.dataset}_{model_key}_table.csv")
    with open(test_path, "w", encoding="utf-8") as f:
        json.dump(test_metrics, f, indent=4, default=lambda x: x.tolist())
    # Grafica Matriz de Confusion
    cm_plot_path = os.path.join(plots_dir, f"{args.dataset}_{model_key}_confusion_matrix.png")
    plot_confusion_matrix(test_metrics["confusion_matrix"], save_path=cm_plot_path)

    # Graficas ROC / PR si aplica
    roc_plot_path = os.path.join(plots_dir, f"{args.dataset}_{model_key}_roc_pr.png")
    plot_roc_pr_curves(fitted_model, X_test, y_test, save_path=roc_plot_path)

    print(f"\nEvaluacion completa finalizada. Artefactos y graficas generados en: {args.output_dir}")


if __name__ == "__main__":
    main()

"""
ejemplo de ejecucion

python run_evaluation.py --data_path data/KDD/sampling_20_cleaned.csv --dataset kdd --target_col label --model randomforest --params_file artifacts/tuning/kdd_best_params.json

"""
