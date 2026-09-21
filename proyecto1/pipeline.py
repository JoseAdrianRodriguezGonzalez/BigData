import os
import glob
import shutil
import logging
import json
import pandas as pd
import pyarrow.parquet as pq

#Preprocessing
from preprocessing.samplers import SAMPLING_METHODS
from preprocessing.cleaners import preprocess_csv
from preprocessing.explorers import explore_csv, explore_parquet
from preprocessing.sampler_models.models import logistic_model, FellegiSunterClassifier
from preprocessing.auditors import (
    audit_kdd, audit_higgs, audit_rlcp, audit_epsilon,
    audit_random, audit_balanced, audit_pattern, audit_hard_negative,
)
#Reduction
from reduction.loader import split_features_target, unpack_epsilon_inputs, list_available_samples, TARGET_COLUMNS
from reduction.linear_methods import run_pca, run_svd, run_lda, reconstruction_error
from reduction.nonlinear_methods import run_tsne, run_umap, MAX_RECOMMENDED_ROWS
from reduction.feature_selection import (
    correlation_analysis, anova_f_test, lasso_selection, boosting_importance,
)
from reduction.similarity_tests import distribution_similarity
from reduction.evaluator import evaluate_reduction
from reduction.visualizer import plot_2d_projection
from reduction.reporter import save_report, save_transformed_data, scatter_path

logging.basicConfig(level=logging.INFO, format='%(message)s')

SUPPORTED_DATASETS = ['KDD', 'HIGGS', 'RLCP', 'EPSILON']
BASE_PATH = os.path.join(os.getcwd(), "data")
CSV_FILENAMES = {"KDD": "kdd_complete.csv", "HIGGS": "HIGGS.csv.gz", "RLCP": "rlcp_complete.csv"}

#HIGGS dataset columns (no header in CSV)
HIGGS_COLUMNS = [
    "label", "lepton_pT", "lepton_eta", "lepton_phi",
    "missing_energy_magnitude", "missing_energy_phi",
    "jet1_pt", "jet1_eta", "jet1_phi", "jet1_b_tag",
    "jet2_pt", "jet2_eta", "jet2_phi", "jet2_b_tag",
    "jet3_pt", "jet3_eta", "jet3_phi", "jet3_b_tag",
    "jet4_pt", "jet4_eta", "jet4_phi", "jet4_b_tag",
    "m_jj", "m_jjj", "m_lv", "m_jlv", "m_bb", "m_wbb", "m_wwbb",
]

REDUCTION_METHODS = ["PCA", "SVD", "LDA", "t-SNE", "UMAP"]
FEATURE_SELECTION_METHODS = ["correlation", "anova_f_test", "lasso", "boosting_importance"]


# --------------------------------------------------------------------------
#Functions for user interaction and dataset selection
def _choose_from_list(prompt, options):
    print(prompt)
    for idx, opt in enumerate(options, 1):
        print(f"{idx}. {opt}")
    while True:
        try:
            choice = int(input("Enter the corresponding number: "))
            if 1 <= choice <= len(options):
                return options[choice - 1]
            print("Invalid option.")
        except ValueError:
            print("Please enter a valid number.")


def _choose_dataset():
    dataset_name = _choose_from_list("Select a dataset:", SUPPORTED_DATASETS)
    dataset_path = os.path.join(BASE_PATH, dataset_name)
    os.makedirs(dataset_path, exist_ok=True)
    return dataset_name, dataset_path


# --------------------------------------------------------------------------
#Dataset loading and auditing
def load_and_audit_raw(dataset_name, dataset_path):
    if dataset_name == "EPSILON":
        epsilon_raw_path = os.path.join(dataset_path, "raw")
        if not os.path.isdir(epsilon_raw_path) or not any(
            f.endswith(".parquet") for f in os.listdir(epsilon_raw_path)
        ):
            raise FileNotFoundError(
                f"No se encontraron parquet crudos en {epsilon_raw_path}. "
                f"Mueve tus archivos train-*.parquet / test-*.parquet a data/EPSILON/raw/ "
                f"-- es necesario para que no se mezclen con los *_cleaned.parquet que este "
                f"pipeline genera en data/EPSILON/ directamente."
            )
        explore_parquet(epsilon_raw_path, prefix="train", target_col="label")
        explore_parquet(epsilon_raw_path, prefix="test", target_col="label")
        audit_report = audit_epsilon(epsilon_raw_path)
        raw_data = epsilon_raw_path  #EPSILON waits for a parquet path
    else:
        file_name = CSV_FILENAMES[dataset_name]
        csv_file = os.path.join(dataset_path, file_name)
        if not os.path.exists(csv_file):
            raise FileNotFoundError(f"{csv_file} not found.")

        if dataset_name == "HIGGS":
            explore_csv(csv_file, column_names=HIGGS_COLUMNS)
            logging.info(f"Loading {file_name} into memory...")
            raw_data = pd.read_csv(csv_file, encoding="latin1", header=None, names=HIGGS_COLUMNS)
        else:
            explore_csv(csv_file)
            logging.info(f"Loading {file_name} into memory...")
            raw_data = pd.read_csv(csv_file, encoding="latin1")

        if dataset_name == "KDD":
            audit_report = audit_kdd(raw_data)
        elif dataset_name == "HIGGS":
            audit_report = audit_higgs(raw_data)
        else:  # RLCP
            audit_report = audit_rlcp(raw_data)

    audit_file = os.path.join(dataset_path, f"audit_raw_{dataset_name}.json")
    with open(audit_file, "w") as f:
        json.dump(audit_report, f, indent=4, default=str)
    logging.info(f"{audit_file} saved with audit report for {dataset_name}.")

    return raw_data


# --------------------------------------------------------------------------
#Sampling parameter selection and execution
def choose_sampling_params(dataset_name):
    print("\nSelect a sampling method:")
    methods = list(SAMPLING_METHODS.keys())
    for idx, m in enumerate(methods, 1):
        print(f"{idx}. {m}")
    while True:
        try:
            choice = int(input("Enter the corresponding number: "))
            if 1 <= choice <= len(methods):
                sampling = methods[choice - 1]
                break
            print("Invalid option.")
        except ValueError:
            print("Please enter a valid number.")

    pattern = None
    target = None
    model = None

    if sampling == "pattern":
        pattern = input("Enter the query for the pattern (e.g., 'protocol_type == \"tcp\"'): ")
    elif sampling == "hard_negative":
        if dataset_name == "EPSILON":
            raise ValueError("hard_negative sampling is not supported for EPSILON.")
        print("\nSelect a model for hard negative sampling:")
        print("1. Logistic Regression")
        print("2. Fellegi-Sunter (EM)")
        while True:
            try:
                model_choice = int(input("Enter the corresponding number: "))
                if model_choice == 1:
                    model = logistic_model()
                    break
                elif model_choice == 2:
                    model = FellegiSunterClassifier()
                    break
                print("Enter 1 or 2.")
            except ValueError:
                print("Please enter a valid number.")
        target = input("Target column for hard_negative sampling: ").strip().lower()
    elif sampling == "balanced":
        while True:
            target_input = input("Target column for balanced sampling: ").strip().lower()
            if target_input:
                target = target_input
                break
            print("You must enter a target column name.")
    while True:
        try:
            frac_input = float(input("\nPercentage of the dataset to sample (e.g., 20 for 20%): "))
            if 0 < frac_input <= 100:
                frac = frac_input / 100.0
                break
            print("Please enter a percentage between 0.1 and 100.")
        except ValueError:
            print("Please enter a numeric value.")

    return {
        "sampling": sampling, "pattern": pattern, "target": target,
        "model": model, "frac": frac,
    }


def run_sampling(dataset_name, raw_data, params):
    sampler_func = SAMPLING_METHODS[params["sampling"]]
    kwargs = {}
    if params["sampling"] == "hard_negative":
        kwargs["model"] = params["model"]

    logging.info(
        f"\nApplying sampling '{params['sampling']}' to {dataset_name} "
        f"with {params['frac'] * 100:.1f}% of the data."
    )
    return sampler_func(
        data=raw_data, frac=params["frac"], target_col=params["target"],
        pattern=params["pattern"], **kwargs,
    )


# --------------------------------------------------------------------------
#Cleaning, saving, and auditing the sampled data
def _sample_label(params):
    pct = int(params["frac"] * 100)
    return f"{params['sampling']}_{pct}pct"

def clean_save_and_audit_sample(dataset_name, dataset_path, sampled_data, params, raw_data):
    label = _sample_label(params)
    target_col = params["target"] or TARGET_COLUMNS.get(dataset_name)

    if dataset_name == "EPSILON":
        if not sampled_data:
            raise RuntimeError("EPSILON sampling failed to produce any files.")

        target_col = "label"

        # Mantener la muestra empaquetada.
        # NO hacer pd.read_parquet + unpack completo.
        final_path = sampled_data

        logging.info(
            f"EPSILON sample kept packed for batch processing: {final_path}"
        )

        # Leer SOLO label para auditoría
        sample_labels = pd.read_parquet(
            sampled_data,
            columns=["label"]
        )

        if params["sampling"] == "random":
            label_parts = []

            for file in os.listdir(raw_data):
                if file.endswith(".parquet"):
                    labels = pd.read_parquet(
                        os.path.join(raw_data, file),
                        columns=["label"]
                    )
                    label_parts.append(labels)

            if not label_parts:
                raise RuntimeError(
                    f"No original Parquet files found in {raw_data}"
                )

            original_df = pd.concat(
                label_parts,
                ignore_index=True
            )

            expected_size = int(
                len(original_df) * params["frac"]
            )

            audit_report = audit_random(
                sample_labels,
                target_col=target_col,
                expected_size=expected_size,
                output_file=final_path,
                original_df=original_df
            )

        elif params["sampling"] == "balanced":
            audit_report = audit_balanced(
                sample_labels,
                target_col=target_col,
                output_file=final_path
            )

        else:
            audit_report = {
                "sampling_type": params["sampling"],
                "output_file": final_path,
                "rows": len(sample_labels)
            }

        audit_file = os.path.join(
            dataset_path,
            f"audit_sample_{dataset_name}_{label}.json"
        )

        with open(audit_file, "w") as f:
            json.dump(
                audit_report,
                f,
                indent=4,
                default=str
            )

        logging.info(
            f"Audit report for the sample saved to {audit_file}"
        )

        # Importante:
        # devolvemos la RUTA, no un DataFrame gigante.
        return final_path, target_col, label

    # -------------------------------------------------------------
    # KDD / HIGGS / RLCP
    # -------------------------------------------------------------
    if params["sampling"] == "hard_negative":
        train_df, test_df = sampled_data

        train_df = preprocess_csv(train_df.copy())
        test_df = preprocess_csv(test_df.copy())

        train_path = os.path.join(
            dataset_path,
            f"{dataset_name}_{label}_train_cleaned.csv"
        )

        test_path = os.path.join(
            dataset_path,
            f"{dataset_name}_{label}_test_cleaned.csv"
        )

        train_df.to_csv(train_path, index=False)
        test_df.to_csv(test_path, index=False)

        combined = pd.concat(
            [train_df, test_df],
            ignore_index=True
        )

        model_info = {
            "name": type(params["model"]).__name__,
            "version": "1.0",
            "criteria": "según configuración del modelo",
        }

        audit_report = audit_hard_negative(
            combined,
            target_col=target_col,
            model_info=model_info,
            output_file=train_path,
        )

        audit_file = os.path.join(
            dataset_path,
            f"audit_sample_{dataset_name}_{label}.json"
        )

        with open(audit_file, "w") as f:
            json.dump(audit_report, f, indent=4, default=str)

        return train_df, target_col, label

    cleaned = preprocess_csv(sampled_data.copy())

    if cleaned is None:
        raise RuntimeError(
            "preprocess_csv failed on the sample; check the logs."
        )

    final_path = os.path.join(
        dataset_path,
        f"{dataset_name}_{label}_cleaned.csv"
    )

    cleaned.to_csv(
        final_path,
        index=False
    )

    if params["sampling"] == "random":
        audit_report = audit_random(
            cleaned,
            target_col=target_col,
            expected_size=int(params["frac"] * len(cleaned)),
            output_file=final_path,
            original_df=raw_data
        )

    elif params["sampling"] == "balanced":
        audit_report = audit_balanced(
            cleaned,
            target_col=target_col,
            output_file=final_path
        )

    else:
        audit_report = audit_pattern(
            cleaned,
            target_col=target_col,
            pattern=params["pattern"],
            output_file=final_path
        )

    audit_file = os.path.join(
        dataset_path,
        f"audit_sample_{dataset_name}_{label}.json"
    )

    with open(audit_file, "w") as f:
        json.dump(audit_report, f, indent=4, default=str)

    return cleaned, target_col, label

# --------------------------------------------------------------------------
#Dimensionality reduction, feature selection, and distribution similarity
def _run_reduction_method(
    method,
    X,
    y,
    n_components,
    dataset_name=None,
    file_path=None,
    output_file=None
):
    if method == "PCA":

        if dataset_name == "EPSILON":
            from reduction.linear_methods import run_incremental_pca_epsilon

            model, scaler, info = run_incremental_pca_epsilon(
                parquet_path=file_path,
                output_file=output_file,
                n_components=n_components,
                batch_size=10000,
                target_col="label"
            )

            return None, model, scaler, info, None, None

        X_t, model, scaler, info = run_pca(
            X,
            n_components=n_components
        )

        recon_mse = reconstruction_error(
            model,
            scaler,
            X
        )

        return X_t, model, scaler, info, recon_mse, y

    elif method == "SVD":
        X_t, model, scaler, info = run_svd(
            X,
            n_components=n_components
        )

        recon_mse = reconstruction_error(
            model,
            scaler,
            X
        )

        return X_t, model, scaler, info, recon_mse, y

    elif method == "LDA":
        X_t, model, scaler, info = run_lda(
            X,
            y,
            n_components=n_components
        )

        return X_t, model, scaler, info, None, y

    elif method == "t-SNE":
        X_t, model, scaler, info = run_tsne(
            X,
            n_components=n_components
        )

        return X_t, model, scaler, info, None, y

    elif method == "UMAP":
        X_t, model, scaler, info = run_umap(
            X,
            n_components=n_components
        )

        return X_t, model, scaler, info, None, y

    raise ValueError(
        f"Method not recognized: {method}"
    )


def run_dimensionality_reduction(
    dataset_name,
    dataset_path,
    df,
    target_col,
    sample_label
):
    # ==========================================================
    # EPSILON
    # df realmente es la ruta del Parquet
    # ==========================================================
    if dataset_name == "EPSILON":
        file_path = df

        parquet_file = pq.ParquetFile(file_path)

        rows = parquet_file.metadata.num_rows

        print(
            f"\nSample ready for reduction: {sample_label}"
        )
        print(
            f"Rows: {rows}"
        )
        print(
            "EPSILON will be processed by batches."
        )

        while True:
            task = _choose_from_list(
                "\n Select a task to perform on this sample:",
                [
                    "Dimensionality Reduction (PCA/SVD/LDA/t-SNE/UMAP)",
                    "Finish with this sample"
                ]
            )

            if task.startswith("Finish"):
                break

            method = _choose_from_list(
                "Select the method:",
                REDUCTION_METHODS
            )

            if method != "PCA":
                print(
                    "For EPSILON batch processing, "
                    "IncrementalPCA is currently supported."
                )
                continue

            while True:
                try:
                    n_components = int(
                        input(
                            "How many components? "
                            "(recommended 2 for plotting): "
                        )
                    )

                    if n_components >= 1:
                        break

                    print("Must be >= 1.")

                except ValueError:
                    print("Please enter an integer.")

            output_file = os.path.join(
                dataset_path,
                "dimred",
                f"{sample_label}_PCA_{n_components}components.parquet"
            )

            os.makedirs(
                os.path.dirname(output_file),
                exist_ok=True
            )

            _, model, scaler, method_info, _, _ = (
                _run_reduction_method(
                    method=method,
                    X=None,
                    y=None,
                    n_components=n_components,
                    dataset_name=dataset_name,
                    file_path=file_path,
                    output_file=output_file
                )
            )

            full_report = {
                "sample": sample_label,
                "method_info": method_info
            }

            save_report(
                full_report,
                dataset_path,
                method,
                n_components,
                prefix=sample_label
            )

            print(
                f"\nEPSILON reduction completed."
            )

            print(
                f"Reduced Parquet: {output_file}"
            )

        return

    # ==========================================================
    # KDD / HIGGS / RLCP
    # ==========================================================

    X, y = split_features_target(
        df,
        target_col
    )

    print(
        f"\nSample ready for reduction: {sample_label}"
    )

    print(
        f"Available numeric features: "
        f"{X.shape[1]}, rows: {X.shape[0]}"
    )

    while True:
        task = _choose_from_list(
            "\n Select a task to perform on this sample:",
            [
                "Dimensionality Reduction (PCA/SVD/LDA/t-SNE/UMAP)",
                "Feature Selection (correlation/ANOVA/Lasso/boosting)",
                "Distribution Similarity Test (vs. another generated sample)",
                "Finish with this sample"
            ]
        )

        if task.startswith("Finish"):
            break

        elif task.startswith("Dimensionality Reduction"):
            method = _choose_from_list(
                "Select the method:",
                REDUCTION_METHODS
            )

            while True:
                try:
                    n_components = int(
                        input(
                            "How many components? "
                            "(recommended 2 for plotting): "
                        )
                    )

                    if n_components >= 1:
                        break

                except ValueError:
                    print("Please enter an integer.")

            X_t, model, scaler, method_info, recon_mse, y_final = (
                _run_reduction_method(
                    method,
                    X,
                    y,
                    n_components,
                    dataset_name
                )
            )

            quality_report = evaluate_reduction(
                X_original=(
                    scaler.transform(X)
                    if scaler is not None
                    else X.values
                ),
                X_reduced=X_t,
                y=y_final,
                reconstruction_mse=recon_mse,
            )

            full_report = {
                "sample": sample_label,
                "method_info": method_info,
                "quality": quality_report
            }

            save_report(
                full_report,
                dataset_path,
                method,
                n_components,
                prefix=sample_label
            )

            save_transformed_data(
                X_t,
                y_final,
                dataset_path,
                method,
                n_components,
                target_col="target",
                prefix=sample_label,
            )

            if n_components >= 2:
                plot_path = scatter_path(
                    dataset_path,
                    method,
                    n_components,
                    prefix=sample_label
                )

                plot_2d_projection(
                    X_t,
                    y_final,
                    f"{dataset_name} [{sample_label}] "
                    f"- {method} ({n_components}D)",
                    plot_path
                )

        elif task.startswith("Feature Selection"):
            method = _choose_from_list(
                "Select the method:",
                FEATURE_SELECTION_METHODS
            )

            if method == "correlation":
                report = correlation_analysis(X, y)

            elif method == "anova_f_test":
                report = anova_f_test(X, y)

            elif method == "lasso":
                report = lasso_selection(X, y)

            else:
                report = boosting_importance(X, y)

            report["sample"] = sample_label

            save_report(
                report,
                dataset_path,
                method,
                n_components="selection",
                prefix=sample_label
            )

        else:
            candidates = list_available_samples(
                dataset_path
            )

            if len(candidates) < 2:
                print(
                    "At least 2 samples are needed."
                )
                continue

            for idx, c in enumerate(candidates, 1):
                print(
                    f"{idx}. {os.path.basename(c)}"
                )

            idx_a = int(input("Choose A: "))
            idx_b = int(input("Choose B: "))

            def _read_any(path):
                return (
                    pd.read_parquet(path)
                    if path.endswith(".parquet")
                    else pd.read_csv(
                        path,
                        encoding="latin1"
                    )
                )

            df_a = _read_any(
                candidates[idx_a - 1]
            )

            df_b = _read_any(
                candidates[idx_b - 1]
            )

            report = distribution_similarity(
                df_a,
                df_b
            )

            save_report(
                report,
                dataset_path,
                "distribution_similarity",
                n_components="na",
                prefix=sample_label
            )
# --------------------------------------------------------------------------
# Orchestration
def run_pipeline():
    dataset_name, dataset_path = _choose_dataset()
    raw_data = load_and_audit_raw(dataset_name, dataset_path)

    while True:
        params = choose_sampling_params(dataset_name)
        sampled_data = run_sampling(dataset_name, raw_data, params)

        if sampled_data is None or (isinstance(sampled_data, pd.DataFrame) and sampled_data.empty):
            print("The sampling did not produce data (check target/pattern/frac). Try again.")
            continue

        df, target_col, sample_label = clean_save_and_audit_sample(
            dataset_name, dataset_path, sampled_data, params,raw_data
        )

        run_dimensionality_reduction(dataset_name, dataset_path, df, target_col, sample_label)

        again = input(
            f"\nGenerate another sample of {dataset_name} with a different sampling method? (s/n): "
        ).strip().lower()
        if again != "s":
            break

    logging.info("-" * 80)
    logging.info(f"Pipeline completed for {dataset_name}. Check data/{dataset_name}/ for all artifacts.")


if __name__ == "__main__":
    run_pipeline()
