import os
import gc
import logging
import json
import pandas as pd
import pyarrow.parquet as pq

from preprocessing.samplers import SAMPLING_METHODS
from preprocessing.cleaners import preprocess_csv
from preprocessing.explorers import explore_csv, explore_parquet
from preprocessing.sampler_models.models import logistic_model, FellegiSunterClassifier
from preprocessing.auditors import (
            audit_kdd, audit_higgs, audit_rlcp, audit_epsilon,
            audit_random, audit_balanced, audit_pattern, audit_hard_negative)

logging.basicConfig(level=logging.INFO, format='%(message)s')

SUPPORTED_DATASETS = ['KDD', 'HIGGS', 'RLCP', 'EPSILON']
BASE_PATH = os.path.join(os.getcwd(), "data")
CSV_FILENAMES = {"KDD": "kdd_complete.csv", "HIGGS": "HIGGS.csv.gz", "RLCP": "rlcp_complete.csv"}

def run_interactive_pipeline():
    # 1. Dataset Selection
    print("Select a dataset from the following options:")
    for idx, dataset in enumerate(SUPPORTED_DATASETS, 1):
        print(f"{idx}. {dataset}")

    while True:
        try:
            dataset_choice = int(input("Enter the number corresponding to your choice: "))
            if 1 <= dataset_choice <= len(SUPPORTED_DATASETS):
                dataset_name = SUPPORTED_DATASETS[dataset_choice - 1]
                break
            print("Invalid choice. Please select a valid dataset number.")
        except ValueError:
            print("Invalid input. Please enter a number.")

    dataset_path = os.path.join(BASE_PATH, dataset_name)
    cleaned_data = None


    # 2. Exploration and Audit
    if dataset_name == "EPSILON":
        explore_parquet(dataset_path, prefix="train", target_col="label")
        explore_parquet(dataset_path, prefix="test", target_col="label")
        audit_report = audit_epsilon(dataset_path)
        cleaned_data = dataset_path
    else:
        file_name = CSV_FILENAMES[dataset_name]
        csv_file = os.path.join(dataset_path, file_name)

        if os.path.exists(csv_file):
            explore_csv(csv_file)
            logging.info(f"\nLoading {file_name} into memory")
            cleaned_data = pd.read_csv(csv_file, encoding="latin1")
        else:
            logging.error(f"The file {csv_file} does not exist. Please check the dataset path.")
            return
        
        if dataset_name == "KDD":
            audit_report = audit_kdd(cleaned_data)
        elif dataset_name == "HIGGS":
            audit_report = audit_higgs(cleaned_data)
        elif dataset_name == "RLCP":
            audit_report = audit_rlcp(cleaned_data)

    logging.info(f"\nAuditoría de {dataset_name}:\n{audit_report}")

    audit_file = os.path.join(dataset_path, f"audit_{dataset_name}.json")
    
    with open(audit_file, "w") as f:
        json.dump(audit_report, f, indent=4, default=str)

    logging.info(f"Audit saved in {audit_file}")


    # 3. Sampling Method Selection
    print("\nSelect a sampling method from the following options:")
    methods = list(SAMPLING_METHODS.keys())
    for idx, method in enumerate(methods, 1):
        print(f"{idx}. {method}")

    while True:
        try:
            sampling_choice = int(input("Enter the number corresponding to your choice: "))
            if 1 <= sampling_choice <= len(methods):
                sampling = methods[sampling_choice - 1]
                break
            print("Invalid choice. Please select a valid sampling method number.")
        except ValueError:
            print("Invalid input. Please enter a number.")

    pattern = None
    target = None
    model = None

    if sampling == "pattern":
        pattern = input("Enter the pattern query for pattern-based sampling (e.g., 'column_name == value'): ")

    elif sampling == "hard_negative":
        if dataset_name == "EPSILON":
            logging.error("Hard negative sampling is not supported for the EPSILON dataset.")
            return

        print("\nSelect a model for hard negative sampling:")
        print("1. Logistic Regression")
        print("2. Fellegi-Sunter (EM)")

        while True:
            try:
                model_choice = int(input("Enter the number corresponding to your choice: "))
                if model_choice == 1:
                    model = logistic_model()
                    break
                elif model_choice == 2:
                    model = FellegiSunterClassifier()
                    break
                print("Invalid choice. Please select either 1 or 2.")
            except ValueError:
                print("Invalid input. Please enter a number.")

        while True:
            target_input = input("Enter the target column name for hard negative sampling (or type 'exit' to exit): ").strip().lower()
            if target_input == 'exit':
                return

            target = target_input
            print(target)
            break
        

    elif sampling == "balanced" or sampling == "random":
        while True:
            target_input = input("Enter the target column name for balanced sampling (or type 'exit' to exit): ").strip().lower()
            if target_input == 'exit':
                return

            target = target_input
            break


    # 4. Percentage of Data to Sample
    while True:
        try:
            frac_input = float(input("\nEnter the percentage of dataset to sample (e.g., 20 for 20%): "))
            if 0 < frac_input <= 100:
                frac = frac_input / 100.0
                break
            print("Invalid input. Please enter a percentage between 0.1 and 100.")
        except ValueError:
            print("Invalid input. Please enter a numeric value.")


    # 5. Making Sampling Decisions
    sampler_func = SAMPLING_METHODS[sampling]

    logging.info(f"\nApplying {sampling} sampling on {dataset_name} dataset with {frac*100}% of data.")

    kwargs = {}
    if sampling == "hard_negative":
        kwargs['model'] = model

    sampled_data = sampler_func(data=cleaned_data, frac=frac, target_col=target, pattern=pattern, **kwargs)


    # 6. Save the sampled data
    if sampling == "hard_negative" and isinstance(sampled_data, tuple):
        train_df, test_df = sampled_data
        train_file = os.path.join(dataset_path, f"hard_negative_train_{int(frac*100)}.csv")
        test_file = os.path.join(dataset_path, f"hard_negative_test_{int(frac*100)}.csv")
        train_df.to_csv(train_file, index=False)
        test_df.to_csv(test_file, index=False)
        logging.info(f"\nHard negative sampled train data saved to {train_file}.")
        logging.info(f"\nHard negative sampled test data saved to {test_file}.")
        output_file = train_file 
    elif isinstance(sampled_data, pd.DataFrame):
        output_file = os.path.join(dataset_path, f"sampling_{int(frac*100)}.csv")
        sampled_data.to_csv(output_file, index=False)
        logging.info(f"\nSampled data saved to {output_file}.")
    elif isinstance(sampled_data, str):
        output_file = sampled_data
        logging.info(f"\nSampled data was already saved to {output_file}.")
    else:
        output_file = os.path.join(dataset_path, f"sampling_{int(frac*100)}.parquet")
        if sampled_data is not None:
            sampled_data.to_parquet(output_file, index=False)
            logging.info(f"\nSampled data saved to {output_file}.")
        else:
            logging.info("Sampled data processed and saved in chunks within {dataset_path}.")


    # 7. Clean the sampled data
    if output_file.endswith('.csv') and os.path.exists(output_file):
        logging.info(f"\nCleaning the sampled CSV data from {output_file}.")
        raw_sample = pd.read_csv(output_file)

        cleaned_sample = preprocess_csv(raw_sample)

        if cleaned_sample is not None:
            cleaned_file = output_file.replace('.csv', '_cleaned.csv')
            cleaned_sample.to_csv(cleaned_file, index=False)
            logging.info(f"Cleaned sampled data saved to {cleaned_file}.")
        else:
            logging.info("Cleaning failed in preprocess_csv. Please check the logs for details.")
    else:
        logging.info("Sampled parquet data does not require additional cleaning.")

    logging.info("-" * 80)
    logging.info("Data preprocessing pipeline completed successfully.")
    
    # 8. Sampling audit
    if sampling == "random":
        sampling_report = audit_random(
            sampled_data,
            target_col=target,
            expected_size=int(frac * len(cleaned_data)),
            output_file=output_file,
            original_df=cleaned_data
        )
    
    elif sampling == "balanced":
        sampling_report = audit_balanced(
            sampled_data,
            target_col=target,
            output_file=output_file
        )
    
    elif sampling == "pattern":
        sampling_report = audit_pattern(
            sampled_data,
            target_col=target,
            pattern=pattern,
            output_file=output_file
        )
    
    elif sampling == "hard_negative":
        model_info = {
            "name": type(model).__name__,
            "version": "1.0",
            "criteria": "según configuración del modelo"
        }
        sampling_report = audit_hard_negative(
            sampled_data,
            target_col=target,
            model_info=model_info,
            output_file=output_file
        )

    audit_file = os.path.join(dataset_path, f"audit_sampling_{dataset_name}_{sampling}.json")
    with open(audit_file, "w") as f:
        json.dump(sampling_report, f, indent=4)
    logging.info(f"Sampling audit saved in {audit_file}")


    return dataset_name, dataset_path, sampling, frac, target, pattern


if __name__ == "__main__":
    run_interactive_pipeline()
