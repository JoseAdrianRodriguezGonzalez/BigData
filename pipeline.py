import logging
from preprocessing.samplers import SAMPLING_METHODS

logging.basicConfig(level=logging.INFO, format='%(message)s')

# Temporal cleaning methods
SUPPORTED_DATASETS = ['KDD', 'HIGGS', 'RLCP', 'EPSILON']

def ask_user_input():
    print("Select a dataset from the following options:")
    for idx, dataset in enumerate(SUPPORTED_DATASETS, 1):
        print(f"{idx}. {dataset}")
    dataset_choice = int(input("Enter the number corresponding to your choice: "))

    while dataset_choice < 1 or dataset_choice > len(SUPPORTED_DATASETS):
        dataset_choice = int(input("Invalid choice. Please select a valid dataset number: "))

    dataset = SUPPORTED_DATASETS[dataset_choice - 1]

    print("\nSelect a sampling method from the following options:")
    methods = list(SAMPLING_METHODS.keys())
    for idx, method in enumerate(methods, 1):
        print(f"{idx}. {method}")
    sampling_choice = int(input("Enter the number corresponding to your choice: "))

    while sampling_choice < 1 or sampling_choice > len(SAMPLING_METHODS):
        sampling_choice = int(input("Invalid choice. Please select a valid sampling method number: "))

    sampling = methods[sampling_choice - 1]

    return dataset, sampling

def main():
    dataset, sampling = ask_user_input()

    logging.info(f"\nSelected dataset: {dataset}")
    logging.info(f"Selected sampling method: {sampling}")
    logging.info("-" * 80)

    logging.info("(Pending) Apply temporal cleaning methods to the dataset.")
    cleaned_data = None  # Placeholder for cleaned data

    sampler_func = SAMPLING_METHODS[sampling]
    sampler_data = sampler_func(cleaned_data)

    logging.info("-" * 80)
    logging.info("Data preprocessing pipeline completed. (CLI mode simulation).")


if __name__ == "__main__":
    main()