import os
import gc
import logging
import pandas as pd


def _process_epsilon_chunks(folder_path, frac, target_col, pattern, sampling_func, **kwargs):
    out_dir = os.path.join(folder_path, f"sampled_{int(frac*100)}")
    os.makedirs(out_dir, exist_ok=True)

    files = [f for f in os.listdir(folder_path) if f.endswith('.parquet')]
    sampled_list = []

    for file in files:
        logging.info(f"Processing batch file: {file}")
        file_path = os.path.join(folder_path, file)
        df = pd.read_parquet(file_path, engine='pyarrow')

        sampled_df = sampling_func(
            data=df, 
            frac=frac, 
            target_col=target_col, 
            pattern=pattern, 
            **kwargs
        )
        sampled_list.append(sampled_df)

        del df
        del sampled_df
        gc.collect()

    final_sampled = pd.concat(sampled_list, ignore_index=True)

    output_file = os.path.join(out_dir, f"epsilon_sampled_{int(frac*100)}.parquet")
    final_sampled.to_parquet(output_file, engine='pyarrow', index=False)

    logging.info(f"Final sampled dataset saved to: {output_file}")
    return None


def random_sampling(data, frac=1.0, target_col=None, pattern=None, random_state=42, **kwargs):
    if isinstance(data, str) and os.path.isdir(data):
        return _process_epsilon_chunks(
            folder_path=data, 
            frac=frac, 
            target_col=target_col, 
            pattern=pattern, 
            sampling_func=random_sampling, 
            random_state=random_state, 
            **kwargs
        )

    logging.info(f"Random sampling: Extracting {frac*100}% of the dataset.")
    return data.sample(frac=frac, random_state=random_state)


def balanced_sampling(data, frac=1.0, target_col=None, pattern=None, random_state=42, **kwargs):
    if isinstance(data, str) and os.path.isdir(data):
        return _process_epsilon_chunks(
            folder_path=data, 
            frac=frac, 
            target_col=target_col, 
            pattern=pattern, 
            sampling_func=balanced_sampling, 
            random_state=random_state, 
            **kwargs
        )

    if not target_col or target_col not in data.columns:
        raise ValueError(f"Target column '{target_col}' not found in the dataset.")

    minority_class = data[target_col].value_counts().min()
    samples_per_class = int(minority_class * frac)

    logging.info(f"Balanced sampling: Extracting {samples_per_class} samples per class based on target column '{target_col}'.")

    sampled_groups = []
    for label, group in data.groupby(target_col):
        sampled_groups.append(group.sample(n=samples_per_class, random_state=random_state))

    balanced_data = pd.concat(sampled_groups, ignore_index=True)

    return balanced_data


def pattern_base_sampling(data, frac=1.0, target_col=None, pattern=None, **kwargs):
    if isinstance(data, str) and os.path.isdir(data):
        return _process_epsilon_chunks(
            folder_path=data, 
            frac=frac, 
            target_col=target_col, 
            pattern=pattern, 
            sampling_func=pattern_base_sampling, 
            **kwargs
        )

    if pattern:
        logging.info(f"Pattern-based sampling: Filtering dataset with query '{pattern}'.")
        return data.query(pattern)

    logging.warning("No pattern provided. Returning original dataset.")
    return data


def hard_negative_sampling(data, frac=1.0, target_col=None, pattern=None, **kwargs):
    logging.warning("Hard negative sampling: Requires a model to identify hard negatives.")
    return data

# Registro de métodos
SAMPLING_METHODS = {
    "random": random_sampling,
    "balanced": balanced_sampling,
    "pattern": pattern_base_sampling,
    "hard_negative": hard_negative_sampling,
}