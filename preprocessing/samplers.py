import os
import gc
import logging
import numpy as np
import pandas as pd
import pyarrow as pa 
import pyarrow.parquet as pq 

from preprocessing.sampler_models.models import logistic_model, FellegiSunterClassifier

def _process_epsilon_chunks(folder_path, frac, target_col, pattern, sampling_func, batch_size=100000,**kwargs):
    out_dir = os.path.join(folder_path, f"sampled_{int(frac*100)}")
    os.makedirs(out_dir, exist_ok=True)

    files = [f for f in os.listdir(folder_path) if f.endswith('.parquet')]
    if not files:
        logging.warning(
            f"No Parquet files found in {folder_path}"
        )
        return None
    output_file = os.path.join(
        out_dir,
        f"epsilon_sampled_{int(frac * 100)}.parquet"
    )
    sampled_list = []
    writer = None 
    try: 
        for file in files:
            logging.info(f"Processing batch file: {file}")
            file_path = os.path.join(folder_path, file)
            parquet_file = pq.ParquetFile(file_path)
            for batch in parquet_file.iter_batches(batch_size):

                df = batch.to_pandas()

                sampled_df = sampling_func(
                    data=df, 
                    frac=frac, 
                    target_col=target_col, 
                    pattern=pattern, 
                    **kwargs
                )
                if sampled_df is None or sampled_df.empty:
                    del df
                    del sampled_df
                    continue 
                table = pa.Table.from_pandas(sampled_df,
                                             preserve_index=False)
                if writer is None:
                    writer = pq.ParquetWriter(output_file,table.schema)
                writer.write_table(table)
                del df
                del sampled_df
                del table
                del batch 
#            sampled_list.append(sampled_df)
                gc.collect()
    finally:
        if writer is not None:
            writer.close()

    logging.info(f"Final sampled dataset saved to: {output_file}")
    return output_file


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
def balanced_epsilon_sampling(folder_path, frac, target_col, random_state=42, batch_size=100000,**kwargs):
    files = [f for f in os.listdir(folder_path)
        if f.endswith(".parquet")]
    if not files:
        raise ValueError(f"No Parquet files found in {folder_path}")

    # ==========================================================
    # PASADA 1: contar clases
    # ==========================================================
    class_counts = {}
    logging.info("Balanced sampling: first pass — counting classes.")
    for file in files:
        file_path = os.path.join(folder_path, file)
        parquet_file = pq.ParquetFile(file_path)

        for batch in parquet_file.iter_batches(batch_size=batch_size,columns=[target_col]):
            target = batch.to_pandas()[target_col]
            counts = target.value_counts()
            for label, count in counts.items():
                class_counts[label] = (
                    class_counts.get(label, 0) + int(count)
                )
    if not class_counts:
        raise ValueError(f"No values found in target column '{target_col}'.")

    minority_class = min(class_counts.values())
    samples_per_class = int(minority_class * frac)
    logging.info(f"Class distribution: {class_counts}")
    logging.info(f"Minority class: {minority_class}")
    logging.info(f"Target samples per class: "f"{samples_per_class}")
    samples_collected = {label: 0
        for label in class_counts
    }
    out_dir = os.path.join(folder_path,f"sampled_{int(frac*100)}")
    os.makedirs(out_dir,exist_ok=True )
    output_file= os.path.join(out_dir,f"epsilon_balanced_{int(frac*100)}.parquet")
    writer = None 
    logging.info("Balanced sampling: second pass — extracting samples.")
    try:    
        for file in files:
            file_path = os.path.join(folder_path, file)
            parquet_file = pq.ParquetFile(file_path)
            for batch in parquet_file.iter_batches(
                batch_size=batch_size
            ):
                df = batch.to_pandas()
                sampled_groups=[]
                for label in class_counts:
                    remaining = (samples_per_class - samples_collected[label])
                    if remaining <= 0:
                        continue
                    group = df[
                        df[target_col] == label
                    ]
                    if group.empty:
                        continue
                    n = min(
                        remaining,
                        len(group)
                    )
                    sampled = group.sample(
                        n=n,
                        random_state=random_state
                    )
                    sampled_groups.append(sampled)
                    samples_collected[label] += n

                if sampled_groups:
                    sampled_df= pd.concat(sampled_groups,ignore_index=True)
                    table= pa.Table.from_pandas(sampled_df,
                                                preserve_index=False)
                    if writer is None:
                        writer =pq.ParquetWriter(output_file,table)
                    writer.write_table(table)
                    del sampled_df    
                    del table 
                del sampled_groups
                del df 
                del batch 
                gc.collect()
                # cuenta si ya las muestras estanc ompletas)
                if all(count >= samples_per_class for count in samples_collected.values()):
                    break

            if all(count >= samples_per_class for count in samples_collected.values()):
                break   
    finally:
        if writer is not None:
            writer.close()

    logging.info(f"Samples collected: {samples_collected}")
    logging.info( f"Balanced dataset saved to: {output_file}")
    return output_file

def balanced_sampling(data, frac=1.0, target_col=None, pattern=None, random_state=42, **kwargs):
     # Dataset por chunks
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

    # Validación
    if target_col is None:
        raise ValueError("target_col must be specified.")

    if target_col not in data.columns:
        raise ValueError(
            f"Target column '{target_col}' not found. "
            f"Available columns: {data.columns.tolist()}"
        )


    if not 0 < frac <= 1:
        raise ValueError(
            f"frac must be between 0 and 1. Got {frac}."
        )
    # Distribución de clases
    class_counts = data[target_col].value_counts(dropna=False)

    print("\nClass distribution:")
    print(class_counts)

    logging.info(
        f"Stratified sampling: extracting {frac * 100:.1f}% "
        f"of each class based on '{target_col}'."
    )
    sampled_groups=[]
    # Número de muestras por clase
    for label, group in data.groupby(target_col, dropna=False):

        # Tomar el porcentaje solicitado,
        # pero garantizar al menos 1 muestra
        n_samples = max(1, int(len(group) * frac))

        sampled = group.sample(
            n=n_samples,
            random_state=random_state
        )

        sampled_groups.append(sampled)

        logging.info(
            f"Class '{label}': "
            f"{len(group)} -> {n_samples} samples"
        )

    # Combinar resultados
    sampled_data = pd.concat(
        sampled_groups,
        ignore_index=True
    )

    # Verificación
    print("\nSampled class distribution:")
    print(
        sampled_data[target_col]
        .value_counts(dropna=False)
    )

    print(
        f"\nOriginal dataset size: {len(data)}"
    )
    print(
        f"Sampled dataset size: {len(sampled_data)}"
    )
    print(
        f"Actual sampling ratio: "
        f"{len(sampled_data) / len(data):.4f}"
    )
    return sampled_data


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


def hard_negative_sampling(data, model, frac=1.0, target_col=None, pattern=None, threshold=0.1, train_frac=0.8, **kwargs):
    data_sample = data.sample(frac=frac, random_state=42)

    if target_col not in data_sample.columns:
        raise ValueError(f"Target column '{target_col}' not found in the dataset.")

    X = data_sample.drop(columns=[target_col])
    y = data_sample[target_col]

    X = X.select_dtypes(include=[np.number])

    if y.dtype == 'object' or y.dtype == 'string':
        y = pd.factorize(y)[0]

    logging.info("Training the model for hard negative sampling")
    model.fit(X, y)

    probs = model.predict_proba(X)[:, 1]
    difficulty = np.abs(probs - 0.5)

    hard_negatives = data_sample[(y == 0) & (difficulty < threshold)]
    positives = data_sample[y == 1]

    enriched_data = pd.concat([positives, hard_negatives])

    if enriched_data.empty:
        logging.warning("No hard negatives found or labels are not binary. Returning the original dataset.")
        enriched_data = data_sample

    train = enriched_data.sample(frac=train_frac, random_state=42)
    test = enriched_data.drop(train.index)

    return train, test


SAMPLING_METHODS = {
    "random": random_sampling,
    "balanced": balanced_sampling,
    "pattern": pattern_base_sampling,
    "hard_negative": hard_negative_sampling,
}
