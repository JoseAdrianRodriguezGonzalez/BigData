import krippendorff
import pingouin as pg
import pandas as pd
from scipy.stats import spearmanr

def alpha_krippendorff(ratings):
    """
    Calcula el alfa de Krippendorff ordinal.

    ratings: lista de listas, donde cada sublista representa las calificaciones de un evaluador para diferentes elementos.
    """

    import numpy as np
    data = np.array(ratings, dtype=float)

    return krippendorff.alpha(
        reliability_data=data,
        level_of_measurement="ordinal"
    )


def alpha_cronbach(ratings):
    """
    Calcula el alfa de Cronbach.
    raitings: lista de listas, donde cada sublista representa las calificaciones de un evaluador para diferentes elementos.
    edit: se cambio a la matriz transpuesta por el como se esta usando
    """

    data = pd.DataFrame(ratings).T

    alfa, ci = pg.cronbach_alpha(data=data)

    return alfa
    
    
def precision_5(prediction, ground_truth):
    prediccion_5 = prediction[:5]
    precision = len([p for p in prediccion_5 if p in ground_truth]) / 5
    return precision
         


import numpy as np

def dcg_at_k(relevances: list[float], k: int = 5) -> float:
    """
    Calcula Discounted Cumulative Gain.
    """
    relevances = np.asarray(relevances[:k], dtype=float)

    if np.any(relevances < 0):
        raise ValueError("Las relevancias no pueden ser negativas.")

    positions = np.arange(1, len(relevances) + 1)

    discounts = np.log2(positions + 1)

    gains = (2 ** relevances - 1) / discounts

    return float(np.sum(gains))


def ndcg_at_k(relevances: list[float], k: int = 5) -> float:
    """
    Calcula Normalized Discounted Cumulative Gain.
    """

    dcg = dcg_at_k(relevances, k)

    ideal_relevances = sorted(
        relevances,
        reverse=True
    )[:k]

    idcg = dcg_at_k(ideal_relevances, k)

    if idcg == 0:
        return 0.0

    return dcg / idcg

def spearman_corr(df):
    df = pd.DataFrame(df)
    return df.corr(method="spearman")

            
    
def main():
    ratings = [
        [3, 3, 2, 1, 0],
        [3, 2, 2, 1, 0],
        [3, 3, 2, 0, 0]
    ]

    krippendorff_result = alpha_krippendorff(ratings)
    cronbach_result = alpha_cronbach(ratings)

    print(f"Krippendorff: {krippendorff_result:.4f}")
    print(f"Cronbach: {cronbach_result:.4f}")

if __name__ == "__main__":
    main()