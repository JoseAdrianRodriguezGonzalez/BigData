import logging
import warnings
import numpy as np
import pandas as pd
from sklearn.feature_selection import f_classif

warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn.linear_model._logistic")
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
logging.basicConfig(level=logging.INFO, format='%(message)s')

#--------------------------------------------------------------------------
#Detecta redundancia entre variables
def correlation_analysis(X, y=None, threshold=0.9):
    corr_matrix = X.corr(method="pearson")

    # pares altamente correlacionados (redundantes) por encima del umbral
    redundant_pairs = []
    cols = corr_matrix.columns
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            val = corr_matrix.iloc[i, j]
            if abs(val) >= threshold:
                redundant_pairs.append((cols[i], cols[j], float(val)))

    result = {
        "method": "correlation",
        "n_features": X.shape[1],
        "threshold": threshold,
        "n_redundant_pairs": len(redundant_pairs),
        "redundant_pairs_sample": redundant_pairs[:50],  # limitar tamaño del reporte
    }

    if y is not None:
        try:
            y_numeric = pd.Series(y).astype(float)
            target_corr = X.apply(lambda col: col.corr(y_numeric))
            top_corr_with_target = (
                target_corr.abs().sort_values(ascending=False).head(30)
            )
            result["top_features_correlated_with_target"] = {
                col: float(target_corr[col]) for col in top_corr_with_target.index
            }
        except Exception as e:
            logging.warning(f"target {e} cannot be converted to numeric for correlation analysis; skipping target correlation check.")
    logging.info(f"correlation: {len(redundant_pairs)} redundant pairs (|r| >= {threshold}).")
    return result

#ANOVA F-test (f_classif): mide si la media de cada variable difiere significativamente entre clases
def anova_f_test(X, y, top_k=30):
    f_scores, p_values = f_classif(X.fillna(0), y)
    ranking = pd.Series(f_scores, index=X.columns).sort_values(ascending=False)
    top_features = ranking.head(top_k)
    result = {
        "method": "ANOVA_F_test",
        "top_k": top_k,
        "top_features": {col: float(top_features[col]) for col in top_features.index},
        "p_values_top": {
            col: float(p_values[X.columns.get_loc(col)]) for col in top_features.index
        },
    }
    logging.info(f"ANOVA F-test: top feature = {top_features.index[0]} (F={top_features.iloc[0]:.2f})")
    return result

#Regularización L1 (vía LogisticRegression con penalty='l1') - los coeficientes que caen a 0 son las variables menos relevantes
def lasso_selection(X, y, alpha=0.01, top_k=30):
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X.fillna(0))

    model = LogisticRegression(
        penalty="l1", C=1.0 / alpha, solver="liblinear", max_iter=2000
    )
    model.fit(X_scaled, y)

    coefs = model.coef_[0] if model.coef_.shape[0] == 1 else np.mean(np.abs(model.coef_), axis=0)
    ranking = pd.Series(np.abs(coefs), index=X.columns).sort_values(ascending=False)
    n_zeroed = int(np.sum(coefs == 0))

    top_features = ranking.head(top_k)
    result = {
        "method": "Lasso_L1",
        "alpha": alpha,
        "n_features_zeroed": n_zeroed,
        "top_k": top_k,
        "top_features": {col: float(top_features[col]) for col in top_features.index},
    }
    logging.info(f"Lasso: {n_zeroed}/{X.shape[1]} coeficientes en 0 con alpha={alpha}.")
    return result

#Si xgboost está disponible, se usa también para comparar consistencia del ranking entre ambos modelos
def boosting_importance(X, y, top_k=30, n_estimators=200):
    rf = RandomForestClassifier(n_estimators=n_estimators, random_state=42, n_jobs=-1)
    rf.fit(X.fillna(0), y)
    rf_ranking = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)

    result = {
        "method": "boosting_importance",
        "top_k": top_k,
        "random_forest_top_features": {
            col: float(rf_ranking[col]) for col in rf_ranking.head(top_k).index
        },
    }

    try:
        import xgboost as xgb
        xgb_model = xgb.XGBClassifier(
            n_estimators=n_estimators, random_state=42, eval_metric="logloss",
            use_label_encoder=False,
        )
        xgb_model.fit(X.fillna(0), y)
        xgb_ranking = pd.Series(
            xgb_model.feature_importances_, index=X.columns
        ).sort_values(ascending=False)
        result["xgboost_top_features"] = {
            col: float(xgb_ranking[col]) for col in xgb_ranking.head(top_k).index
        }
        overlap = len(set(rf_ranking.head(top_k).index) & set(xgb_ranking.head(top_k).index))
        result["rf_xgb_top_k_overlap"] = overlap
        logging.info(f"Boosting importance: overlap RF/XGB en top-{top_k} = {overlap}.")
    except ImportError:
        logging.warning("xgboost is not installed. Skipping xgboost feature importance.")
    return result
