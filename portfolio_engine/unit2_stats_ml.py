"""
Unit II: Statistical & ML Modeling Component (6 Marks)
Course Outcome Alignment: CO2 (Patsy Formulas, statsmodels, scikit-learn)

Key Deliverables:
1. Declarative Patsy Factor-Exposure Formulas:
   - Multi-factor model specification: Fama-French 5 factors + quadratic market term + asset class contrasts
   - Strict design matrix extraction with patsy.dmatrices()
2. statsmodels Econometric & Time-Series Diagnostics:
   - OLS with Newey-West HAC (Heteroskedasticity & Autocorrelation Consistent) covariance
   - AutoReg / ARIMA mean equations for realized return series
   - Engle's ARCH test (het_arch) for volatility clustering
   - Ljung-Box test for serial correlation and Durbin-Watson statistics
3. Leak-Free scikit-learn Pipeline:
   - ColumnTransformer (StandardScaler + OneHotEncoder)
   - RidgeCV vs. ElasticNetCV regularized linear modeling
   - TimeSeriesSplit cross-validation strictly preventing temporal look-ahead leakage
"""

from __future__ import annotations
from typing import Dict, Any, Tuple
import numpy as np
import pandas as pd
import patsy
import statsmodels.api as sm
from statsmodels.stats.diagnostic import het_arch, acorr_ljungbox
from statsmodels.stats.stattools import durbin_watson, jarque_bera
from statsmodels.tsa.ar_model import AutoReg
from statsmodels.tsa.arima.model import ARIMA
from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import RidgeCV, ElasticNetCV
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder


# ============================================================================
# 1. PATSY DESIGN MATRIX SPECIFICATION
# ============================================================================

def build_fama_french_design_matrices(
    df: pd.DataFrame,
    formula: str = "excess_return ~ (mkt_rf + smb + hml + rmw + cma) * C(asset_class) + I(mkt_rf**2)",
) -> Tuple[np.ndarray, np.ndarray, patsy.DesignInfo, patsy.DesignInfo]:
    """
    Constructs declarative design matrices using Patsy.
    Incorporates Fama-French 5-factor exposures, non-linear squared market returns,
    and categorical treatment contrasts across asset classes.
    """
    y, X = patsy.dmatrices(formula, data=df, return_type="dataframe")
    y_info = y.design_info
    X_info = X.design_info
    return np.asarray(y).ravel(), np.asarray(X), y_info, X_info


# ============================================================================
# 2. STATSMODELS ECONOMETRIC & RESIDUAL DIAGNOSTICS
# ============================================================================

def fit_econometric_factor_model(
    df: pd.DataFrame,
    formula: str = "excess_return ~ (mkt_rf + smb + hml + rmw + cma) * C(asset_class) + I(mkt_rf**2)",
    max_hac_lags: int = 5,
) -> Dict[str, Any]:
    """
    Fits an OLS factor-exposure regression with Newey-West HAC covariance adjustments,
    and computes diagnostic hypothesis tests:
    - ARCH test for autoregressive conditional heteroskedasticity
    - Ljung-Box test for residual autocorrelation
    - Durbin-Watson statistic
    - Jarque-Bera normality test
    """
    y, X, y_info, X_info = build_fama_french_design_matrices(df, formula)

    # Fit OLS with Newey-West HAC covariance
    ols_model = sm.OLS(y, X)
    results_hac = ols_model.fit(cov_type="HAC", cov_kwds={"maxlags": max_hac_lags})

    residuals = results_hac.resid

    # 1. Engle's LM test for ARCH effects
    arch_stat, arch_pvalue, f_stat, f_pvalue = het_arch(residuals, nlags=max_hac_lags)

    # 2. Ljung-Box test for serial correlation
    lb_df = acorr_ljungbox(residuals, lags=[max_hac_lags, max_hac_lags * 2], return_df=True)

    # 3. Durbin-Watson statistic
    dw_stat = durbin_watson(residuals)

    # 4. Jarque-Bera test for residual normality
    jb_stat, jb_pvalue, skew, kurtosis = jarque_bera(residuals)

    return {
        "summary": results_hac.summary().as_text(),
        "params": dict(zip(X_info.column_names, results_hac.params)),
        "pvalues": dict(zip(X_info.column_names, results_hac.pvalues)),
        "rsquared": float(results_hac.rsquared),
        "rsquared_adj": float(results_hac.rsquared_adj),
        "fvalue": float(results_hac.fvalue),
        "aic": float(results_hac.aic),
        "bic": float(results_hac.bic),
        "arch_test": {
            "lm_stat": float(arch_stat),
            "p_value": float(arch_pvalue),
            "has_arch_effect": bool(arch_pvalue < 0.05),
        },
        "ljung_box": {
            "lags": lb_df.index.tolist(),
            "lb_stat": lb_df["lb_stat"].tolist(),
            "p_value": lb_df["lb_pvalue"].tolist(),
        },
        "durbin_watson": float(dw_stat),
        "jarque_bera": {
            "jb_stat": float(jb_stat),
            "p_value": float(jb_pvalue),
            "skewness": float(skew),
            "kurtosis": float(kurtosis),
        },
        "residuals": residuals,
        "results_obj": results_hac,
    }


def fit_time_series_autoreg_arima(
    series: pd.Series,
    ar_lags: int = 5,
    arima_order: Tuple[int, int, int] = (2, 0, 1),
    arch_lags: int = 5,
) -> Dict[str, Any]:
    """
    Fits AutoReg and ARIMA mean equations to model univariate return and volatility dynamics,
    and runs Engle's ARCH LM heteroskedasticity test + Ljung-Box test on ARIMA residuals.
    """
    series_clean = series.dropna()

    # 1. AutoReg model
    ar_model = AutoReg(series_clean, lags=ar_lags).fit()

    # 2. ARIMA model
    arima_model = ARIMA(series_clean, order=arima_order).fit()
    arima_resid = np.asarray(arima_model.resid)
    arch_stat, arch_pvalue, _, _ = het_arch(arima_resid, nlags=arch_lags)
    lb_df = acorr_ljungbox(arima_resid, lags=[arch_lags], return_df=True)

    return {
        "autoreg": {
            "params": ar_model.params.to_dict(),
            "aic": float(ar_model.aic),
            "bic": float(ar_model.bic),
        },
        "arima": {
            "params": arima_model.params.to_dict(),
            "aic": float(arima_model.aic),
            "bic": float(arima_model.bic),
            "arch_lm_stat": float(arch_stat),
            "arch_p_value": float(arch_pvalue),
            "ljung_box_p_value": float(lb_df["lb_pvalue"].iloc[0]),
        },
    }


# ============================================================================
# 3. LEAK-FREE SCIKIT-LEARN PIPELINE WITH TIME-SERIES CV
# ============================================================================

def create_leak_free_pipeline(
    numeric_features: list[str],
    categorical_features: list[str],
    model_type: str = "elasticnet",
) -> Pipeline:
    """
    Builds an end-to-end scikit-learn Pipeline with strict ColumnTransformer preprocessing:
    - StandardScaler on numerical macro/factor variables
    - OneHotEncoder on categorical features
    - Cross-validated regularized regression estimator
    Guarantees no future data leakage across train/validation splits.
    """
    numeric_transformer = StandardScaler()
    categorical_transformer = OneHotEncoder(drop="first", handle_unknown="ignore")

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )

    if model_type == "elasticnet":
        regressor = ElasticNetCV(
            l1_ratio=[0.1, 0.5, 0.7, 0.9, 0.99],
            alphas=np.logspace(-4, 2, 20),
            cv=5,
            random_state=42,
            max_iter=5000,
        )
    else:
        regressor = RidgeCV(
            alphas=np.logspace(-3, 3, 25),
            cv=5,
        )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", regressor),
        ]
    )
    return pipeline


def evaluate_rolling_out_of_sample(
    df: pd.DataFrame,
    target_col: str,
    feature_cols: list[str],
    cat_cols: list[str],
    n_splits: int = 5,
) -> Dict[str, Any]:
    """
    Evaluates factor return predictions using strict walk-forward TimeSeriesSplit.
    Validates true out-of-sample performance without future lookahead bias.
    """
    df_sorted = df.sort_values("timestamp").copy()
    X = df_sorted[feature_cols + cat_cols]
    y = df_sorted[target_col].values

    tscv = TimeSeriesSplit(n_splits=n_splits)
    fold_metrics = []

    all_y_true = []
    all_y_pred = []

    for fold, (train_idx, test_idx) in enumerate(tscv.split(X)):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        pipe = create_leak_free_pipeline(
            numeric_features=feature_cols,
            categorical_features=cat_cols,
            model_type="elasticnet",
        )
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)

        r2 = r2_score(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        mae = mean_absolute_error(y_test, y_pred)

        fold_metrics.append({
            "fold": fold + 1,
            "train_size": len(train_idx),
            "test_size": len(test_idx),
            "r2": float(r2),
            "rmse": float(rmse),
            "mae": float(mae),
        })

        all_y_true.extend(y_test)
        all_y_pred.extend(y_pred)

    overall_r2 = r2_score(all_y_true, all_y_pred)
    overall_rmse = np.sqrt(mean_squared_error(all_y_true, all_y_pred))
    overall_mae = mean_absolute_error(all_y_true, all_y_pred)

    return {
        "fold_metrics": fold_metrics,
        "overall_r2": float(overall_r2),
        "overall_rmse": float(overall_rmse),
        "overall_mae": float(overall_mae),
        "all_y_true": np.array(all_y_true),
        "all_y_pred": np.array(all_y_pred),
    }
