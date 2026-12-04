import numpy as np
import pandas as pd
import patsy
import statsmodels.api as sm
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.stats.stattools import durbin_watson, jarque_bera
from statsmodels.tsa.ar_model import AutoReg
from statsmodels.tsa.arima.model import ARIMA
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import ElasticNetCV, RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DEFAULT_FF_FORMULA = "excess_return ~ (mkt_rf + smb + hml + rmw + cma) * C(asset_class) + I(mkt_rf**2)"


def build_fama_french_design_matrices(df, formula=DEFAULT_FF_FORMULA):
    """Build Patsy response and design matrices with factor interactions and contrasts."""
    y, X = patsy.dmatrices(formula, data=df, return_type="dataframe")
    return np.asarray(y).ravel(), np.asarray(X), y.design_info, X.design_info


def fit_econometric_factor_model(df, formula=DEFAULT_FF_FORMULA, max_hac_lags=5):
    """Fit Fama-French OLS with Newey-West HAC standard errors and residual diagnostics."""
    y, X, _, X_info = build_fama_french_design_matrices(df, formula)
    results_hac = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": max_hac_lags})
    residuals = results_hac.resid

    arch_stat, arch_pvalue, _, _ = het_arch(residuals, nlags=max_hac_lags)
    lb_df = acorr_ljungbox(residuals, lags=[max_hac_lags, max_hac_lags * 2], return_df=True)
    dw_stat = durbin_watson(residuals)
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


def fit_time_series_autoreg_arima(series, ar_lags=5, arima_order=(2, 0, 1), arch_lags=5):
    """Fit AutoReg and ARIMA models and check ARIMA residuals for ARCH effects."""
    series_clean = series.dropna()
    ar_model = AutoReg(series_clean, lags=ar_lags).fit()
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


def create_leak_free_pipeline(numeric_features, categorical_features, model_type="elasticnet"):
    """Wrap scaling, one-hot encoding, and regularized regression in a sklearn Pipeline."""
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), categorical_features),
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
        regressor = RidgeCV(alphas=np.logspace(-3, 3, 25), cv=5)

    return Pipeline(steps=[("preprocessor", preprocessor), ("regressor", regressor)])


def evaluate_rolling_out_of_sample(df, target_col, feature_cols, cat_cols, n_splits=5):
    """Walk-forward cross-validation using TimeSeriesSplit to prevent lookahead leakage."""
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

        pipe = create_leak_free_pipeline(feature_cols, cat_cols, model_type="elasticnet")
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)

        fold_metrics.append({
            "fold": fold + 1,
            "train_size": len(train_idx),
            "test_size": len(test_idx),
            "r2": float(r2_score(y_test, y_pred)),
            "rmse": float(np.sqrt(mean_squared_error(y_test, y_pred))),
            "mae": float(mean_absolute_error(y_test, y_pred)),
        })
        all_y_true.extend(y_test)
        all_y_pred.extend(y_pred)

    return {
        "fold_metrics": fold_metrics,
        "overall_r2": float(r2_score(all_y_true, all_y_pred)),
        "overall_rmse": float(np.sqrt(mean_squared_error(all_y_true, all_y_pred))),
        "overall_mae": float(mean_absolute_error(all_y_true, all_y_pred)),
        "all_y_true": np.array(all_y_true),
        "all_y_pred": np.array(all_y_pred),
    }
