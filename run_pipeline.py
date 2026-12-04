#!/usr/bin/env python3
import json
import os
import shutil
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
os.chdir(PROJECT_ROOT)
sys.path.insert(0, str(PROJECT_ROOT))

if not os.environ.get("JAVA_HOME") and Path("/opt/homebrew/opt/openjdk").exists():
    os.environ["JAVA_HOME"] = "/opt/homebrew/opt/openjdk"
    os.environ["PATH"] = f"/opt/homebrew/opt/openjdk/bin:{os.environ.get('PATH', '')}"

os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

from generate_synthetic_data import generate_market_dataset
from portfolio_engine.tax_lot_ledger import (
    NegativeTaxLotInventoryError,
    SafeFXFeedLoader,
    TaxLot,
    TaxLotLedger,
    TaxLotStrategyFactory,
    compute_multicurrency_pnl_pipeline,
    reshape_currency_pnl_matrix,
)
from portfolio_engine.factor_models import (
    build_fama_french_design_matrices,
    evaluate_rolling_out_of_sample,
    fit_econometric_factor_model,
    fit_time_series_autoreg_arima,
)
from portfolio_engine.risk_kernels import (
    benchmark_c_vs_fortran_layout,
    compute_cov_corr_c_vs_fortran,
    compute_drawdown_ufunc_pipeline,
    compute_pairwise_outer_spreads,
    compute_strided_rolling_volatility,
    ewma_decay_weight_ufunc,
    run_parallel_monte_carlo_var,
)
from portfolio_engine.storage_viz import (
    TICK_STRUCTURED_DTYPE,
    kupiec_pof_test_kernel,
    parallel_rolling_var_kernel,
    persist_portfolio_to_hdf5,
    plot_portfolio_risk_dashboard,
    read_dataset_from_hdf5,
    read_ticks_from_memmap,
    write_ticks_to_memmap,
)
from portfolio_engine.distributed_vol import (
    run_pyspark_rolling_beta_pipeline,
    train_deep_volatility_forecaster,
    train_keras_volatility_forecaster,
)


def main():
    t_start = time.perf_counter()
    artifacts_dir = PROJECT_ROOT / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    print("Generating synthetic multi-currency market dataset...")
    data_files = generate_market_dataset(output_dir=artifacts_dir, n_days=504, random_seed=42)
    trades_df = pd.read_parquet(data_files["trades_parquet"])
    fx_df = pd.read_csv(data_files["fx_csv"])
    ff_df = pd.read_csv(data_files["fama_french_csv"])
    print(f"Loaded {len(trades_df):,} trades, {len(fx_df):,} FX quotes, {len(ff_df):,} factor rows.")

    print("\n[1/5] Tax-Lot Accounting & Multi-Currency P&L Attribution")
    with SafeFXFeedLoader(data_files["fx_json"]) as fx_loader:
        eur_usd = fx_loader.get_rate("EUR", "USD")
        usd_jpy = fx_loader.get_rate("USD", "JPY")
        print(f"FX rates: EUR->USD={eur_usd:.4f}, USD->JPY={usd_jpy:.2f}")

    fifo_ledger = TaxLotLedger(strategy=TaxLotStrategyFactory.create("FIFO"))
    lifo_ledger = TaxLotLedger(strategy=TaxLotStrategyFactory.create("LIFO"))
    sample_lots = [
        TaxLot("LOT_001", "AAPL", pd.Timestamp("2024-01-05 10:00:00"), 100.0, 180.0, "USD"),
        TaxLot("LOT_002", "AAPL", pd.Timestamp("2024-01-10 10:00:00"), 100.0, 185.0, "USD"),
        TaxLot("LOT_003", "AAPL", pd.Timestamp("2024-01-15 10:00:00"), 100.0, 190.0, "USD"),
    ]
    for lot in sample_lots:
        fifo_ledger.add_lot(lot)
        lifo_ledger.add_lot(lot)

    sell_time = pd.Timestamp("2024-01-20 15:00:00")
    fifo_pnl = sum(r.realized_pnl for r in fifo_ledger.execute_sell("AAPL", 150.0, 195.0, sell_time))
    lifo_pnl = sum(r.realized_pnl for r in lifo_ledger.execute_sell("AAPL", 150.0, 195.0, sell_time))
    print(f"FIFO P&L: ${fifo_pnl:,.2f} | LIFO P&L: ${lifo_pnl:,.2f} | Remaining AAPL: {fifo_ledger.get_ticker_inventory('AAPL'):.1f}")

    try:
        fifo_ledger.execute_sell("AAPL", 5000.0, 200.0, sell_time)
    except NegativeTaxLotInventoryError as exc:
        print(f"Inventory guard verified: {exc}")

    pnl_summary = compute_multicurrency_pnl_pipeline(trades_df, fx_df, base_currency="USD")
    ccy_matrix = reshape_currency_pnl_matrix(pnl_summary)
    print(f"Aggregated {len(pnl_summary):,} cohorts; reshaped currency matrix {ccy_matrix.shape}.")

    print("\n[2/5] Factor Econometrics & Time-Series Validation")
    y_vec, X_mat, _, X_info = build_fama_french_design_matrices(ff_df)
    ols_diag = fit_econometric_factor_model(ff_df, max_hac_lags=5)
    print(f"Design matrix {X_mat.shape} | OLS HAC R2={ols_diag['rsquared']:.4f}, DW={ols_diag['durbin_watson']:.3f}, ARCH p={ols_diag['arch_test']['p_value']:.4e}")

    ts_results = fit_time_series_autoreg_arima(ff_df["realized_vol"], ar_lags=3, arima_order=(2, 0, 1))
    print(f"AutoReg AIC={ts_results['autoreg']['aic']:.2f} | ARIMA AIC={ts_results['arima']['aic']:.2f}, ARCH p={ts_results['arima']['arch_p_value']:.4e}")

    eval_res = evaluate_rolling_out_of_sample(
        ff_df, "excess_return", ["mkt_rf", "smb", "hml", "rmw", "cma"], ["asset_class"], n_splits=5
    )
    print(f"TimeSeriesSplit OOS R2={eval_res['overall_r2']:.4f}, RMSE={eval_res['overall_rmse']:.6f}")
    (artifacts_dir / "ols_summary.txt").write_text(ols_diag["summary"] + "\n", encoding="utf-8")

    print("\n[3/5] Vectorized NumPy Kernels & Antithetic Monte Carlo")
    layout_bench = benchmark_c_vs_fortran_layout(n_days=10000, n_assets=200, iterations=15)
    cov_bench = compute_cov_corr_c_vs_fortran(n_days=5000, n_assets=120)
    strided_vol = compute_strided_rolling_volatility(ff_df["excess_return"].values, window=21)
    ewma_w = ewma_decay_weight_ufunc(np.arange(10, dtype=np.float64), 10.0)
    print(
        f"C vs F row speedup={layout_bench['row_speedup_c_over_f']:.2f}x | "
        f"Cov {cov_bench['cov_shape']} C={cov_bench['c_cov_corr_time_sec']*1000:.2f}ms | "
        f"Strided view {strided_vol['window_view_shape']} (shares_memory={strided_vol['shares_memory']}, EWMA sum={ewma_w.sum():.4f})"
    )

    cum_returns = np.cumprod(1.0 + ff_df["excess_return"].values)
    dd_metrics = compute_drawdown_ufunc_pipeline(cum_returns, np.array([0, 126, 252, 378]))
    spreads_matrix = compute_pairwise_outer_spreads(trades_df.groupby("ticker")["price"].last().values)
    mc_res = run_parallel_monte_carlo_var(n_simulations=10000, horizon_days=252, s0=100000.0, mu=0.08, sigma=0.18, alpha=0.05)
    print(
        f"Max drawdown={dd_metrics['max_drawdown']*100:.2f}% | Spreads={spreads_matrix.shape} | "
        f"MC 95% VaR={mc_res['var_relative']*100:.2f}% (${mc_res['var_dollar']:,.2f}), CVaR={mc_res['cvar_relative']*100:.2f}%"
    )

    print("\n[4/5] Out-of-Core Storage, Kupiec Backtesting & Dashboard")
    memmap_path = artifacts_dir / "ticks_stream.mmap"
    n_ticks = min(len(trades_df), 50000)
    structured_records = np.zeros(n_ticks, dtype=TICK_STRUCTURED_DTYPE)
    for i in range(n_ticks):
        row = trades_df.iloc[i]
        structured_records[i] = (
            pd.Timestamp(row["timestamp"]).value,
            row["ticker"].encode("utf-8"),
            row["currency"].encode("utf-8"),
            row["price"],
            row["volume"],
            1,
        )
    write_ticks_to_memmap(memmap_path, structured_records)
    read_mmap = read_ticks_from_memmap(memmap_path, n_ticks)

    h5_path = artifacts_dir / "portfolio_store.h5"
    hdf5_data = {
        "US_Equity": {
            "AAPL": {"prices": trades_df[trades_df["ticker"] == "AAPL"]["price"].values, "currency": "USD"},
            "MSFT": {"prices": trades_df[trades_df["ticker"] == "MSFT"]["price"].values, "currency": "USD"},
        },
        "EU_Equity": {
            "SAP": {"prices": trades_df[trades_df["ticker"] == "SAP"]["price"].values, "currency": "EUR"},
        },
        "FX": {
            "EURUSD": {"rates": fx_df[fx_df["currency"] == "EUR"]["fx_rate_to_usd"].values, "currency": "EUR"},
            "GBPUSD": {"rates": fx_df[fx_df["currency"] == "GBP"]["fx_rate_to_usd"].values, "currency": "GBP"},
            "JPYUSD": {"rates": fx_df[fx_df["currency"] == "JPY"]["fx_rate_to_usd"].values, "currency": "JPY"},
        },
    }
    persist_portfolio_to_hdf5(h5_path, hdf5_data, compression="gzip")
    aapl_h5 = read_dataset_from_hdf5(h5_path, "US_Equity", "AAPL", "prices")

    realized_rets = ff_df["excess_return"].values
    var_99 = parallel_rolling_var_kernel(realized_rets, window=21, z_score=2.3263)
    n_obs, n_exc, p_hat, lr_stat, p_val = kupiec_pof_test_kernel(realized_rets, var_99, alpha=0.01)
    status = "ACCEPTED" if p_val >= 0.05 else "REJECTED"
    print(f"Memmap ticks={len(read_mmap):,} | HDF5 AAPL={len(aapl_h5):,} | Kupiec 99% VaR: {n_exc}/{n_obs} ({p_hat*100:.2f}%), LR={lr_stat:.4f}, p={p_val:.4f} [{status}]")

    dashboard_path = artifacts_dir / "portfolio_risk_dashboard.png"
    plot_portfolio_risk_dashboard(
        returns_series=realized_rets,
        cumulative_pnl=cum_returns * 100000.0,
        var_99_series=var_99,
        rolling_vol=ff_df["realized_vol"].values,
        factor_betas={"Mkt-RF": 1.08, "SMB": 0.24, "HML": -0.16, "RMW": 0.29, "CMA": -0.11},
        output_png_path=dashboard_path,
        title="Multi-Currency Portfolio Attribution & VaR Dashboard",
    )
    print(f"Saved dashboard to {dashboard_path}")

    print("\n[5/5] Distributed PySpark Rolling Beta & Deep Volatility Models")
    spark_res = run_pyspark_rolling_beta_pipeline(
        data_files["trades_parquet"],
        fama_french_csv_path=data_files["fama_french_csv"],
        partitioned_output_dir=artifacts_dir / "trades_partitioned.parquet",
    )
    print(f"PySpark processed {spark_res['row_count']:,} partitioned rows.")
    print(spark_res["sample_dataframe"][["ticker", "trade_date", "asset_return", "rolling_volatility", "rolling_beta"]].head(3))
    (artifacts_dir / "catalyst_plan.txt").write_text(spark_res["catalyst_plan"], encoding="utf-8")

    X_features = ff_df[["mkt_rf", "smb", "hml", "rmw", "cma"]].values
    y_target_vol = ff_df["realized_vol"].values
    pt_res = train_deep_volatility_forecaster(X_features, y_target_vol, seq_len=20, epochs=12, batch_size=32, lr=1e-3)
    kr_res = train_keras_volatility_forecaster(X_features, y_target_vol, seq_len=20, epochs=12, batch_size=32, lr=1e-3)
    print(f"PyTorch BiLSTM Val RMSE={pt_res['val_rmse']:.6f}, MAE={pt_res['val_mae']:.6f}")
    print(f"Keras GRU ({kr_res['backend']}) Val RMSE={kr_res['val_rmse']:.6f}, MAE={kr_res['val_mae']:.6f}")

    wheel_files = list((PROJECT_ROOT / "dist").glob("*.whl"))
    if wheel_files:
        whl_path = wheel_files[0]
        shutil.copy2(whl_path, artifacts_dir / whl_path.name)
        print(f"Wheel artifact synced: {whl_path.name} ({whl_path.stat().st_size / 1024:.1f} KB)")

    summary_payload = {
        "n_trades": len(trades_df),
        "n_fx_quotes": len(fx_df),
        "fifo_pnl_150_aapl": round(float(fifo_pnl), 2),
        "lifo_pnl_150_aapl": round(float(lifo_pnl), 2),
        "ols_hac_r2": round(ols_diag["rsquared"], 4),
        "durbin_watson": round(ols_diag["durbin_watson"], 3),
        "sklearn_oos_r2": round(eval_res["overall_r2"], 4),
        "mc_var_95_pct": round(mc_res["var_relative"] * 100.0, 2),
        "mc_cvar_95_pct": round(mc_res["cvar_relative"] * 100.0, 2),
        "kupiec_99_var_violations": int(n_exc),
        "kupiec_p_value": round(float(p_val), 4),
        "pyspark_rows": int(spark_res["row_count"]),
        "pytorch_bilstm_rmse": round(pt_res["val_rmse"], 6),
        "keras_gru_rmse": round(kr_res["val_rmse"], 6),
    }
    (artifacts_dir / "summary.json").write_text(json.dumps(summary_payload, indent=2) + "\n", encoding="utf-8")

    print(f"\nPipeline finished in {time.perf_counter() - t_start:.2f}s.")


if __name__ == "__main__":
    main()
