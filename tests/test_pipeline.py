"""
Unit and Integration Test Suite for Assignment 04
Covers Units I to V with automated pytest validation.
"""

import os
import sys
from pathlib import Path
import pytest
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from portfolio_engine.unit1_oop_wrangling import (
    TaxLot, FIFOTaxLotStrategy, LIFOTaxLotStrategy, TaxLotStrategyFactory,
    TaxLotLedger, compute_multicurrency_pnl_pipeline, reshape_currency_pnl_matrix,
    NegativeTaxLotInventoryError,
)
from portfolio_engine.unit2_stats_ml import (
    build_fama_french_design_matrices, fit_econometric_factor_model,
    fit_time_series_autoreg_arima, create_leak_free_pipeline
)
from portfolio_engine.unit3_vectorization import (
    benchmark_c_vs_fortran_layout, compute_cov_corr_c_vs_fortran,
    compute_strided_rolling_volatility, ewma_decay_weight_ufunc,
    compute_drawdown_ufunc_pipeline, run_parallel_monte_carlo_var
)
from portfolio_engine.unit4_storage_viz import (
    TICK_STRUCTURED_DTYPE, write_ticks_to_memmap, read_ticks_from_memmap,
    kupiec_pof_test_kernel, parallel_rolling_var_kernel,
)
from portfolio_engine.unit5_spark_dl import (
    DeepVolatilityForecaster, TimeSeriesSequenceDataset,
    train_keras_volatility_forecaster,
)
import torch


# ============================================================================
# UNIT I TESTS
# ============================================================================

def test_tax_lot_immutable_slots():
    lot = TaxLot("L1", "AAPL", pd.Timestamp("2024-01-01"), 100.0, 150.0, "USD")
    assert lot.total_cost == 15000.0
    with pytest.raises(Exception):
        lot.shares = 200.0  # Frozen dataclass


def test_fifo_lifo_relief_difference():
    fifo_ledger = TaxLotLedger(strategy=FIFOTaxLotStrategy())
    lifo_ledger = TaxLotLedger(strategy=LIFOTaxLotStrategy())

    lot1 = TaxLot("L1", "MSFT", pd.Timestamp("2024-01-01"), 100.0, 300.0, "USD")
    lot2 = TaxLot("L2", "MSFT", pd.Timestamp("2024-01-02"), 100.0, 350.0, "USD")

    fifo_ledger.add_lot(lot1)
    fifo_ledger.add_lot(lot2)
    lifo_ledger.add_lot(lot1)
    lifo_ledger.add_lot(lot2)

    fifo_records = fifo_ledger.execute_sell("MSFT", 100.0, 400.0, pd.Timestamp("2024-01-03"))
    lifo_records = lifo_ledger.execute_sell("MSFT", 100.0, 400.0, pd.Timestamp("2024-01-03"))

    # FIFO matches L1 (cost 300 -> pnl 100 * 100 = 10,000)
    assert fifo_records[0].cost_basis_per_share == 300.0
    assert fifo_records[0].realized_pnl == 10000.0

    # LIFO matches L2 (cost 350 -> pnl 100 * 50 = 5,000)
    assert lifo_records[0].cost_basis_per_share == 350.0
    assert lifo_records[0].realized_pnl == 5000.0


def test_negative_inventory_exception():
    ledger = TaxLotLedger()
    lot = TaxLot("L1", "NVDA", pd.Timestamp("2024-01-01"), 50.0, 500.0, "USD")
    ledger.add_lot(lot)
    with pytest.raises(NegativeTaxLotInventoryError):
        ledger.execute_sell("NVDA", 100.0, 550.0, pd.Timestamp("2024-01-02"))


# ============================================================================
# UNIT II TESTS
# ============================================================================

def test_patsy_design_matrices():
    df = pd.DataFrame({
        "excess_return": np.random.randn(100),
        "mkt_rf": np.random.randn(100),
        "smb": np.random.randn(100),
        "hml": np.random.randn(100),
        "rmw": np.random.randn(100),
        "cma": np.random.randn(100),
        "asset_class": np.random.choice(["Equity", "FixedIncome"], size=100),
    })
    y, X, y_info, X_info = build_fama_french_design_matrices(df)
    assert X.shape[0] == 100
    assert "mkt_rf" in X_info.column_names


def test_statsmodels_hac_diagnostics():
    df = pd.DataFrame({
        "excess_return": np.random.randn(150),
        "mkt_rf": np.random.randn(150),
        "smb": np.random.randn(150),
        "hml": np.random.randn(150),
        "rmw": np.random.randn(150),
        "cma": np.random.randn(150),
        "asset_class": np.random.choice(["Equity", "FixedIncome"], size=150),
    })
    res = fit_econometric_factor_model(df, max_hac_lags=3)
    assert "rsquared" in res
    assert "arch_test" in res
    assert "durbin_watson" in res


# ============================================================================
# UNIT III TESTS
# ============================================================================

def test_numpy_c_f_benchmarks():
    bench = benchmark_c_vs_fortran_layout(n_days=100, n_assets=20, iterations=3)
    assert "row_speedup_c_over_f" in bench
    assert bench["c_order"]["flags_c_contiguous"] is True
    assert bench["fortran_order"]["flags_f_contiguous"] is True


def test_ufunc_drawdowns():
    cum_ret = np.array([1.0, 1.05, 1.10, 0.95, 0.90, 1.00, 1.15, 1.05])
    breaks = np.array([0, 4])
    dd = compute_drawdown_ufunc_pipeline(cum_ret, breaks)
    assert dd["max_drawdown"] < 0.0
    assert len(dd["segment_worst_drawdowns"]) == 2


def test_numba_guvectorize_monte_carlo():
    mc = run_parallel_monte_carlo_var(n_simulations=500, horizon_days=50, s0=100.0)
    assert mc["n_paths"] == 500
    assert mc["var_relative"] > 0.0
    assert mc["cvar_relative"] >= mc["var_relative"]


# ============================================================================
# UNIT IV TESTS
# ============================================================================

def test_structured_memmap_io(tmp_path):
    mmap_file = tmp_path / "test.mmap"
    records = np.zeros(5, dtype=TICK_STRUCTURED_DTYPE)
    records["ticker"] = b"SPY"
    records["price"] = 500.0
    write_ticks_to_memmap(mmap_file, records)
    read_data = read_ticks_from_memmap(mmap_file, 5)
    assert read_data[0]["price"] == 500.0
    assert read_data[0]["ticker"] == b"SPY"


def test_kupiec_pof_kernel():
    actual_returns = np.array([-0.03, 0.01, 0.02, -0.04, 0.01, -0.01])
    predicted_var = np.array([0.02, 0.02, 0.02, 0.02, 0.02, 0.02])
    n_obs, n_exc, p_hat, lr, p_val = kupiec_pof_test_kernel(actual_returns, predicted_var, alpha=0.05)
    assert n_obs == 6
    assert n_exc == 2  # -0.03 and -0.04 exceed 0.02
    assert p_hat == 2.0 / 6.0


# ============================================================================
# UNIT V TESTS
# ============================================================================

def test_pytorch_deep_volatility_forecaster():
    model = DeepVolatilityForecaster(input_dim=5, hidden_dim=16, num_layers=1)
    dummy_input = torch.randn(8, 20, 5)  # batch_size=8, seq_len=20, input_dim=5
    out = model(dummy_input)
    assert out.shape == (8, 1)
    assert torch.all(out >= 0.0)  # Softplus non-negative constraint


def test_factory_and_reshape_and_strided_and_parallel_njit_and_keras():
    assert isinstance(TaxLotStrategyFactory.create("FIFO"), FIFOTaxLotStrategy)
    assert isinstance(TaxLotStrategyFactory.create("LIFO"), LIFOTaxLotStrategy)

    cov_res = compute_cov_corr_c_vs_fortran(n_days=200, n_assets=10)
    assert cov_res["cov_shape"] == (10, 10)

    rets = np.random.normal(0.0, 0.01, size=100)
    strided = compute_strided_rolling_volatility(rets, window=10)
    assert strided["shares_memory"] is True
    assert ewma_decay_weight_ufunc(np.array([0.0, 1.0]), 5.0).shape == (2,)

    var_series = parallel_rolling_var_kernel(rets, window=10)
    assert var_series.shape == (100,)
    assert np.all(var_series > 0.0)

    x_feat = np.random.randn(80, 5)
    y_vol = np.abs(np.random.randn(80)) * 0.05 + 0.1
    k_res = train_keras_volatility_forecaster(x_feat, y_vol, seq_len=10, epochs=2, batch_size=16)
    assert k_res["val_rmse"] >= 0.0
