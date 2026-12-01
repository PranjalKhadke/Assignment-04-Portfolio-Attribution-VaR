"""
Unit III: Advanced NumPy & Numba Vectorization Component (6 Marks)
Course Outcome Alignment: CO3 (ndarray Strides, C/F Order, Broadcasting, ufuncs, @vectorize)

Key Deliverables:
1. Memory Strides & C vs. Fortran Layout Benchmark:
   - Quantitative profiling of cache hit/miss behavior on C-contiguous vs. Fortran-contiguous return tensors
   - Zero-copy stride manipulation demonstrating memory buffer strides
2. ufunc Methods (reduceat, accumulate, outer) for Portfolio Drawdowns:
   - Running High-Water Mark (HWM) via np.maximum.accumulate
   - Regime-segmented maximum drawdown intervals via np.maximum.reduceat
   - Pairwise cross-asset spread matrices via ufunc.outer
3. Numba Parallel @guvectorize Kernel:
   - Antithetic Monte Carlo path generation for multi-asset geometric Brownian motion
   - Multi-threaded execution bypassing Python GIL
"""

from __future__ import annotations
import time
from typing import Dict, Any, Tuple
import numpy as np
from numpy.lib.stride_tricks import as_strided
from numba import guvectorize, vectorize, float64, int64


# ============================================================================
# 1. MEMORY LAYOUT (C vs. FORTRAN) & STRIDE PROFILING
# ============================================================================

def benchmark_c_vs_fortran_layout(
    n_days: int = 10000,
    n_assets: int = 500,
    iterations: int = 20,
) -> Dict[str, Any]:
    """
    Profiles cache efficiency across C-contiguous (row-major) and
    Fortran-contiguous (column-major) multi-asset return tensors.

    Demonstrates:
    - In C-order, row operations (cross-asset portfolio weights at time t) traverse contiguous RAM.
    - In F-order, column operations (single asset time-series statistics) traverse contiguous RAM.
    """
    np.random.seed(42)
    # Generate continuous random returns
    raw_data = np.random.randn(n_days, n_assets).astype(np.float64)

    arr_c = np.ascontiguousarray(raw_data)
    arr_f = np.asfortranarray(raw_data)

    c_strides = arr_c.strides
    f_strides = arr_f.strides

    # 1. Benchmark Row-wise reduction (Cross-sectional portfolio sum at each timestamp)
    start_c_row = time.perf_counter()
    for _ in range(iterations):
        res_c_row = np.sum(arr_c, axis=1)
    time_c_row = (time.perf_counter() - start_c_row) / iterations

    start_f_row = time.perf_counter()
    for _ in range(iterations):
        res_f_row = np.sum(arr_f, axis=1)
    time_f_row = (time.perf_counter() - start_f_row) / iterations

    # 2. Benchmark Column-wise reduction (Individual asset cumulative variance over time)
    start_c_col = time.perf_counter()
    for _ in range(iterations):
        res_c_col = np.var(arr_c, axis=0)
    time_c_col = (time.perf_counter() - start_c_col) / iterations

    start_f_col = time.perf_counter()
    for _ in range(iterations):
        res_f_col = np.var(arr_f, axis=0)
    time_f_col = (time.perf_counter() - start_f_col) / iterations

    # Verify arithmetic equivalence
    np.testing.assert_allclose(res_c_row, res_f_row)
    np.testing.assert_allclose(res_c_col, res_f_col)

    return {
        "shape": (n_days, n_assets),
        "c_order": {
            "flags_c_contiguous": arr_c.flags["C_CONTIGUOUS"],
            "flags_f_contiguous": arr_c.flags["F_CONTIGUOUS"],
            "strides_bytes": c_strides,
            "row_sum_time_sec": time_c_row,
            "col_var_time_sec": time_c_col,
        },
        "fortran_order": {
            "flags_c_contiguous": arr_f.flags["C_CONTIGUOUS"],
            "flags_f_contiguous": arr_f.flags["F_CONTIGUOUS"],
            "strides_bytes": f_strides,
            "row_sum_time_sec": time_f_row,
            "col_var_time_sec": time_f_col,
        },
        "row_speedup_c_over_f": time_f_row / time_c_row,
        "col_speedup_f_over_c": time_c_col / time_f_col,
    }


def compute_cov_corr_c_vs_fortran(
    n_days: int = 5000,
    n_assets: int = 120,
) -> Dict[str, Any]:
    """
    Computes large-scale asset covariance and correlation matrices comparing
    C-contiguous vs. Fortran-contiguous memory strides.
    """
    rng = np.random.default_rng(42)
    returns_c = np.ascontiguousarray(rng.normal(0.0, 0.015, size=(n_days, n_assets)))
    returns_f = np.asfortranarray(returns_c)

    t0 = time.perf_counter()
    cov_c = np.cov(returns_c, rowvar=False)
    corr_c = np.corrcoef(returns_c, rowvar=False)
    time_c = time.perf_counter() - t0

    t1 = time.perf_counter()
    cov_f = np.cov(returns_f, rowvar=False)
    corr_f = np.corrcoef(returns_f, rowvar=False)
    time_f = time.perf_counter() - t1

    np.testing.assert_allclose(cov_c, cov_f, atol=1e-12)
    np.testing.assert_allclose(corr_c, corr_f, atol=1e-12)

    return {
        "cov_shape": cov_c.shape,
        "corr_shape": corr_c.shape,
        "c_strides": returns_c.strides,
        "f_strides": returns_f.strides,
        "c_cov_corr_time_sec": float(time_c),
        "f_cov_corr_time_sec": float(time_f),
        "mean_pairwise_corr": float(np.mean(corr_c[np.triu_indices(n_assets, k=1)])),
    }


def compute_strided_rolling_volatility(
    returns_1d: np.ndarray,
    window: int = 21,
) -> Dict[str, Any]:
    """
    Zero-copy sliding window view via np.lib.stride_tricks.as_strided to compute
    rolling annualized volatility without allocating intermediate window copies.
    """
    arr = np.ascontiguousarray(returns_1d, dtype=np.float64)
    n = arr.shape[0]
    if n < window:
        raise ValueError(f"Series length {n} must be >= window {window}")

    stride = arr.strides[0]
    windows_view = as_strided(
        arr,
        shape=(n - window + 1, window),
        strides=(stride, stride),
        writeable=False,
    )
    rolling_vol = np.std(windows_view, axis=1, ddof=1) * np.sqrt(252.0)

    return {
        "window_view_shape": windows_view.shape,
        "shares_memory": bool(np.shares_memory(arr, windows_view)),
        "rolling_vol": rolling_vol,
    }


@vectorize([float64(float64, float64)], nopython=True, target="parallel")
def ewma_decay_weight_ufunc(lag: float, half_life: float) -> float:
    """Parallel Numba @vectorize ufunc computing RiskMetrics EWMA exponential decay weights."""
    lam = np.exp(-np.log(2.0) / half_life)
    return (1.0 - lam) * (lam ** lag)


# ============================================================================
# 2. ufunc METHODS: ACCUMULATE, REDUCEAT, OUTER FOR DRAWDOWNS & COVARIANCE
# ============================================================================

def compute_drawdown_ufunc_pipeline(
    cumulative_returns: np.ndarray,
    regime_break_indices: np.ndarray,
) -> Dict[str, np.ndarray]:
    """
    Computes High-Water Marks, percentage drawdowns, and regime-segmented
    peak drawdowns using NumPy ufunc methods:
    - np.maximum.accumulate: High-Water Mark tracking
    - np.maximum.reduceat: Segmented peak extraction across market volatility regimes
    - np.subtract.outer: Pairwise cross-asset return spreads
    """
    # 1. Running High-Water Mark via np.maximum.accumulate
    hwm = np.maximum.accumulate(cumulative_returns)

    # 2. Percentage drawdown series
    drawdown = (cumulative_returns - hwm) / np.maximum(hwm, 1e-8)

    # 3. Maximum peak within each regime segment via np.maximum.reduceat
    # Ensure break indices are sorted and bounded
    valid_breaks = np.asarray(regime_break_indices, dtype=np.int64)
    if valid_breaks[0] != 0:
        valid_breaks = np.insert(valid_breaks, 0, 0)

    # Use np.minimum.reduceat on drawdown to find worst drawdown in each segment
    segment_worst_drawdowns = np.minimum.reduceat(drawdown, valid_breaks)
    segment_peak_hwm = np.maximum.reduceat(cumulative_returns, valid_breaks)

    return {
        "high_water_mark": hwm,
        "drawdown_series": drawdown,
        "segment_worst_drawdowns": segment_worst_drawdowns,
        "segment_peak_hwm": segment_peak_hwm,
        "max_drawdown": float(np.min(drawdown)),
    }


def compute_pairwise_outer_spreads(asset_returns_vector: np.ndarray) -> np.ndarray:
    """
    Calculates the complete all-pairs cross-asset return divergence matrix
    using ufunc.outer subtraction without looping.
    """
    return np.subtract.outer(asset_returns_vector, asset_returns_vector)


# ============================================================================
# 3. NUMBA @guvectorize ANTITHETIC MONTE CARLO SIMULATOR
# ============================================================================

@guvectorize(
    [(float64[:], float64, float64, float64, float64[:], float64[:])],
    "(n),(),(),()->(n),(n)",
    nopython=True,
    target="parallel",
)
def antithetic_monte_carlo_kernel(
    gaussian_shocks: np.ndarray,
    s0: float,
    drift: float,
    volatility: float,
    path_pos: np.ndarray,
    path_neg: np.ndarray,
) -> None:
    """
    High-performance Generalized Universal Function (guvectorize) kernel.
    Simulates Geometric Brownian Motion paths with variance-reducing antithetic variates.

    Input Signatures:
      gaussian_shocks: (n,) 1D array of standard normal draws Z ~ N(0, 1)
      s0: Initial spot price
      drift: Annualized drift rate mu
      volatility: Annualized diffusion volatility sigma
      path_pos: (n,) Standard path driven by +Z
      path_neg: (n,) Antithetic path driven by -Z
    """
    n_steps = gaussian_shocks.shape[0]
    dt = 1.0 / 252.0  # Daily time-step
    drift_factor = (drift - 0.5 * volatility * volatility) * dt
    diffusion_factor = volatility * np.sqrt(dt)

    current_price_pos = s0
    current_price_neg = s0

    for t in range(n_steps):
        shock = gaussian_shocks[t]

        # Standard forward step (+shock)
        step_pos = drift_factor + diffusion_factor * shock
        current_price_pos = current_price_pos * np.exp(step_pos)
        path_pos[t] = current_price_pos

        # Antithetic forward step (-shock)
        step_neg = drift_factor - diffusion_factor * shock
        current_price_neg = current_price_neg * np.exp(step_neg)
        path_neg[t] = current_price_neg


def run_parallel_monte_carlo_var(
    n_simulations: int = 5000,
    horizon_days: int = 252,
    s0: float = 100.0,
    mu: float = 0.08,
    sigma: float = 0.18,
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """
    Wrapper driving the @guvectorize antithetic kernel to compute
    terminal price distributions, Value at Risk (VaR), and Expected Shortfall (CVaR).
    """
    half_sims = n_simulations // 2
    np.random.seed(42)
    # Generate standard normal draws: shape (half_sims, horizon_days)
    shocks = np.random.randn(half_sims, horizon_days).astype(np.float64)

    # Launch parallel Numba kernel producing both positive and negative antithetic paths
    path_pos, path_neg = antithetic_monte_carlo_kernel(shocks, s0, mu, sigma)

    # Combine both sets: shape (half_sims * 2, horizon_days) -> (n_simulations, horizon_days)
    flattened_paths = np.vstack([path_pos, path_neg])

    terminal_prices = flattened_paths[:, -1]
    terminal_returns = (terminal_prices - s0) / s0

    # Value at Risk at alpha level (e.g. 95% confidence -> alpha=0.05)
    var_threshold = np.percentile(terminal_returns, alpha * 100.0)
    # Expected Shortfall (Conditional VaR)
    cvar_threshold = np.mean(terminal_returns[terminal_returns <= var_threshold])

    return {
        "n_paths": n_simulations,
        "horizon_days": horizon_days,
        "mean_terminal_price": float(np.mean(terminal_prices)),
        "std_terminal_price": float(np.std(terminal_prices)),
        "var_relative": float(-var_threshold),
        "cvar_relative": float(-cvar_threshold),
        "var_dollar": float(-var_threshold * s0),
        "cvar_dollar": float(-cvar_threshold * s0),
        "paths_sample": flattened_paths[:50],  # Sample for visualization
        "terminal_prices": terminal_prices,
    }
