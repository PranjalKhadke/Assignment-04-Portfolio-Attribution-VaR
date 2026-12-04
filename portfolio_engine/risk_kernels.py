import time
import numpy as np
from numpy.lib.stride_tricks import as_strided
from numba import float64, guvectorize, vectorize


def benchmark_c_vs_fortran_layout(n_days=10000, n_assets=500, iterations=20):
    """Compare row-major (C) vs column-major (F) traversal latency on return matrices."""
    np.random.seed(42)
    raw_data = np.random.randn(n_days, n_assets).astype(np.float64)
    arr_c = np.ascontiguousarray(raw_data)
    arr_f = np.asfortranarray(raw_data)

    t0 = time.perf_counter()
    for _ in range(iterations):
        res_c_row = np.sum(arr_c, axis=1)
    time_c_row = (time.perf_counter() - t0) / iterations

    t0 = time.perf_counter()
    for _ in range(iterations):
        res_f_row = np.sum(arr_f, axis=1)
    time_f_row = (time.perf_counter() - t0) / iterations

    t0 = time.perf_counter()
    for _ in range(iterations):
        res_c_col = np.var(arr_c, axis=0)
    time_c_col = (time.perf_counter() - t0) / iterations

    t0 = time.perf_counter()
    for _ in range(iterations):
        res_f_col = np.var(arr_f, axis=0)
    time_f_col = (time.perf_counter() - t0) / iterations

    np.testing.assert_allclose(res_c_row, res_f_row)
    np.testing.assert_allclose(res_c_col, res_f_col)

    return {
        "shape": (n_days, n_assets),
        "c_order": {
            "flags_c_contiguous": arr_c.flags["C_CONTIGUOUS"],
            "flags_f_contiguous": arr_c.flags["F_CONTIGUOUS"],
            "strides_bytes": arr_c.strides,
            "row_sum_time_sec": time_c_row,
            "col_var_time_sec": time_c_col,
        },
        "fortran_order": {
            "flags_c_contiguous": arr_f.flags["C_CONTIGUOUS"],
            "flags_f_contiguous": arr_f.flags["F_CONTIGUOUS"],
            "strides_bytes": arr_f.strides,
            "row_sum_time_sec": time_f_row,
            "col_var_time_sec": time_f_col,
        },
        "row_speedup_c_over_f": time_f_row / time_c_row,
        "col_speedup_f_over_c": time_c_col / time_f_col,
    }


def compute_cov_corr_c_vs_fortran(n_days=5000, n_assets=120):
    """Measure covariance and correlation timings across C-order and Fortran-order arrays."""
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


def compute_strided_rolling_volatility(returns_1d, window=21):
    """Compute rolling annualized volatility over a zero-copy strided window view."""
    arr = np.ascontiguousarray(returns_1d, dtype=np.float64)
    n = arr.shape[0]
    if n < window:
        raise ValueError(f"Series length {n} must be >= window {window}")

    stride = arr.strides[0]
    # Read-only view shares the underlying buffer to avoid copying rolling slices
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
def ewma_decay_weight_ufunc(lag, half_life):
    """Compute RiskMetrics exponential decay weights in parallel."""
    lam = np.exp(-np.log(2.0) / half_life)
    return (1.0 - lam) * (lam ** lag)


def compute_drawdown_ufunc_pipeline(cumulative_returns, regime_break_indices):
    """Track High-Water Marks and segment-level drawdowns using accumulate and reduceat."""
    hwm = np.maximum.accumulate(cumulative_returns)
    drawdown = (cumulative_returns - hwm) / np.maximum(hwm, 1e-8)

    valid_breaks = np.asarray(regime_break_indices, dtype=np.int64)
    if valid_breaks[0] != 0:
        valid_breaks = np.insert(valid_breaks, 0, 0)

    segment_worst_drawdowns = np.minimum.reduceat(drawdown, valid_breaks)
    segment_peak_hwm = np.maximum.reduceat(cumulative_returns, valid_breaks)

    return {
        "high_water_mark": hwm,
        "drawdown_series": drawdown,
        "segment_worst_drawdowns": segment_worst_drawdowns,
        "segment_peak_hwm": segment_peak_hwm,
        "max_drawdown": float(np.min(drawdown)),
    }


def compute_pairwise_outer_spreads(asset_returns_vector):
    return np.subtract.outer(asset_returns_vector, asset_returns_vector)


@guvectorize(
    [(float64[:], float64, float64, float64, float64[:], float64[:])],
    "(n),(),(),()->(n),(n)",
    nopython=True,
    target="parallel",
)
def antithetic_monte_carlo_kernel(gaussian_shocks, s0, drift, volatility, path_pos, path_neg):
    """Simulate paired (+Z, -Z) GBM paths in parallel via Numba guvectorize."""
    n_steps = gaussian_shocks.shape[0]
    dt = 1.0 / 252.0
    drift_factor = (drift - 0.5 * volatility * volatility) * dt
    diffusion_factor = volatility * np.sqrt(dt)

    price_pos = s0
    price_neg = s0

    for t in range(n_steps):
        shock = gaussian_shocks[t]
        price_pos *= np.exp(drift_factor + diffusion_factor * shock)
        price_neg *= np.exp(drift_factor - diffusion_factor * shock)
        path_pos[t] = price_pos
        path_neg[t] = price_neg


def run_parallel_monte_carlo_var(
    n_simulations=5000,
    horizon_days=252,
    s0=100.0,
    mu=0.08,
    sigma=0.18,
    alpha=0.05,
):
    """Drive the antithetic Monte Carlo kernel and return 95% VaR and CVaR."""
    half_sims = n_simulations // 2
    np.random.seed(42)
    shocks = np.random.randn(half_sims, horizon_days).astype(np.float64)

    path_pos, path_neg = antithetic_monte_carlo_kernel(shocks, s0, mu, sigma)
    flattened_paths = np.vstack([path_pos, path_neg])

    terminal_prices = flattened_paths[:, -1]
    terminal_returns = (terminal_prices - s0) / s0

    var_threshold = np.percentile(terminal_returns, alpha * 100.0)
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
        "paths_sample": flattened_paths[:50],
        "terminal_prices": terminal_prices,
    }
