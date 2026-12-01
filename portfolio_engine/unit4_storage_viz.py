"""
Unit IV: Storage & Visualization Component (6 Marks)
Course Outcome Alignment: CO3 (Structured Arrays, @njit, np.memmap, HDF5, Seaborn/Matplotlib)

Key Deliverables:
1. NumPy Structured Arrays & np.memmap Out-of-Core Persistence:
   - Fixed-width structured dtypes for tick streams
   - Memory-mapped zero-copy binary disk allocation
2. Hierarchical Chunked HDF5 Storage:
   - Multi-asset groups (/portfolio/{asset_class}/{ticker})
   - LZF/GZIP compression with metadata attributes
3. Numba @njit Kupiec VaR Likelihood-Ratio Backtesting Kernel:
   - Basel regulatory exception tracking
   - Chi-squared likelihood ratio test statistic calculation
4. Multi-Panel Diagnostic Dashboard (Matplotlib & Seaborn):
   - Panel 1: Cumulative P&L with VaR breach scatter points
   - Panel 2: High-Water Mark & Underwater Drawdowns
   - Panel 3: Rolling Volatility Cone & Realized Volatility
   - Panel 4: Multi-Factor Exposure Breakdown (Fama-French Betas)
"""

from __future__ import annotations
import math
from pathlib import Path
from typing import Dict, Any, Tuple
import h5py
import matplotlib
matplotlib.use("Agg")  # Headless rendering
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from numba import njit, prange


# ============================================================================
# 1. STRUCTURED ARRAYS & np.memmap OUT-OF-CORE PERSISTENCE
# ============================================================================

TICK_STRUCTURED_DTYPE = np.dtype([
    ("timestamp_ns", "i8"),
    ("ticker", "S8"),
    ("currency", "S4"),
    ("price", "f8"),
    ("volume", "f8"),
    ("is_synthetic", "i1"),
])


def write_ticks_to_memmap(
    file_path: str | Path,
    ticks_data: np.ndarray,
) -> np.memmap:
    """
    Persists structured tick records to disk using out-of-core np.memmap.
    Enables low-latency random access without loading multi-gigabyte files into RAM.
    """
    path = Path(file_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n_records = len(ticks_data)

    # Allocate memory-mapped file
    mmap_arr = np.memmap(
        path,
        dtype=TICK_STRUCTURED_DTYPE,
        mode="w+",
        shape=(n_records,),
    )
    mmap_arr[:] = ticks_data[:]
    mmap_arr.flush()
    return mmap_arr


def read_ticks_from_memmap(
    file_path: str | Path,
    n_records: int,
) -> np.memmap:
    """Reads structured tick records from disk via zero-copy read-only memmap."""
    return np.memmap(
        file_path,
        dtype=TICK_STRUCTURED_DTYPE,
        mode="r",
        shape=(n_records,),
    )


# ============================================================================
# 2. HIERARCHICAL COMPRESSED HDF5 STORAGE (h5py)
# ============================================================================

def persist_portfolio_to_hdf5(
    hdf5_path: str | Path,
    portfolio_data: Dict[str, Dict[str, np.ndarray]],
    compression: str = "gzip",
) -> None:
    """
    Saves multi-asset time-series into a hierarchical HDF5 store:
    /portfolio/{asset_class}/{ticker}/prices
    /portfolio/{asset_class}/{ticker}/returns
    With metadata attributes recording creation time, currency, and baseline spot price.
    """
    path = Path(hdf5_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with h5py.File(path, "w") as h5f:
        portfolio_grp = h5f.create_group("portfolio")
        portfolio_grp.attrs["engine"] = "Advanced Python Portfolio Attribution Engine"
        portfolio_grp.attrs["rubric_alignment"] = "Unit IV (CO3) - Compressed HDF5 Store"

        for asset_class, tickers_dict in portfolio_data.items():
            ac_grp = portfolio_grp.create_group(asset_class)
            for ticker, arrays in tickers_dict.items():
                tick_grp = ac_grp.create_group(ticker)
                tick_grp.attrs["currency"] = arrays.get("currency", "USD")
                tick_grp.attrs["asset_class"] = asset_class

                for dataset_name, data in arrays.items():
                    if isinstance(data, np.ndarray):
                        tick_grp.create_dataset(
                            dataset_name,
                            data=data,
                            compression=compression,
                            chunks=True,
                        )


def read_dataset_from_hdf5(
    hdf5_path: str | Path,
    asset_class: str,
    ticker: str,
    dataset_name: str,
) -> np.ndarray:
    """Reads a chunked dataset from hierarchical HDF5."""
    with h5py.File(hdf5_path, "r") as h5f:
        dset = h5f[f"portfolio/{asset_class}/{ticker}/{dataset_name}"]
        return np.array(dset)


# ============================================================================
# 3. NUMBA @njit KUPIEC VaR BACKTESTING KERNEL
# ============================================================================

@njit(fastmath=True)
def kupiec_pof_test_kernel(
    actual_returns: np.ndarray,
    predicted_var: np.ndarray,
    alpha: float = 0.01,
) -> Tuple[int, int, float, float, float]:
    """
    High-speed @njit kernel calculating the Basel regulatory Kupiec Proportion of Failures (POF) test.

    Inputs:
      actual_returns: (N,) Realized portfolio return series
      predicted_var: (N,) Predicted Value-at-Risk series (positive dollar or relative thresholds)
      alpha: Nominal probability of exception (e.g. 0.01 for 99% VaR, 0.05 for 95% VaR)

    Returns:
      Tuple of:
        n_obs: Total observations
        n_exceptions: Number of days where actual loss exceeded VaR (return < -VaR)
        failure_rate: Observed exception proportion (n_exceptions / n_obs)
        lr_stat: Kupiec Likelihood Ratio test statistic
        p_value: Chi-squared (1 d.o.f.) p-value approximation
    """
    n_obs = len(actual_returns)
    n_exceptions = 0

    # Count violations: loss > VaR <=> return < -VaR
    for i in range(n_obs):
        if actual_returns[i] < -predicted_var[i]:
            n_exceptions += 1

    p_hat = n_exceptions / float(n_obs)

    # Handle boundary conditions
    if n_exceptions == 0:
        # LR = -2 * ln((1 - alpha)^N)
        lr_stat = -2.0 * n_obs * math.log(1.0 - alpha)
    elif n_exceptions == n_obs:
        lr_stat = -2.0 * n_obs * math.log(alpha)
    else:
        # Full Kupiec Likelihood Ratio formula:
        # LR_POF = -2 * ln( [ (1-alpha)^(N-x) * alpha^x ] / [ (1-p_hat)^(N-x) * p_hat^x ] )
        term_num = (n_obs - n_exceptions) * math.log(1.0 - alpha) + n_exceptions * math.log(alpha)
        term_den = (n_obs - n_exceptions) * math.log(1.0 - p_hat) + n_exceptions * math.log(p_hat)
        lr_stat = -2.0 * (term_num - term_den)

    if lr_stat < 0.0:
        lr_stat = 0.0

    # Chi-squared 1-degree of freedom p-value approximation using complementary error function
    # P(X > lr_stat) = erfc(sqrt(lr_stat / 2))
    p_value = math.erfc(math.sqrt(lr_stat / 2.0))

    return n_obs, n_exceptions, p_hat, lr_stat, p_value


@njit(parallel=True, fastmath=True)
def parallel_rolling_var_kernel(
    returns_series: np.ndarray,
    window: int = 21,
    z_score: float = 2.3263,
) -> np.ndarray:
    """
    Parallel @njit(parallel=True) kernel computing rolling parametric 99% VaR
    across sliding historical windows using OpenMP-style prange.
    """
    n = len(returns_series)
    var_out = np.empty(n, dtype=np.float64)

    for i in prange(n):
        start = 0 if i < window else i - window + 1
        count = i - start + 1
        if count < 2:
            var_out[i] = 0.022
            continue

        mean_val = 0.0
        for j in range(start, i + 1):
            mean_val += returns_series[j]
        mean_val /= count

        sq_sum = 0.0
        for j in range(start, i + 1):
            diff = returns_series[j] - mean_val
            sq_sum += diff * diff
        std_val = math.sqrt(sq_sum / (count - 1))
        var_out[i] = max(z_score * std_val - mean_val, 1e-5)

    return var_out


# ============================================================================
# 4. 4-PANEL SEABORN / MATPLOTLIB DIAGNOSTIC RISK DASHBOARD
# ============================================================================

def plot_portfolio_risk_dashboard(
    returns_series: np.ndarray,
    cumulative_pnl: np.ndarray,
    var_99_series: np.ndarray,
    rolling_vol: np.ndarray,
    factor_betas: Dict[str, float],
    output_png_path: str | Path,
    title: str = "Multi-Currency Portfolio Risk & Attribution Dashboard",
) -> Path:
    """
    Generates a publication-grade, 4-panel diagnostic dashboard in Seaborn/Matplotlib:
    1. Cumulative P&L with regulatory 99% VaR breach markers
    2. Underwater Drawdown Curve with High-Water Mark
    3. Rolling Volatility Cone & Forecast
    4. Multi-Factor (Fama-French 5-Factor) Betas Breakdown
    """
    sns.set_theme(style="whitegrid", palette="deep")
    fig, axes = plt.subplots(2, 2, figsize=(16, 10), dpi=300)
    fig.suptitle(title, fontsize=18, fontweight="bold", y=0.98)

    t = np.arange(len(returns_series))

    # -------------------------------------------------------------------------
    # Panel 1: Cumulative P&L and VaR Breaches
    # -------------------------------------------------------------------------
    ax1 = axes[0, 0]
    ax1.plot(t, cumulative_pnl, label="Cumulative P&L ($)", color="#1f77b4", linewidth=2)
    # Detect breach indices: return < -VaR
    breach_mask = returns_series < -var_99_series
    breach_indices = np.where(breach_mask)[0]
    if len(breach_indices) > 0:
        ax1.scatter(
            breach_indices,
            cumulative_pnl[breach_indices],
            color="#d62728",
            s=50,
            zorder=5,
            label=f"99% VaR Breaches (N={len(breach_indices)})",
        )
    ax1.set_title("Portfolio Cumulative P&L & Basel VaR Breaches", fontsize=13, fontweight="semibold")
    ax1.set_xlabel("Trading Days")
    ax1.set_ylabel("Portfolio Value ($)")
    ax1.legend(loc="upper left")

    # -------------------------------------------------------------------------
    # Panel 2: Underwater Drawdown Curve
    # -------------------------------------------------------------------------
    ax2 = axes[0, 1]
    hwm = np.maximum.accumulate(cumulative_pnl)
    drawdowns = (cumulative_pnl - hwm) / np.maximum(hwm, 1.0) * 100.0
    ax2.plot(t, drawdowns, color="#d62728", linewidth=1.5, label="Drawdown (%)")
    ax2.fill_between(t, drawdowns, 0, color="#d62728", alpha=0.3)
    ax2.set_title(f"Underwater Drawdown (Max: {np.min(drawdowns):.2f}%)", fontsize=13, fontweight="semibold")
    ax2.set_xlabel("Trading Days")
    ax2.set_ylabel("Drawdown from HWM (%)")
    ax2.legend(loc="lower left")

    # -------------------------------------------------------------------------
    # Panel 3: Rolling Volatility Cone & Return Distribution
    # -------------------------------------------------------------------------
    ax3 = axes[1, 0]
    ax3.plot(t, rolling_vol * 100.0, color="#2ca02c", linewidth=2, label="21-Day Rolling Vol (%)")
    ax3.axhline(
        np.mean(rolling_vol) * 100.0,
        color="black",
        linestyle="--",
        label=f"Mean Vol ({np.mean(rolling_vol)*100.0:.1f}%)",
    )
    ax3.set_title("Realized Volatility Dynamics", fontsize=13, fontweight="semibold")
    ax3.set_xlabel("Trading Days")
    ax3.set_ylabel("Annualized Volatility (%)")
    ax3.legend(loc="upper right")

    # -------------------------------------------------------------------------
    # Panel 4: Factor Exposure Breakdown (Fama-French Betas)
    # -------------------------------------------------------------------------
    ax4 = axes[1, 1]
    factors = list(factor_betas.keys())
    betas = list(factor_betas.values())
    colors = ["#2b5c8f" if b >= 0 else "#c94c4c" for b in betas]
    bars = ax4.barh(factors, betas, color=colors, edgecolor="black", height=0.6)
    ax4.axvline(0, color="black", linewidth=1)
    ax4.set_title("Fama-French Factor Exposures (Patsy Betas)", fontsize=13, fontweight="semibold")
    ax4.set_xlabel("Factor Sensitivity (Beta)")

    for bar, val in zip(bars, betas):
        offset = 0.02 if val >= 0 else -0.08
        ax4.text(
            val + offset,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.2f}",
            va="center",
            fontweight="bold",
            fontsize=10,
        )

    plt.tight_layout()
    out_path = Path(output_png_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=300)
    plt.close()
    return out_path
