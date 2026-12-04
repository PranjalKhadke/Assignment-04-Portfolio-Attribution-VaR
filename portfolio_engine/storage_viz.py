import math
from pathlib import Path
import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from numba import njit, prange


TICK_STRUCTURED_DTYPE = np.dtype([
    ("timestamp_ns", "i8"),
    ("ticker", "S8"),
    ("currency", "S4"),
    ("price", "f8"),
    ("volume", "f8"),
    ("is_synthetic", "i1"),
])


def write_ticks_to_memmap(file_path, ticks_data):
    """Flush structured tick records to a disk-backed np.memmap file."""
    path = Path(file_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    mmap_arr = np.memmap(path, dtype=TICK_STRUCTURED_DTYPE, mode="w+", shape=(len(ticks_data),))
    mmap_arr[:] = ticks_data[:]
    mmap_arr.flush()
    return mmap_arr


def read_ticks_from_memmap(file_path, n_records):
    return np.memmap(file_path, dtype=TICK_STRUCTURED_DTYPE, mode="r", shape=(n_records,))


def persist_portfolio_to_hdf5(hdf5_path, portfolio_data, compression="gzip"):
    """Write equity and FX price series into a chunked, compressed HDF5 hierarchy."""
    path = Path(hdf5_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with h5py.File(path, "w") as h5f:
        portfolio_grp = h5f.create_group("portfolio")
        portfolio_grp.attrs["engine"] = "Multi-Currency Portfolio Attribution Engine"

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


def read_dataset_from_hdf5(hdf5_path, asset_class, ticker, dataset_name):
    with h5py.File(hdf5_path, "r") as h5f:
        return np.array(h5f[f"portfolio/{asset_class}/{ticker}/{dataset_name}"])


@njit(fastmath=True)
def kupiec_pof_test_kernel(actual_returns, predicted_var, alpha=0.01):
    """Compute Basel Kupiec Proportion of Failures (POF) LR statistic and chi-sq(1) p-value."""
    n_obs = len(actual_returns)
    n_exceptions = 0

    for i in range(n_obs):
        if actual_returns[i] < -predicted_var[i]:
            n_exceptions += 1

    p_hat = n_exceptions / float(n_obs)

    if n_exceptions == 0:
        lr_stat = -2.0 * n_obs * math.log(1.0 - alpha)
    elif n_exceptions == n_obs:
        lr_stat = -2.0 * n_obs * math.log(alpha)
    else:
        term_num = (n_obs - n_exceptions) * math.log(1.0 - alpha) + n_exceptions * math.log(alpha)
        term_den = (n_obs - n_exceptions) * math.log(1.0 - p_hat) + n_exceptions * math.log(p_hat)
        lr_stat = -2.0 * (term_num - term_den)

    if lr_stat < 0.0:
        lr_stat = 0.0

    # P(chi2_1 > lr_stat) = erfc(sqrt(lr_stat / 2))
    p_value = math.erfc(math.sqrt(lr_stat / 2.0))
    return n_obs, n_exceptions, p_hat, lr_stat, p_value


@njit(parallel=True, fastmath=True)
def parallel_rolling_var_kernel(returns_series, window=21, z_score=2.3263):
    """Compute rolling parametric VaR across sliding windows with prange."""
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


def plot_portfolio_risk_dashboard(
    returns_series,
    cumulative_pnl,
    var_99_series,
    rolling_vol,
    factor_betas,
    output_png_path,
    title="Multi-Currency Portfolio Attribution & VaR Dashboard",
):
    """Render a 4-panel PNG showing P&L breaches, drawdowns, rolling vol, and factor betas."""
    sns.set_theme(style="whitegrid", palette="deep")
    fig, axes = plt.subplots(2, 2, figsize=(16, 10), dpi=300)
    fig.suptitle(title, fontsize=18, fontweight="bold", y=0.98)

    t = np.arange(len(returns_series))

    ax1 = axes[0, 0]
    ax1.plot(t, cumulative_pnl, label="Cumulative P&L ($)", color="#1f77b4", linewidth=2)
    breach_indices = np.where(returns_series < -var_99_series)[0]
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

    ax2 = axes[0, 1]
    hwm = np.maximum.accumulate(cumulative_pnl)
    drawdowns = (cumulative_pnl - hwm) / np.maximum(hwm, 1.0) * 100.0
    ax2.plot(t, drawdowns, color="#d62728", linewidth=1.5, label="Drawdown (%)")
    ax2.fill_between(t, drawdowns, 0, color="#d62728", alpha=0.3)
    ax2.set_title(f"Underwater Drawdown (Max: {np.min(drawdowns):.2f}%)", fontsize=13, fontweight="semibold")
    ax2.set_xlabel("Trading Days")
    ax2.set_ylabel("Drawdown from HWM (%)")
    ax2.legend(loc="lower left")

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
