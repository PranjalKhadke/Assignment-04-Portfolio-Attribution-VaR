import math
import sys
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from portfolio_engine.risk_kernels import ewma_decay_weight_ufunc
from portfolio_engine.storage_viz import parallel_rolling_var_kernel


def ewma_python(lags, half_life):
    lam = math.exp(-math.log(2.0) / half_life)
    one_minus = 1.0 - lam
    return [one_minus * (lam ** lag) for lag in lags]


def ewma_numpy(lags, half_life):
    lam = np.exp(-np.log(2.0) / half_life)
    return (1.0 - lam) * (lam ** lags)


def rolling_var_python(returns_list, window=21, z_score=2.3263):
    n = len(returns_list)
    out = [0.0] * n
    for i in range(n):
        start = 0 if i < window else i - window + 1
        count = i - start + 1
        if count < 2:
            out[i] = 0.022
            continue
        slice_vals = returns_list[start : i + 1]
        mean_val = sum(slice_vals) / count
        sq_sum = sum((v - mean_val) ** 2 for v in slice_vals)
        std_val = math.sqrt(sq_sum / (count - 1))
        val = z_score * std_val - mean_val
        out[i] = val if val > 1e-5 else 1e-5
    return out


def rolling_var_numpy(returns_arr, window=21, z_score=2.3263):
    n = len(returns_arr)
    out = np.empty(n, dtype=np.float64)
    for i in range(min(window - 1, n)):
        if i == 0:
            out[i] = 0.022
        else:
            sub = returns_arr[: i + 1]
            out[i] = max(z_score * np.std(sub, ddof=1) - np.mean(sub), 1e-5)

    if n >= window:
        view = np.lib.stride_tricks.sliding_window_view(returns_arr, window)
        means = np.mean(view, axis=1)
        stds = np.std(view, axis=1, ddof=1)
        out[window - 1 :] = np.maximum(z_score * stds - means, 1e-5)
    return out


def run_benchmarks(output_path="artifacts/benchmark.txt"):
    rng = np.random.default_rng(42)

    n_ewma = 200_000
    lags = rng.integers(0, 60, size=n_ewma).astype(np.float64)
    lags_list = lags.tolist()
    half_life = 10.0

    _ = ewma_decay_weight_ufunc(lags[:16], half_life)

    t0 = time.perf_counter()
    py_ewma = ewma_python(lags_list, half_life)
    t_ewma_py = time.perf_counter() - t0

    t0 = time.perf_counter()
    np_ewma = ewma_numpy(lags, half_life)
    t_ewma_np = time.perf_counter() - t0

    t0 = time.perf_counter()
    nb_ewma = ewma_decay_weight_ufunc(lags, half_life)
    t_ewma_nb = time.perf_counter() - t0

    np.testing.assert_allclose(py_ewma, np_ewma, atol=1e-12)
    np.testing.assert_allclose(np_ewma, nb_ewma, atol=1e-12)

    n_var = 20_000
    rets = rng.normal(0.0004, 0.012, size=n_var).astype(np.float64)
    rets_list = rets.tolist()

    _ = parallel_rolling_var_kernel(rets[:50], window=21, z_score=2.3263)

    t0 = time.perf_counter()
    py_var = rolling_var_python(rets_list, window=21, z_score=2.3263)
    t_var_py = time.perf_counter() - t0

    t0 = time.perf_counter()
    np_var = rolling_var_numpy(rets, window=21, z_score=2.3263)
    t_var_np = time.perf_counter() - t0

    t0 = time.perf_counter()
    nb_var = parallel_rolling_var_kernel(rets, window=21, z_score=2.3263)
    t_var_nb = time.perf_counter() - t0

    np.testing.assert_allclose(py_var, np_var, atol=1e-10)
    np.testing.assert_allclose(np_var, nb_var, atol=1e-10)

    lines = [
        "Benchmark Results: Pure Python vs NumPy vs Numba",
        "",
        f"EWMA Decay Weights (N={n_ewma:,}, numerical equivalence verified)",
        f"  Pure Python      : {t_ewma_py:.5f}s (1.00x)",
        f"  NumPy            : {t_ewma_np:.5f}s ({t_ewma_py / t_ewma_np:.2f}x)",
        f"  Numba @vectorize : {t_ewma_nb:.5f}s ({t_ewma_py / t_ewma_nb:.2f}x)",
        "",
        f"Rolling 99% VaR (N={n_var:,}, window=21, numerical equivalence verified)",
        f"  Pure Python         : {t_var_py:.5f}s (1.00x)",
        f"  NumPy Strided View  : {t_var_np:.5f}s ({t_var_py / t_var_np:.2f}x)",
        f"  Numba @njit(par)    : {t_var_nb:.5f}s ({t_var_py / t_var_nb:.2f}x)",
    ]
    report = "\n".join(lines) + "\n"

    out_file = ROOT / output_path
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(report, encoding="utf-8")
    return report


if __name__ == "__main__":
    print(run_benchmarks())
