# Multi-Currency Portfolio Attribution, VaR & Deep Volatility Forecaster

**Ramdeobaba University, Nagpur**  
**Artificial Intelligence & Machine Learning Honors • Semester III • Department of Computer Science & Engineering**  
**Course:** Advanced Python for Machine Learning (`25CS03HT0301`)  
**Student Name:** [Pranjal Khadke](https://github.com/PranjalKhadke) | **Roll No:** 10 | **Email:** [Pranjalckhadke@gmail.com](mailto:Pranjalckhadke@gmail.com)

---

## About This Project

Global investment portfolios hold assets across multiple countries and currencies (`USD`, `EUR`, `GBP`, `JPY`). Evaluating how well such a portfolio performs—and how much capital is at risk on volatile market days—requires solving five connected engineering stages:

1. **Tracking Trades & Currencies Cleanly:** Every buy and sell follows tax-lot rules (FIFO or LIFO) and aligns asynchronous foreign exchange (FX) quotes at exact trade timestamps.
2. **Explaining Where Returns Come From:** Asset returns are attributed to Fama-French 5-Factor exposures and validated with econometric diagnostics and walk-forward cross-validation.
3. **Simulating Market Risk at High Speed:** Covariance matrices, rolling volatility windows, drawdowns, and 10,000-path Monte Carlo Value-at-Risk (VaR) simulations run through vectorized NumPy and compiled Numba kernels.
4. **Storing Large Tick Histories & Backtesting Risk:** Market tick records are persisted on disk (`np.memmap` and compressed HDF5), and VaR limits are formally backtested using the regulatory Kupiec POF test.
5. **Scaling to Distributed Data & Forecasting Volatility:** Rolling 30-day asset betas are computed across partitioned Parquet ledgers in PySpark, packaged as a distributable wheel (`.whl`), and paired with PyTorch BiLSTM and Keras 3 GRU networks to forecast realized volatility.

### 4-Panel Diagnostic Risk & Attribution Dashboard

![Multi-Currency Portfolio Risk & Attribution Dashboard](artifacts/portfolio_risk_dashboard.png)

---

## Architecture & Module Breakdown

| Component | Core Deliverables | Implemented Module & Key Symbols |
| :--- | :--- | :--- |
| **Tax-Lot Accounting & Wrangling** | Custom class hierarchy & factory, ABCs, `__slots__`, custom exceptions, context-manager JSON/CSV file I/O, relational `merge_asof`, `.unstack()` reshape, MultiIndex `groupby` chaining | [`tax_lot_ledger.py`](portfolio_engine/tax_lot_ledger.py): `TaxLot`, `TaxLotAccountingStrategy` (ABC), `FIFOTaxLotStrategy`, `LIFOTaxLotStrategy`, `TaxLotStrategyFactory`, `TaxLotLedger` (`__getitem__`, `__iter__`, `__len__`), `SafeFXFeedLoader`, `CurrencyMismatchError`, `NegativeTaxLotInventoryError`, `compute_multicurrency_pnl_pipeline()`, `reshape_currency_pnl_matrix()` |
| **Econometric & ML Modeling** | Declarative Patsy design matrices (interactions/contrasts), OLS (HAC) + AutoReg/ARIMA + ARCH diagnostics, leak-free `sklearn` Pipeline with `TimeSeriesSplit` | [`factor_models.py`](portfolio_engine/factor_models.py): `build_fama_french_design_matrices()`, `fit_econometric_factor_model()`, `fit_time_series_autoreg_arima()`, `create_leak_free_pipeline()`, `evaluate_rolling_out_of_sample()` |
| **Vectorized NumPy & Numba Kernels** | C vs. Fortran strides & covariance/correlation matrices, zero-copy `as_strided` views, ufuncs (`accumulate`, `reduceat`, `outer`), Numba `@vectorize` & `@guvectorize` | [`risk_kernels.py`](portfolio_engine/risk_kernels.py): `benchmark_c_vs_fortran_layout()`, `compute_cov_corr_c_vs_fortran()`, `compute_strided_rolling_volatility()`, `ewma_decay_weight_ufunc`, `compute_drawdown_ufunc_pipeline()`, `compute_pairwise_outer_spreads()`, `antithetic_monte_carlo_kernel` |
| **Out-of-Core Storage & Dashboard** | Structured dtypes, `np.memmap`, hierarchical GZIP HDF5 (`/US_Equity`, `/EU_Equity`, `/FX`), `@njit(parallel=True)` rolling VaR & Kupiec POF backtester, 4-panel Matplotlib/Seaborn plots | [`storage_viz.py`](portfolio_engine/storage_viz.py): `TICK_STRUCTURED_DTYPE`, `write_ticks_to_memmap()`, `read_ticks_from_memmap()`, `persist_portfolio_to_hdf5()`, `parallel_rolling_var_kernel()`, `kupiec_pof_test_kernel()`, `plot_portfolio_risk_dashboard()` |
| **PySpark ETL & Deep Volatility** | Partitioned Parquet PySpark ETL, broadcast join, Window rolling beta, Catalyst physical plan inspection, `.whl` packaging, PyTorch BiLSTM vs. Keras 3 GRU models | [`distributed_vol.py`](portfolio_engine/distributed_vol.py), [`pyproject.toml`](pyproject.toml), [`setup.py`](setup.py): `run_pyspark_rolling_beta_pipeline()`, `DeepVolatilityForecaster`, `train_keras_volatility_forecaster()`, [`portfolio_engine-1.0.0-py3-none-any.whl`](dist/portfolio_engine-1.0.0-py3-none-any.whl) |

---

## Key Results

| Module | Summary of Output |
| :--- | :--- |
| **Tax-Lot & Wrangling** | FIFO vs. LIFO tax-lot matching verified (`$2,000` vs. `$1,000` P&L); `3,024` multi-currency trades aligned and reshaped across `EUR`, `GBP`, `JPY`, `USD`. |
| **Econometrics & ML** | Fama-French OLS achieved `R² = 0.8851` (`DW = 1.972`); 5-fold `TimeSeriesSplit` ElasticNet achieved out-of-sample `R² = 0.8745` (`RMSE = 0.0041`). |
| **NumPy & Numba Kernels** | Zero-copy `as_strided` rolling windows & C/F covariance verified; `10,000` `@guvectorize` Monte Carlo paths yielded **95% VaR = 20.94%** and **CVaR = 26.45%**. |
| **Storage & Backtesting** | Stored `3,024` ticks in `np.memmap` & GZIP HDF5; Kupiec 99% VaR test **ACCEPTED** (`2/504` breaches, `p = 0.1212`); 4-panel dashboard saved at 300 DPI. |
| **PySpark & Deep Learning** | PySpark processed `3,024` partitioned rows with `rolling_beta` and packaged `.whl`; Keras 3 GRU (`RMSE = 0.0246`) outperformed PyTorch BiLSTM (`RMSE = 0.0273`). |
| **Automated Tests** | **12 / 12 tests passed** (`pytest tests/test_pipeline.py -v`). |

### Kernel Benchmark (`artifacts/benchmark.txt`)

```text
EWMA Decay Weights (N=200,000, numerical equivalence verified)
  Pure Python      : 0.00742s (1.00x)
  NumPy            : 0.00181s (4.10x)
  Numba @vectorize : 0.00065s (11.41x)

Rolling 99% VaR (N=20,000, window=21, numerical equivalence verified)
  Pure Python         : 0.03714s (1.00x)
  NumPy Strided View  : 0.00155s (23.94x)
  Numba @njit(par)    : 0.00024s (152.14x)
```

---

## Repository Structure

```text
Assignment-04-Portfolio-Attribution-VaR/
├── pyproject.toml                        # PEP 517 build metadata & dependencies
├── setup.py                              # Setuptools wheel build entrypoint
├── requirements.txt                      # Project dependencies
├── README.md                             # Project documentation & usage guide
├── generate_synthetic_data.py            # Multi-currency trades, FX & Fama-French generator
├── benchmark.py                          # Pure Python vs NumPy vs Numba timing suite
├── run_pipeline.py                       # Single-command master pipeline
├── portfolio_engine/                     # Distributable Python package
│   ├── __init__.py
│   ├── tax_lot_ledger.py                 # TaxLot, ABCs, Factory, Exceptions, Pandas ETL
│   ├── factor_models.py                  # Patsy, statsmodels HAC/ARIMA/ARCH, Sklearn
│   ├── risk_kernels.py                   # Strides, C/F Cov, ufuncs, Numba vectorize/guvectorize
│   ├── storage_viz.py                    # Memmap, HDF5, @njit(parallel=True), Seaborn dashboard
│   └── distributed_vol.py                # PySpark Window Beta/Catalyst, PyTorch & Keras
├── tests/
│   └── test_pipeline.py                  # 12 automated unit & integration tests
├── dist/
│   └── portfolio_engine-1.0.0-py3-none-any.whl  # Built cluster-ready wheel
└── artifacts/
    ├── portfolio_risk_dashboard.png      # 300-DPI 4-panel risk & attribution dashboard
    ├── portfolio_store.h5                # Compressed hierarchical HDF5 store (Equity + FX)
    ├── ticks_stream.mmap                 # Binary structured-dtype memory-mapped file
    ├── benchmark.txt                     # Pure Python vs NumPy vs Numba speedups
    ├── catalyst_plan.txt                 # Full Spark Catalyst logical & physical plan
    ├── ols_summary.txt                   # statsmodels HAC OLS regression summary
    ├── summary.json                      # Run metrics snapshot
    ├── trades.parquet                    # Base Parquet trade ledger
    ├── fx_rates.json                     # Asynchronous FX feed (JSON)
    ├── fx_rates.csv                      # Asynchronous FX feed (CSV)
    └── fama_french_factors.csv           # Daily Fama-French 5-factor & realized vol dataset
```

---

## Quick Start & Reproduction

### 1. Clone & Set Up Environment
> **Prerequisite:** Python `>=3.10` and a Java Runtime (`OpenJDK 17+` / `JAVA_HOME`) for PySpark local execution.

```bash
git clone https://github.com/PranjalKhadke/Assignment-04-Portfolio-Attribution-VaR.git
cd Assignment-04-Portfolio-Attribution-VaR

python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Run the Pipeline and Kernel Benchmarks
```bash
python run_pipeline.py
python benchmark.py
```

### 3. Run the Automated Test Suite
```bash
pytest tests/test_pipeline.py -v
```

### 4. Build & Deploy the Distributable Wheel (`.whl`)
```bash
python setup.py bdist_wheel
# Output: dist/portfolio_engine-1.0.0-py3-none-any.whl
# Cluster usage example:
# spark-submit --py-files dist/portfolio_engine-1.0.0-py3-none-any.whl run_pipeline.py
```
