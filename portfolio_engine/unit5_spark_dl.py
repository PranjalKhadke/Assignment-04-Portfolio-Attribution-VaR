"""
Unit V: PySpark & Deep Learning Component (6 Marks)
Course Outcome Alignment: CO4 (PySpark RDD/DataFrame, .whl Packaging, PyTorch/Deep Learning)

Key Deliverables:
1. Distributed PySpark ETL with Window Aggregations:
   - Window.partitionBy("ticker").orderBy("timestamp")
   - Rolling covariance and rolling beta calculations
2. Catalyst Physical Plan Inspection:
   - Extraction and audit of Parsed, Analyzed, Optimized, and Physical Plans via df.explain(True)
3. PyTorch Deep Recurrent Neural Network (LSTM/GRU):
   - Multi-feature sequence model predicting next-period realized volatility
   - Leak-free train/validation training loop with loss convergence tracking
4. Module Packaging for Spark Clusters:
   - Ready for packaging into a redistributable Python wheel (.whl) passed via --py-files
"""

from __future__ import annotations
import os
import sys
from pathlib import Path
from typing import Dict, Any, Tuple
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# Ensure Java environment variables for PySpark
if not os.environ.get("JAVA_HOME") and Path("/opt/homebrew/opt/openjdk").exists():
    os.environ["JAVA_HOME"] = "/opt/homebrew/opt/openjdk"
    os.environ["PATH"] = f"/opt/homebrew/opt/openjdk/bin:{os.environ.get('PATH', '')}"


# ============================================================================
# 1. PYSPARK DISTRIBUTED ETL & CATALYST OPTIMIZATION
# ============================================================================

def run_pyspark_rolling_beta_pipeline(
    trades_parquet_path: str | Path,
    fama_french_csv_path: str | Path | None = None,
    partitioned_output_dir: str | Path | None = None,
    app_name: str = "PortfolioRollingBetaAuditor",
) -> Dict[str, Any]:
    """
    Ingests partitioned Parquet trade ledgers into PySpark, broadcast-joins market
    factor returns, computes 30-period Window rolling betas (`covar_samp / var_samp`),
    and extracts the complete Catalyst optimizer physical plan.
    """
    from pyspark.sql import SparkSession
    import pyspark.sql.functions as F
    from pyspark.sql.window import Window

    current_python = sys.executable
    os.environ["PYSPARK_PYTHON"] = current_python
    os.environ["PYSPARK_DRIVER_PYTHON"] = current_python

    spark = (
        SparkSession.builder
        .master("local[2]")
        .appName(app_name)
        .config("spark.ui.enabled", "false")
        .config("spark.sql.shuffle.partitions", "2")
        .getOrCreate()
    )

    try:
        df_raw = spark.read.parquet(str(trades_parquet_path))

        # Write & re-read partitioned Parquet by asset_class to demonstrate partition pruning
        if partitioned_output_dir is not None:
            part_path = str(partitioned_output_dir)
            df_raw.write.mode("overwrite").partitionBy("asset_class").parquet(part_path)
            df = spark.read.parquet(part_path)
        else:
            df = df_raw

        df = df.withColumn("trade_date", F.substring(F.col("timestamp"), 1, 10))

        # Join market factor return (mkt_rf) using broadcast hint when benchmark CSV is provided
        if fama_french_csv_path is not None:
            ff_df = (
                spark.read.option("header", "true").option("inferSchema", "true")
                .csv(str(fama_french_csv_path))
                .select(F.col("timestamp").alias("trade_date"), F.col("mkt_rf").cast("double"))
            )
            df = df.join(F.broadcast(ff_df), on="trade_date", how="left").fillna({"mkt_rf": 0.0})
        else:
            df = df.withColumn("mkt_rf", F.lit(0.0005))

        # Define Window partitioned by ticker and ordered by timestamp
        window_spec = Window.partitionBy("ticker").orderBy("timestamp")
        rolling_30_window = Window.partitionBy("ticker").orderBy("timestamp").rowsBetween(-30, 0)

        # 1. Compute percentage return = (price - lag(price)) / lag(price)
        df_returns = df.withColumn(
            "prev_price",
            F.lag("price", 1).over(window_spec)
        ).withColumn(
            "asset_return",
            F.when(F.col("prev_price").isNotNull(), (F.col("price") - F.col("prev_price")) / F.col("prev_price")).otherwise(0.0)
        )

        # 2. Windowed rolling statistics including rolling beta = cov(r_i, r_m) / var(r_m)
        df_features = (
            df_returns
            .withColumn("rolling_mean_return", F.avg("asset_return").over(rolling_30_window))
            .withColumn("rolling_volatility", F.stddev("asset_return").over(rolling_30_window))
            .withColumn("rolling_cov_mkt", F.covar_samp("asset_return", "mkt_rf").over(rolling_30_window))
            .withColumn("rolling_var_mkt", F.var_samp("mkt_rf").over(rolling_30_window))
            .withColumn(
                "rolling_beta",
                F.when(F.col("rolling_var_mkt") > 1e-12, F.col("rolling_cov_mkt") / F.col("rolling_var_mkt")).otherwise(1.0),
            )
            .withColumn("rolling_volume", F.sum("volume").over(rolling_30_window))
            .fillna(0.0)
        )

        # 3. Capture Catalyst Query Execution Plans
        import io
        from contextlib import redirect_stdout

        plan_capture = io.StringIO()
        with redirect_stdout(plan_capture):
            df_features.explain(mode="extended")

        catalyst_plan_str = plan_capture.getvalue()

        # Collect sample records to driver
        sample_rows = df_features.limit(10).toPandas()

        return {
            "row_count": df_features.count(),
            "catalyst_plan": catalyst_plan_str,
            "sample_dataframe": sample_rows,
            "status": "SUCCESS",
        }
    finally:
        spark.stop()


# ============================================================================
# 2. PYTORCH RECURRENT NEURAL NETWORK (DEEP VOLATILITY FORECASTER)
# ============================================================================

class TimeSeriesSequenceDataset(Dataset):
    """
    PyTorch Dataset generating sliding sequence windows:
    X: (sequence_length, n_features)
    y: (1,) Target realized volatility at time t + horizon
    Guarantees strict temporal causality (no forward-looking leakage).
    """
    def __init__(self, features: np.ndarray, targets: np.ndarray, seq_len: int = 20):
        self.seq_len = seq_len
        self.X_data = []
        self.y_data = []

        n_samples = len(features) - seq_len
        for i in range(n_samples):
            self.X_data.append(features[i : i + seq_len])
            self.y_data.append(targets[i + seq_len])

        self.X_tensor = torch.tensor(np.array(self.X_data), dtype=torch.float32)
        self.y_tensor = torch.tensor(np.array(self.y_data), dtype=torch.float32).unsqueeze(-1)

    def __len__(self) -> int:
        return len(self.X_data)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.X_tensor[idx], self.y_tensor[idx]


class DeepVolatilityForecaster(nn.Module):
    """
    Bidirectional LSTM Deep Volatility Forecaster:
    - BiLSTM encoder capturing multi-horizon temporal dependencies
    - Fully connected bottleneck with LeakyReLU and Dropout
    - Single output forecasting annualized volatility
    """
    def __init__(self, input_dim: int, hidden_dim: int = 64, num_layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=True,
        )
        self.regressor = nn.Sequential(
            nn.Linear(hidden_dim * 2, 32),
            nn.LeakyReLU(negative_slope=0.1),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
            nn.Softplus(),  # Enforce non-negative volatility constraint
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (batch_size, seq_len, input_dim)
        lstm_out, _ = self.lstm(x)
        # Use last sequence time step
        last_hidden = lstm_out[:, -1, :]
        out = self.regressor(last_hidden)
        return out


def train_deep_volatility_forecaster(
    features: np.ndarray,
    target_volatility: np.ndarray,
    seq_len: int = 20,
    epochs: int = 15,
    batch_size: int = 32,
    lr: float = 1e-3,
    train_split: float = 0.8,
) -> Dict[str, Any]:
    """
    Trains the PyTorch Deep Volatility Forecaster with AdamW optimization
    and Mean Squared Error (MSE) loss.
    """
    torch.manual_seed(42)
    np.random.seed(42)

    n_total = len(features)
    split_idx = int(n_total * train_split)

    X_train, X_val = features[:split_idx], features[split_idx:]
    y_train, y_val = target_volatility[:split_idx], target_volatility[split_idx:]

    train_dataset = TimeSeriesSequenceDataset(X_train, y_train, seq_len=seq_len)
    val_dataset = TimeSeriesSequenceDataset(X_val, y_val, seq_len=seq_len)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    input_dim = features.shape[1]
    model = DeepVolatilityForecaster(input_dim=input_dim, hidden_dim=64, num_layers=2)
    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    history = {"train_loss": [], "val_loss": []}

    model.train()
    for epoch in range(epochs):
        epoch_train_losses = []
        for batch_x, batch_y in train_loader:
            optimizer.zero_grad()
            preds = model(batch_x)
            loss = criterion(preds, batch_y)
            loss.backward()
            optimizer.step()
            epoch_train_losses.append(loss.item())

        model.eval()
        epoch_val_losses = []
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                preds = model(batch_x)
                loss = criterion(preds, batch_y)
                epoch_val_losses.append(loss.item())

        model.train()
        avg_train = float(np.mean(epoch_train_losses))
        avg_val = float(np.mean(epoch_val_losses))
        history["train_loss"].append(avg_train)
        history["val_loss"].append(avg_val)

    # Final evaluation on validation set
    model.eval()
    val_preds = []
    val_actuals = []
    with torch.no_grad():
        for batch_x, batch_y in val_loader:
            p = model(batch_x)
            val_preds.extend(p.squeeze(-1).numpy())
            val_actuals.extend(batch_y.squeeze(-1).numpy())

    val_preds_arr = np.array(val_preds)
    val_actuals_arr = np.array(val_actuals)

    val_rmse = float(np.sqrt(np.mean((val_preds_arr - val_actuals_arr) ** 2)))
    val_mae = float(np.mean(np.abs(val_preds_arr - val_actuals_arr)))

    return {
        "model": model,
        "history": history,
        "val_rmse": val_rmse,
        "val_mae": val_mae,
        "val_preds": val_preds_arr,
        "val_actuals": val_actuals_arr,
        "final_train_loss": history["train_loss"][-1],
        "final_val_loss": history["val_loss"][-1],
    }


def train_keras_volatility_forecaster(
    features: np.ndarray,
    target_volatility: np.ndarray,
    seq_len: int = 20,
    epochs: int = 12,
    batch_size: int = 32,
    lr: float = 1e-3,
    train_split: float = 0.8,
) -> Dict[str, Any]:
    """
    Trains a Keras 3 (PyTorch backend) GRU sequence model to benchmark
    against the PyTorch BiLSTM realized-volatility forecaster.
    """
    os.environ.setdefault("KERAS_BACKEND", "torch")
    import keras

    keras.utils.set_random_seed(42)

    n_total = len(features)
    split_idx = int(n_total * train_split)

    X_train_raw, X_val_raw = features[:split_idx], features[split_idx:]
    y_train_raw, y_val_raw = target_volatility[:split_idx], target_volatility[split_idx:]

    def _make_sequences(x_arr: np.ndarray, y_arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        xs, ys = [], []
        for i in range(len(x_arr) - seq_len):
            xs.append(x_arr[i : i + seq_len])
            ys.append(y_arr[i + seq_len])
        return np.array(xs, dtype=np.float32), np.array(ys, dtype=np.float32)

    X_train, y_train = _make_sequences(X_train_raw, y_train_raw)
    X_val, y_val = _make_sequences(X_val_raw, y_val_raw)

    model = keras.Sequential([
        keras.Input(shape=(seq_len, features.shape[1])),
        keras.layers.GRU(48, return_sequences=False),
        keras.layers.Dropout(0.2),
        keras.layers.Dense(24, activation="relu"),
        keras.layers.Dense(1, activation="softplus"),
    ])
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=lr),
        loss="mse",
    )

    fit_hist = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        shuffle=False,
        verbose=0,
    )

    val_preds = model.predict(X_val, verbose=0).ravel()
    val_rmse = float(np.sqrt(np.mean((val_preds - y_val) ** 2)))
    val_mae = float(np.mean(np.abs(val_preds - y_val)))

    return {
        "model": model,
        "backend": keras.backend.backend(),
        "val_rmse": val_rmse,
        "val_mae": val_mae,
        "final_train_loss": float(fit_hist.history["loss"][-1]),
        "final_val_loss": float(fit_hist.history["val_loss"][-1]),
    }
