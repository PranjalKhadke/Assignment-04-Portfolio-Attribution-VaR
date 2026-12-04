import io
import os
import sys
from contextlib import redirect_stdout
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

if not os.environ.get("JAVA_HOME") and Path("/opt/homebrew/opt/openjdk").exists():
    os.environ["JAVA_HOME"] = "/opt/homebrew/opt/openjdk"
    os.environ["PATH"] = f"/opt/homebrew/opt/openjdk/bin:{os.environ.get('PATH', '')}"


def run_pyspark_rolling_beta_pipeline(
    trades_parquet_path,
    fama_french_csv_path=None,
    partitioned_output_dir=None,
    app_name="PortfolioRollingBetaAuditor",
):
    """Compute windowed 30-day rolling asset betas in PySpark and capture the Catalyst plan."""
    from pyspark.sql import SparkSession
    import pyspark.sql.functions as F
    from pyspark.sql.window import Window

    os.environ["PYSPARK_PYTHON"] = sys.executable
    os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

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

        if partitioned_output_dir is not None:
            part_path = str(partitioned_output_dir)
            df_raw.write.mode("overwrite").partitionBy("asset_class").parquet(part_path)
            df = spark.read.parquet(part_path)
        else:
            df = df_raw

        df = df.withColumn("trade_date", F.substring(F.col("timestamp"), 1, 10))

        if fama_french_csv_path is not None:
            ff_df = (
                spark.read.option("header", "true").option("inferSchema", "true")
                .csv(str(fama_french_csv_path))
                .select(F.col("timestamp").alias("trade_date"), F.col("mkt_rf").cast("double"))
            )
            df = df.join(F.broadcast(ff_df), on="trade_date", how="left").fillna({"mkt_rf": 0.0})
        else:
            df = df.withColumn("mkt_rf", F.lit(0.0005))

        window_spec = Window.partitionBy("ticker").orderBy("timestamp")
        rolling_30 = Window.partitionBy("ticker").orderBy("timestamp").rowsBetween(-30, 0)

        df_returns = df.withColumn("prev_price", F.lag("price", 1).over(window_spec)).withColumn(
            "asset_return",
            F.when(F.col("prev_price").isNotNull(), (F.col("price") - F.col("prev_price")) / F.col("prev_price")).otherwise(0.0),
        )

        df_features = (
            df_returns
            .withColumn("rolling_mean_return", F.avg("asset_return").over(rolling_30))
            .withColumn("rolling_volatility", F.stddev("asset_return").over(rolling_30))
            .withColumn("rolling_cov_mkt", F.covar_samp("asset_return", "mkt_rf").over(rolling_30))
            .withColumn("rolling_var_mkt", F.var_samp("mkt_rf").over(rolling_30))
            .withColumn(
                "rolling_beta",
                F.when(F.col("rolling_var_mkt") > 1e-12, F.col("rolling_cov_mkt") / F.col("rolling_var_mkt")).otherwise(1.0),
            )
            .withColumn("rolling_volume", F.sum("volume").over(rolling_30))
            .fillna(0.0)
        )

        plan_capture = io.StringIO()
        with redirect_stdout(plan_capture):
            df_features.explain(mode="extended")

        return {
            "row_count": df_features.count(),
            "catalyst_plan": plan_capture.getvalue(),
            "sample_dataframe": df_features.limit(10).toPandas(),
            "status": "SUCCESS",
        }
    finally:
        spark.stop()


class TimeSeriesSequenceDataset(Dataset):
    def __init__(self, features, targets, seq_len=20):
        self.seq_len = seq_len
        x_seq = []
        y_seq = []
        for i in range(len(features) - seq_len):
            x_seq.append(features[i : i + seq_len])
            y_seq.append(targets[i + seq_len])

        self.X_tensor = torch.tensor(np.array(x_seq), dtype=torch.float32)
        self.y_tensor = torch.tensor(np.array(y_seq), dtype=torch.float32).unsqueeze(-1)

    def __len__(self):
        return len(self.X_tensor)

    def __getitem__(self, idx):
        return self.X_tensor[idx], self.y_tensor[idx]


class DeepVolatilityForecaster(nn.Module):
    """Bidirectional LSTM network predicting annualized realized volatility."""

    def __init__(self, input_dim, hidden_dim=64, num_layers=2, dropout=0.2):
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
            nn.Softplus(),
        )

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        return self.regressor(lstm_out[:, -1, :])


def train_deep_volatility_forecaster(
    features,
    target_volatility,
    seq_len=20,
    epochs=15,
    batch_size=32,
    lr=1e-3,
    train_split=0.8,
):
    """Train the PyTorch BiLSTM forecaster on causal factor sequences."""
    torch.manual_seed(42)
    np.random.seed(42)

    split_idx = int(len(features) * train_split)
    train_ds = TimeSeriesSequenceDataset(features[:split_idx], target_volatility[:split_idx], seq_len=seq_len)
    val_ds = TimeSeriesSequenceDataset(features[split_idx:], target_volatility[split_idx:], seq_len=seq_len)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model = DeepVolatilityForecaster(input_dim=features.shape[1], hidden_dim=64, num_layers=2)
    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    history = {"train_loss": [], "val_loss": []}

    for _ in range(epochs):
        model.train()
        train_losses = []
        for batch_x, batch_y in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(batch_x), batch_y)
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())

        model.eval()
        val_losses = []
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                val_losses.append(criterion(model(batch_x), batch_y).item())

        history["train_loss"].append(float(np.mean(train_losses)))
        history["val_loss"].append(float(np.mean(val_losses)))

    model.eval()
    val_preds, val_actuals = [], []
    with torch.no_grad():
        for batch_x, batch_y in val_loader:
            val_preds.extend(model(batch_x).squeeze(-1).numpy())
            val_actuals.extend(batch_y.squeeze(-1).numpy())

    val_preds_arr = np.array(val_preds)
    val_actuals_arr = np.array(val_actuals)

    return {
        "model": model,
        "history": history,
        "val_rmse": float(np.sqrt(np.mean((val_preds_arr - val_actuals_arr) ** 2))),
        "val_mae": float(np.mean(np.abs(val_preds_arr - val_actuals_arr))),
        "val_preds": val_preds_arr,
        "val_actuals": val_actuals_arr,
        "final_train_loss": history["train_loss"][-1],
        "final_val_loss": history["val_loss"][-1],
    }


def _build_sequences(x_arr, y_arr, seq_len):
    xs, ys = [], []
    for i in range(len(x_arr) - seq_len):
        xs.append(x_arr[i : i + seq_len])
        ys.append(y_arr[i + seq_len])
    return np.array(xs, dtype=np.float32), np.array(ys, dtype=np.float32)


def train_keras_volatility_forecaster(
    features,
    target_volatility,
    seq_len=20,
    epochs=12,
    batch_size=32,
    lr=1e-3,
    train_split=0.8,
):
    """Train a Keras 3 GRU forecaster on the PyTorch backend for comparison."""
    os.environ.setdefault("KERAS_BACKEND", "torch")
    import keras

    keras.utils.set_random_seed(42)

    split_idx = int(len(features) * train_split)
    X_train, y_train = _build_sequences(features[:split_idx], target_volatility[:split_idx], seq_len)
    X_val, y_val = _build_sequences(features[split_idx:], target_volatility[split_idx:], seq_len)

    model = keras.Sequential([
        keras.Input(shape=(seq_len, features.shape[1])),
        keras.layers.GRU(48, return_sequences=False),
        keras.layers.Dropout(0.2),
        keras.layers.Dense(24, activation="relu"),
        keras.layers.Dense(1, activation="softplus"),
    ])
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=lr), loss="mse")

    fit_hist = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        shuffle=False,
        verbose=0,
    )

    val_preds = model.predict(X_val, verbose=0).ravel()
    return {
        "model": model,
        "backend": keras.backend.backend(),
        "val_rmse": float(np.sqrt(np.mean((val_preds - y_val) ** 2))),
        "val_mae": float(np.mean(np.abs(val_preds - y_val))),
        "final_train_loss": float(fit_hist.history["loss"][-1]),
        "final_val_loss": float(fit_hist.history["val_loss"][-1]),
    }
