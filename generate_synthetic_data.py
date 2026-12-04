import json
from pathlib import Path
import numpy as np
import pandas as pd


def generate_market_dataset(output_dir="artifacts", n_days=504, random_seed=42):
    np.random.seed(random_seed)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    date_range = pd.date_range("2024-01-02", periods=n_days, freq="B")

    fx_records = []
    current_rates = {"EUR": 1.08, "GBP": 1.28, "JPY": 0.0067, "USD": 1.00}
    for dt in date_range:
        for ccy in ["EUR", "GBP", "JPY", "USD"]:
            if ccy != "USD":
                current_rates[ccy] *= 1.0 + np.random.normal(0.0, 0.004)
            fx_records.append({
                "timestamp": dt.strftime("%Y-%m-%d %H:%M:%S"),
                "currency": ccy,
                "base": ccy,
                "quote": "USD",
                "fx_rate_to_usd": current_rates[ccy],
                "rate": current_rates[ccy],
            })

    fx_df = pd.DataFrame(fx_records)
    fx_json_path = out_path / "fx_rates.json"
    fx_csv_path = out_path / "fx_rates.csv"
    with open(fx_json_path, "w", encoding="utf-8") as f:
        json.dump(fx_records, f, indent=2)
    fx_df.to_csv(fx_csv_path, index=False)

    assets_meta = [
        {"ticker": "AAPL", "asset_class": "US_Equity", "currency": "USD", "s0": 180.0, "vol": 0.22, "drift": 0.10},
        {"ticker": "MSFT", "asset_class": "US_Equity", "currency": "USD", "s0": 390.0, "vol": 0.20, "drift": 0.12},
        {"ticker": "SAP", "asset_class": "EU_Equity", "currency": "EUR", "s0": 170.0, "vol": 0.24, "drift": 0.09},
        {"ticker": "ASML", "asset_class": "EU_Equity", "currency": "EUR", "s0": 850.0, "vol": 0.28, "drift": 0.14},
        {"ticker": "AZN", "asset_class": "UK_Equity", "currency": "GBP", "s0": 115.0, "vol": 0.18, "drift": 0.07},
        {"ticker": "7203", "asset_class": "JP_Equity", "currency": "JPY", "s0": 2600.0, "vol": 0.21, "drift": 0.08},
    ]

    trade_records = []
    trade_id = 1
    dt_step = 1.0 / 252.0

    for asset in assets_meta:
        price = asset["s0"]
        drift = asset["drift"]
        vol = asset["vol"]

        for dt in date_range:
            shock = np.random.normal(0.0, 1.0)
            ret = (drift - 0.5 * vol * vol) * dt_step + vol * np.sqrt(dt_step) * shock
            price = max(price * np.exp(ret), 1.0)

            action = np.random.choice(["BUY", "SELL", "HOLD"], p=[0.45, 0.45, 0.10])
            shares = float(np.random.randint(10, 500))
            cost_basis = price * np.random.uniform(0.92, 1.05) if action == "SELL" else price

            trade_records.append({
                "trade_id": f"TRX_{trade_id:06d}",
                "timestamp": dt.strftime("%Y-%m-%d %H:%M:%S"),
                "ticker": asset["ticker"],
                "asset_class": asset["asset_class"],
                "currency": asset["currency"],
                "action": action,
                "shares": shares,
                "price": round(price, 4),
                "cost_basis": round(cost_basis, 4),
                "volume": shares * price,
            })
            trade_id += 1

    trades_df = pd.DataFrame(trade_records)
    trades_parquet_path = out_path / "trades.parquet"
    trades_csv_path = out_path / "trades.csv"
    trades_df.to_parquet(trades_parquet_path, index=False)
    trades_df.to_csv(trades_csv_path, index=False)

    mkt_rf = np.random.normal(0.0004, 0.010, n_days)
    smb = np.random.normal(0.0001, 0.005, n_days)
    hml = np.random.normal(0.0001, 0.006, n_days)
    rmw = np.random.normal(0.0002, 0.004, n_days)
    cma = np.random.normal(0.0001, 0.004, n_days)
    rf = np.full(n_days, 0.00018)

    excess_return = (
        1.10 * mkt_rf
        + 0.25 * smb
        - 0.15 * hml
        + 0.30 * rmw
        - 0.10 * cma
        + 0.02 * (mkt_rf ** 2)
        + np.random.normal(0.0, 0.004, n_days)
    )
    realized_vol = pd.Series(excess_return).rolling(20, min_periods=5).std().bfill().values * np.sqrt(252)

    ff_df = pd.DataFrame({
        "timestamp": date_range.strftime("%Y-%m-%d"),
        "mkt_rf": mkt_rf,
        "smb": smb,
        "hml": hml,
        "rmw": rmw,
        "cma": cma,
        "rf": rf,
        "excess_return": excess_return,
        "realized_vol": realized_vol,
        "asset_class": np.random.choice(["Equity", "FixedIncome", "FX"], size=n_days),
    })
    ff_csv_path = out_path / "fama_french_factors.csv"
    ff_df.to_csv(ff_csv_path, index=False)

    return {
        "trades_parquet": trades_parquet_path,
        "trades_csv": trades_csv_path,
        "fx_json": fx_json_path,
        "fx_csv": fx_csv_path,
        "fama_french_csv": ff_csv_path,
        "n_trades": len(trades_df),
        "n_days": n_days,
    }


if __name__ == "__main__":
    info = generate_market_dataset()
    for k, v in info.items():
        print(f"{k}: {v}")
