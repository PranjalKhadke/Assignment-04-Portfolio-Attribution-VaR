import csv
import json
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd


class PortfolioEngineError(Exception):
    pass


class CurrencyMismatchError(PortfolioEngineError):
    def __init__(self, expected, actual, message=None):
        self.expected = expected
        self.actual = actual
        msg = message or f"Currency mismatch: expected {expected}, got {actual} without an FX bridge."
        super().__init__(msg)


class StaleFXRateException(PortfolioEngineError):
    def __init__(self, currency_pair, latency_seconds, threshold_seconds=86400.0):
        self.currency_pair = currency_pair
        self.latency_seconds = latency_seconds
        self.threshold_seconds = threshold_seconds
        super().__init__(
            f"Stale FX rate for {currency_pair}: {latency_seconds:.1f}s exceeds {threshold_seconds:.1f}s limit."
        )


class NegativeTaxLotInventoryError(PortfolioEngineError):
    def __init__(self, ticker, requested_shares, available_shares):
        self.ticker = ticker
        self.requested_shares = requested_shares
        self.available_shares = available_shares
        super().__init__(
            f"Insufficient {ticker} inventory: requested {requested_shares:.4f}, available {available_shares:.4f}."
        )


class WashSaleViolationError(PortfolioEngineError):
    pass


@dataclass(frozen=True, slots=True)
class TaxLot:
    lot_id: str
    ticker: str
    timestamp: pd.Timestamp
    shares: float
    cost_per_share: float
    currency: str
    asset_class: str = "Equity"

    @property
    def total_cost(self):
        return self.shares * self.cost_per_share


@dataclass(frozen=True, slots=True)
class RealizedGainLossRecord:
    close_id: str
    lot_id: str
    ticker: str
    open_timestamp: pd.Timestamp
    close_timestamp: pd.Timestamp
    shares: float
    cost_basis_per_share: float
    sell_price_per_share: float
    currency: str
    realized_pnl: float
    holding_period_days: float


class TaxLotAccountingStrategy(ABC):
    """Strategy interface for closing open tax lots during a sell order."""

    @abstractmethod
    def match_lots(self, open_lots, sell_shares, sell_price, sell_time):
        """Match open tax lots against a sell and return leftover lots plus closed records."""


def _relief_in_order(ordered_lots, sell_shares, sell_price, sell_time):
    remaining = sell_shares
    realized = []
    leftover = []
    stamp = sell_time.strftime("%Y%m%d%H%M%S")

    for lot in ordered_lots:
        if remaining <= 1e-9:
            leftover.append(lot)
            continue

        if lot.shares <= remaining + 1e-9:
            matched = lot.shares
            remaining -= matched
            prefix = "REL"
        else:
            matched = remaining
            remaining = 0.0
            prefix = "PART"
            leftover.append(
                TaxLot(
                    lot_id=lot.lot_id,
                    ticker=lot.ticker,
                    timestamp=lot.timestamp,
                    shares=lot.shares - matched,
                    cost_per_share=lot.cost_per_share,
                    currency=lot.currency,
                    asset_class=lot.asset_class,
                )
            )

        realized.append(
            RealizedGainLossRecord(
                close_id=f"{prefix}_{lot.lot_id}_{stamp}",
                lot_id=lot.lot_id,
                ticker=lot.ticker,
                open_timestamp=lot.timestamp,
                close_timestamp=sell_time,
                shares=matched,
                cost_basis_per_share=lot.cost_per_share,
                sell_price_per_share=sell_price,
                currency=lot.currency,
                realized_pnl=(sell_price - lot.cost_per_share) * matched,
                holding_period_days=(sell_time - lot.timestamp).total_seconds() / 86400.0,
            )
        )

    if remaining > 1e-9:
        avail = sum(lot.shares for lot in ordered_lots)
        ticker = ordered_lots[0].ticker if ordered_lots else "UNKNOWN"
        raise NegativeTaxLotInventoryError(ticker, sell_shares, avail)

    return leftover, realized


class FIFOTaxLotStrategy(TaxLotAccountingStrategy):
    def match_lots(self, open_lots, sell_shares, sell_price, sell_time):
        ordered = sorted(open_lots, key=lambda lot: lot.timestamp)
        return _relief_in_order(ordered, sell_shares, sell_price, sell_time)


class LIFOTaxLotStrategy(TaxLotAccountingStrategy):
    def match_lots(self, open_lots, sell_shares, sell_price, sell_time):
        ordered = sorted(open_lots, key=lambda lot: lot.timestamp, reverse=True)
        leftover, realized = _relief_in_order(ordered, sell_shares, sell_price, sell_time)
        leftover.sort(key=lambda lot: lot.timestamp)
        return leftover, realized


class TaxLotStrategyFactory:
    """Create a FIFO or LIFO lot-matching strategy by name."""

    _STRATEGIES = {
        "FIFO": FIFOTaxLotStrategy,
        "LIFO": LIFOTaxLotStrategy,
    }

    @classmethod
    def create(cls, method):
        key = method.strip().upper()
        if key not in cls._STRATEGIES:
            raise ValueError(f"Unsupported tax-lot strategy '{method}'. Choose from {list(cls._STRATEGIES)}.")
        return cls._STRATEGIES[key]()


class TaxLotLedger:
    """In-memory multi-ticker tax-lot ledger supporting sequence indexing and iteration."""

    __slots__ = ("_lots", "_strategy", "_closed_records")

    def __init__(self, strategy=None):
        self._lots = {}
        self._strategy = strategy or FIFOTaxLotStrategy()
        self._closed_records = []

    def set_strategy(self, strategy):
        self._strategy = strategy

    def add_lot(self, lot):
        self._lots.setdefault(lot.ticker, []).append(lot)

    def execute_sell(self, ticker, shares, price, timestamp):
        if not self._lots.get(ticker):
            raise NegativeTaxLotInventoryError(ticker, shares, 0.0)
        remaining, records = self._strategy.match_lots(self._lots[ticker], shares, price, timestamp)
        self._lots[ticker] = remaining
        self._closed_records.extend(records)
        return records

    def get_ticker_inventory(self, ticker):
        return sum(lot.shares for lot in self._lots.get(ticker, []))

    @property
    def closed_records(self):
        return list(self._closed_records)

    def __getitem__(self, index):
        all_lots = [lot for lots in self._lots.values() for lot in lots]
        return all_lots[index]

    def __iter__(self):
        for lots in self._lots.values():
            yield from lots

    def __len__(self):
        return sum(len(lots) for lots in self._lots.values())

    def __repr__(self):
        return (
            f"<TaxLotLedger strategy={self._strategy.__class__.__name__} "
            f"open_lots={len(self)} tickers={list(self._lots.keys())}>"
        )


class SafeFXFeedLoader:
    """Context manager for loading JSON/CSV FX rate feeds with guaranteed file closure."""

    def __init__(self, file_path, base_currency="USD"):
        self.file_path = Path(file_path)
        self.base_currency = base_currency
        self._file_handle = None
        self.rates = {}

    def __enter__(self):
        if not self.file_path.exists():
            raise FileNotFoundError(f"FX feed file not found: {self.file_path}")

        self._file_handle = open(self.file_path, "r", encoding="utf-8")
        ext = self.file_path.suffix.lower()
        if ext == ".json":
            for item in json.load(self._file_handle):
                self.rates[(item["base"], item["quote"])] = float(item["rate"])
        elif ext in {".csv", ".tsv"}:
            for row in csv.DictReader(self._file_handle):
                self.rates[(row["base"], row["quote"])] = float(row["rate"])
        else:
            raise ValueError(f"Unsupported FX feed format: {self.file_path.suffix}")
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self._file_handle is not None and not self._file_handle.closed:
            self._file_handle.close()
        return False

    def get_rate(self, from_currency, to_currency):
        if from_currency == to_currency:
            return 1.0
        if (from_currency, to_currency) in self.rates:
            return self.rates[(from_currency, to_currency)]
        if (to_currency, from_currency) in self.rates:
            return 1.0 / self.rates[(to_currency, from_currency)]
        raise CurrencyMismatchError(
            expected=to_currency,
            actual=from_currency,
            message=f"No FX conversion rate found for {from_currency}->{to_currency}.",
        )


def align_fx_rates_asof(trades_df, fx_df):
    """Backward-align trade timestamps to the latest available FX quote per currency."""
    t_sorted = trades_df.copy()
    f_sorted = fx_df.copy()
    # merge_asof requires matching datetime dtypes and ascending timestamp order
    t_sorted["timestamp"] = pd.to_datetime(t_sorted["timestamp"])
    f_sorted["timestamp"] = pd.to_datetime(f_sorted["timestamp"])
    t_sorted = t_sorted.sort_values("timestamp")
    f_sorted = f_sorted.sort_values("timestamp")

    merged = pd.merge_asof(
        t_sorted,
        f_sorted[["timestamp", "currency", "fx_rate_to_usd"]],
        on="timestamp",
        by="currency",
        direction="backward",
    )
    merged["fx_rate_to_usd"] = merged["fx_rate_to_usd"].fillna(1.0)
    return merged


def compute_multicurrency_pnl_pipeline(trades_df, fx_df, base_currency="USD"):
    """Aggregate USD-converted trade volume, cost basis, and realized P&L by daily cohort."""
    return (
        trades_df
        .pipe(align_fx_rates_asof, fx_df=fx_df)
        .assign(
            local_trade_value=lambda df: df["shares"] * df["price"],
            base_trade_value=lambda df: df["local_trade_value"] * df["fx_rate_to_usd"],
            trade_cost_usd=lambda df: df["shares"] * df["cost_basis"] * df["fx_rate_to_usd"],
            trade_date=lambda df: pd.to_datetime(df["timestamp"]).dt.date,
            local_realized_pnl=lambda df: np.where(
                df["action"] == "SELL",
                (df["price"] - df["cost_basis"]) * df["shares"],
                0.0,
            ),
            base_realized_pnl=lambda df: df["local_realized_pnl"] * df["fx_rate_to_usd"],
        )
        .groupby(["trade_date", "asset_class", "currency", "ticker"])
        .agg(
            total_shares_traded=("shares", "sum"),
            total_base_volume=("base_trade_value", "sum"),
            total_base_cost=("trade_cost_usd", "sum"),
            net_base_realized_pnl=("base_realized_pnl", "sum"),
            weighted_avg_price=("price", "mean"),
            latest_fx_rate=("fx_rate_to_usd", "last"),
        )
        .assign(
            roi_realized_pct=lambda df: np.where(
                df["total_base_cost"] > 0,
                (df["net_base_realized_pnl"] / df["total_base_cost"]) * 100.0,
                0.0,
            )
        )
        .sort_index()
    )


def reshape_currency_pnl_matrix(pnl_summary):
    """Pivot MultiIndex realized P&L into a date-by-currency table."""
    return (
        pnl_summary
        .groupby(level=["trade_date", "currency"])["net_base_realized_pnl"]
        .sum()
        .unstack(level="currency", fill_value=0.0)
        .sort_index()
    )
