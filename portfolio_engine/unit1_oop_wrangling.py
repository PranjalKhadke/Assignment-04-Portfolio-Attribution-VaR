"""
Unit I: OOP & Wrangling Component (6 Marks)
Course Outcome Alignment: CO1 (Classes, ABCs, File I/O, Exceptions, Pandas Chaining)

Key Deliverables:
1. Custom Exception Hierarchy:
   - PortfolioEngineError, CurrencyMismatchError, StaleFXRateException, NegativeTaxLotInventoryError
2. Class Architecture with __slots__ & ABCs:
   - TaxLot (immutable, memory-efficient via slots)
   - TaxLotAccountingStrategy (ABC) -> FIFOTaxLotStrategy, LIFOTaxLotStrategy
   - TaxLotLedger (custom container implementing __getitem__, __iter__, __len__)
3. Exception-Safe File I/O Context Manager:
   - SafeFXFeedLoader handling JSON/CSV tick feeds with validation
4. Declarative Pandas Method Chaining Pipeline:
   - merge_asof alignment of trade ticks with FX feeds
   - MultiIndex groupby aggregation computing daily multi-currency P&L
"""

from __future__ import annotations
import csv
import json
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, List, Optional, Tuple, Dict, Any
import numpy as np
import pandas as pd


# ============================================================================
# 1. CUSTOM EXCEPTION HIERARCHY
# ============================================================================

class PortfolioEngineError(Exception):
    """Base exception for all portfolio engine operations."""
    pass


class CurrencyMismatchError(PortfolioEngineError):
    """Raised when an operation attempts settlement across un-hedged, mismatched currencies."""
    def __init__(self, expected: str, actual: str, message: Optional[str] = None):
        self.expected = expected
        self.actual = actual
        msg = message or f"Currency mismatch detected: expected {expected}, received {actual} without active FX bridge."
        super().__init__(msg)


class StaleFXRateException(PortfolioEngineError):
    """Raised when an FX rate exceeds the maximum permissible latency threshold."""
    def __init__(self, currency_pair: str, latency_seconds: float, threshold_seconds: float = 86400.0):
        self.currency_pair = currency_pair
        self.latency_seconds = latency_seconds
        self.threshold_seconds = threshold_seconds
        super().__init__(
            f"Stale FX rate for {currency_pair}: latency of {latency_seconds:.1f}s "
            f"exceeds maximum threshold of {threshold_seconds:.1f}s."
        )


class NegativeTaxLotInventoryError(PortfolioEngineError):
    """Raised when sell orders exceed the currently available tax-lot inventory."""
    def __init__(self, ticker: str, requested_shares: float, available_shares: float):
        self.ticker = ticker
        self.requested_shares = requested_shares
        self.available_shares = available_shares
        super().__init__(
            f"Insufficient inventory for {ticker}: requested sell of {requested_shares:.4f} shares "
            f"but only {available_shares:.4f} shares available in active tax lots."
        )


class WashSaleViolationError(PortfolioEngineError):
    """Raised when a replacement position is acquired within the 30-day wash-sale restriction window."""
    pass


# ============================================================================
# 2. DATA STRUCTURES & TAX-LOT ACCOUNTING STRATEGIES (ABCs & __slots__)
# ============================================================================

@dataclass(frozen=True, slots=True)
class TaxLot:
    """
    Immutable representation of an acquired asset tax lot.
    Utilizes __slots__ to eliminate per-instance __dict__ memory overhead for millions of records.
    """
    lot_id: str
    ticker: str
    timestamp: pd.Timestamp
    shares: float
    cost_per_share: float
    currency: str
    asset_class: str = "Equity"

    @property
    def total_cost(self) -> float:
        return self.shares * self.cost_per_share


@dataclass(frozen=True, slots=True)
class RealizedGainLossRecord:
    """Audit record generated when a tax lot is matched and closed."""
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
    """Abstract Strategy defining the algorithm for matching open tax lots upon disposition."""

    @abstractmethod
    def match_lots(
        self,
        open_lots: List[TaxLot],
        sell_shares: float,
        sell_price: float,
        sell_time: pd.Timestamp,
    ) -> Tuple[List[TaxLot], List[RealizedGainLossRecord]]:
        """
        Decomposes open lots according to the accounting rule.
        Returns:
            Tuple of (remaining_open_lots, realized_gain_loss_records)
        """
        pass


class FIFOTaxLotStrategy(TaxLotAccountingStrategy):
    """First-In, First-Out (FIFO) tax-lot relief methodology."""

    def match_lots(
        self,
        open_lots: List[TaxLot],
        sell_shares: float,
        sell_price: float,
        sell_time: pd.Timestamp,
    ) -> Tuple[List[TaxLot], List[RealizedGainLossRecord]]:
        remaining_to_sell = sell_shares
        realized_records: List[RealizedGainLossRecord] = []
        new_open_lots: List[TaxLot] = []

        # Sort chronologically (earliest first)
        sorted_lots = sorted(open_lots, key=lambda lot: lot.timestamp)

        for lot in sorted_lots:
            if remaining_to_sell <= 1e-9:
                new_open_lots.append(lot)
                continue

            if lot.shares <= remaining_to_sell + 1e-9:
                # Fully exhaust this lot
                matched_shares = lot.shares
                remaining_to_sell -= matched_shares
                pnl = (sell_price - lot.cost_per_share) * matched_shares
                holding_days = (sell_time - lot.timestamp).total_seconds() / 86400.0

                record = RealizedGainLossRecord(
                    close_id=f"REL_{lot.lot_id}_{sell_time.strftime('%Y%m%d%H%M%S')}",
                    lot_id=lot.lot_id,
                    ticker=lot.ticker,
                    open_timestamp=lot.timestamp,
                    close_timestamp=sell_time,
                    shares=matched_shares,
                    cost_basis_per_share=lot.cost_per_share,
                    sell_price_per_share=sell_price,
                    currency=lot.currency,
                    realized_pnl=pnl,
                    holding_period_days=holding_days,
                )
                realized_records.append(record)
            else:
                # Partially exhaust this lot
                matched_shares = remaining_to_sell
                leftover_shares = lot.shares - matched_shares
                remaining_to_sell = 0.0

                pnl = (sell_price - lot.cost_per_share) * matched_shares
                holding_days = (sell_time - lot.timestamp).total_seconds() / 86400.0

                record = RealizedGainLossRecord(
                    close_id=f"PART_{lot.lot_id}_{sell_time.strftime('%Y%m%d%H%M%S')}",
                    lot_id=lot.lot_id,
                    ticker=lot.ticker,
                    open_timestamp=lot.timestamp,
                    close_timestamp=sell_time,
                    shares=matched_shares,
                    cost_basis_per_share=lot.cost_per_share,
                    sell_price_per_share=sell_price,
                    currency=lot.currency,
                    realized_pnl=pnl,
                    holding_period_days=holding_days,
                )
                realized_records.append(record)

                # Keep remainder
                new_open_lots.append(
                    TaxLot(
                        lot_id=lot.lot_id,
                        ticker=lot.ticker,
                        timestamp=lot.timestamp,
                        shares=leftover_shares,
                        cost_per_share=lot.cost_per_share,
                        currency=lot.currency,
                        asset_class=lot.asset_class,
                    )
                )

        if remaining_to_sell > 1e-9:
            avail = sum(l.shares for l in open_lots)
            raise NegativeTaxLotInventoryError(
                ticker=open_lots[0].ticker if open_lots else "UNKNOWN",
                requested_shares=sell_shares,
                available_shares=avail,
            )

        return new_open_lots, realized_records


class LIFOTaxLotStrategy(TaxLotAccountingStrategy):
    """Last-In, First-Out (LIFO) tax-lot relief methodology."""

    def match_lots(
        self,
        open_lots: List[TaxLot],
        sell_shares: float,
        sell_price: float,
        sell_time: pd.Timestamp,
    ) -> Tuple[List[TaxLot], List[RealizedGainLossRecord]]:
        remaining_to_sell = sell_shares
        realized_records: List[RealizedGainLossRecord] = []
        new_open_lots: List[TaxLot] = []

        # Sort reverse chronologically (latest first)
        sorted_lots = sorted(open_lots, key=lambda lot: lot.timestamp, reverse=True)

        for lot in sorted_lots:
            if remaining_to_sell <= 1e-9:
                new_open_lots.append(lot)
                continue

            if lot.shares <= remaining_to_sell + 1e-9:
                matched_shares = lot.shares
                remaining_to_sell -= matched_shares
                pnl = (sell_price - lot.cost_per_share) * matched_shares
                holding_days = (sell_time - lot.timestamp).total_seconds() / 86400.0

                record = RealizedGainLossRecord(
                    close_id=f"REL_{lot.lot_id}_{sell_time.strftime('%Y%m%d%H%M%S')}",
                    lot_id=lot.lot_id,
                    ticker=lot.ticker,
                    open_timestamp=lot.timestamp,
                    close_timestamp=sell_time,
                    shares=matched_shares,
                    cost_basis_per_share=lot.cost_per_share,
                    sell_price_per_share=sell_price,
                    currency=lot.currency,
                    realized_pnl=pnl,
                    holding_period_days=holding_days,
                )
                realized_records.append(record)
            else:
                matched_shares = remaining_to_sell
                leftover_shares = lot.shares - matched_shares
                remaining_to_sell = 0.0

                pnl = (sell_price - lot.cost_per_share) * matched_shares
                holding_days = (sell_time - lot.timestamp).total_seconds() / 86400.0

                record = RealizedGainLossRecord(
                    close_id=f"PART_{lot.lot_id}_{sell_time.strftime('%Y%m%d%H%M%S')}",
                    lot_id=lot.lot_id,
                    ticker=lot.ticker,
                    open_timestamp=lot.timestamp,
                    close_timestamp=sell_time,
                    shares=matched_shares,
                    cost_basis_per_share=lot.cost_per_share,
                    sell_price_per_share=sell_price,
                    currency=lot.currency,
                    realized_pnl=pnl,
                    holding_period_days=holding_days,
                )
                realized_records.append(record)

                new_open_lots.append(
                    TaxLot(
                        lot_id=lot.lot_id,
                        ticker=lot.ticker,
                        timestamp=lot.timestamp,
                        shares=leftover_shares,
                        cost_per_share=lot.cost_per_share,
                        currency=lot.currency,
                        asset_class=lot.asset_class,
                    )
                )

        if remaining_to_sell > 1e-9:
            avail = sum(l.shares for l in open_lots)
            raise NegativeTaxLotInventoryError(
                ticker=open_lots[0].ticker if open_lots else "UNKNOWN",
                requested_shares=sell_shares,
                available_shares=avail,
            )

        # Restore original chronological order
        new_open_lots.sort(key=lambda l: l.timestamp)
        return new_open_lots, realized_records


class TaxLotStrategyFactory:
    """Factory creating tax-lot accounting strategies by method name."""
    _STRATEGIES: Dict[str, type[TaxLotAccountingStrategy]] = {
        "FIFO": FIFOTaxLotStrategy,
        "LIFO": LIFOTaxLotStrategy,
    }

    @classmethod
    def create(cls, method: str) -> TaxLotAccountingStrategy:
        key = method.strip().upper()
        if key not in cls._STRATEGIES:
            raise ValueError(f"Unsupported tax-lot strategy '{method}'. Choose from {list(cls._STRATEGIES)}.")
        return cls._STRATEGIES[key]()


# ============================================================================
# 3. CUSTOM CONTAINER: TAX-LOT LEDGER (Sequence Protocol)
# ============================================================================

class TaxLotLedger:
    """
    Custom collection class implementing Python's sequence/container protocol.
    Supports index lookups (__getitem__), iteration (__iter__), and length (__len__).
    """
    __slots__ = ("_lots", "_strategy", "_closed_records")

    def __init__(self, strategy: Optional[TaxLotAccountingStrategy] = None):
        self._lots: Dict[str, List[TaxLot]] = {}
        self._strategy: TaxLotAccountingStrategy = strategy or FIFOTaxLotStrategy()
        self._closed_records: List[RealizedGainLossRecord] = []

    def set_strategy(self, strategy: TaxLotAccountingStrategy) -> None:
        self._strategy = strategy

    def add_lot(self, lot: TaxLot) -> None:
        if lot.ticker not in self._lots:
            self._lots[lot.ticker] = []
        self._lots[lot.ticker].append(lot)

    def execute_sell(
        self,
        ticker: str,
        shares: float,
        price: float,
        timestamp: pd.Timestamp,
    ) -> List[RealizedGainLossRecord]:
        if ticker not in self._lots or not self._lots[ticker]:
            raise NegativeTaxLotInventoryError(ticker, shares, 0.0)

        remaining_lots, records = self._strategy.match_lots(
            self._lots[ticker], shares, price, timestamp
        )
        self._lots[ticker] = remaining_lots
        self._closed_records.extend(records)
        return records

    def get_ticker_inventory(self, ticker: str) -> float:
        return sum(lot.shares for lot in self._lots.get(ticker, []))

    @property
    def closed_records(self) -> List[RealizedGainLossRecord]:
        return list(self._closed_records)

    # Sequence protocol implementation
    def __getitem__(self, index: int | slice) -> TaxLot | List[TaxLot]:
        all_lots = [lot for lots in self._lots.values() for lot in lots]
        return all_lots[index]

    def __iter__(self) -> Iterator[TaxLot]:
        for lots in self._lots.values():
            for lot in lots:
                yield lot

    def __len__(self) -> int:
        return sum(len(lots) for lots in self._lots.values())

    def __repr__(self) -> str:
        tickers = list(self._lots.keys())
        total_open = len(self)
        return (
            f"<TaxLotLedger strategy={self._strategy.__class__.__name__} "
            f"open_lots={total_open} tickers={tickers}>"
        )


# ============================================================================
# 4. EXCEPTION-SAFE CONTEXT MANAGER: FX FEED LOADER
# ============================================================================

class SafeFXFeedLoader:
    """
    Context manager providing exception-safe loading and validation of multi-currency FX feeds.
    Ensures file descriptors are cleanly flushed and closed, and parses both JSON and CSV feeds.
    """
    def __init__(self, file_path: str | Path, base_currency: str = "USD"):
        self.file_path = Path(file_path)
        self.base_currency = base_currency
        self._file_handle: Optional[Any] = None
        self.rates: Dict[Tuple[str, str], float] = {}

    def __enter__(self) -> "SafeFXFeedLoader":
        if not self.file_path.exists():
            raise FileNotFoundError(f"FX Feed file not found: {self.file_path}")

        self._file_handle = open(self.file_path, "r", encoding="utf-8")
        if self.file_path.suffix.lower() == ".json":
            raw_data = json.load(self._file_handle)
            for item in raw_data:
                pair = (item["base"], item["quote"])
                self.rates[pair] = float(item["rate"])
        elif self.file_path.suffix.lower() in [".csv", ".tsv"]:
            reader = csv.DictReader(self._file_handle)
            for row in reader:
                pair = (row["base"], row["quote"])
                self.rates[pair] = float(row["rate"])
        else:
            raise ValueError(f"Unsupported FX feed format: {self.file_path.suffix}")

        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self._file_handle is not None and not self._file_handle.closed:
            self._file_handle.close()
        return False  # Propagate exceptions

    def get_rate(self, from_currency: str, to_currency: str) -> float:
        if from_currency == to_currency:
            return 1.0
        if (from_currency, to_currency) in self.rates:
            return self.rates[(from_currency, to_currency)]
        if (to_currency, from_currency) in self.rates:
            return 1.0 / self.rates[(to_currency, from_currency)]
        raise CurrencyMismatchError(
            expected=to_currency,
            actual=from_currency,
            message=f"No direct or inverted FX conversion rate found for {from_currency}->{to_currency}."
        )


# ============================================================================
# 5. DECLARATIVE PANDAS METHOD CHAINING PIPELINE
# ============================================================================

def align_fx_rates_asof(trades_df: pd.DataFrame, fx_df: pd.DataFrame) -> pd.DataFrame:
    """
    Subroutine: Sorts and aligns high-frequency trade executions with asynchronous FX quotes
    using merge_asof backwards matching.
    """
    # Ensure datetime timestamps and sort order required by merge_asof
    t_sorted = trades_df.copy()
    f_sorted = fx_df.copy()
    t_sorted["timestamp"] = pd.to_datetime(t_sorted["timestamp"])
    f_sorted["timestamp"] = pd.to_datetime(f_sorted["timestamp"])

    t_sorted = t_sorted.sort_values("timestamp")
    f_sorted = f_sorted.sort_values("timestamp")

    # Align each trade with the most recent FX rate on or before that trade
    merged = pd.merge_asof(
        t_sorted,
        f_sorted[["timestamp", "currency", "fx_rate_to_usd"]],
        on="timestamp",
        by="currency",
        direction="backward",
    )
    # Default USD to 1.0
    merged["fx_rate_to_usd"] = merged["fx_rate_to_usd"].fillna(1.0)
    return merged


def compute_multicurrency_pnl_pipeline(
    trades_df: pd.DataFrame,
    fx_df: pd.DataFrame,
    base_currency: str = "USD",
) -> pd.DataFrame:
    """
    Declarative Pandas method-chained data wrangling pipeline.
    Chains .pipe(), .assign(), .merge_asof(), .groupby(), and .unstack() to aggregate
    multi-currency portfolio valuations and P&L attribution into base currency.
    """
    result = (
        trades_df
        .pipe(align_fx_rates_asof, fx_df=fx_df)
        .assign(
            # Calculate values in local currency
            local_trade_value=lambda df: df["shares"] * df["price"],
            # Translate into base currency (USD) via synchronized FX rate
            base_trade_value=lambda df: df["local_trade_value"] * df["fx_rate_to_usd"],
            trade_cost_usd=lambda df: df["shares"] * df["cost_basis"] * df["fx_rate_to_usd"],
            # Daily date bucket for cohort attribution
            trade_date=lambda df: pd.to_datetime(df["timestamp"]).dt.date,
            # Net local realized gain/loss
            local_realized_pnl=lambda df: np.where(
                df["action"] == "SELL",
                (df["price"] - df["cost_basis"]) * df["shares"],
                0.0
            ),
            # Base currency realized gain/loss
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
                0.0
            )
        )
        .sort_index()
    )
    return result


def reshape_currency_pnl_matrix(pnl_summary: pd.DataFrame) -> pd.DataFrame:
    """
    Reshapes the MultiIndex daily P&L attribution table into a currency-column matrix
    via .groupby() + .unstack(), demonstrating Pandas reshaping.
    """
    return (
        pnl_summary
        .groupby(level=["trade_date", "currency"])["net_base_realized_pnl"]
        .sum()
        .unstack(level="currency", fill_value=0.0)
        .sort_index()
    )
