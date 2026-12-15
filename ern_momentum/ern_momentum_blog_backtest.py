"""Momentum allocation backtest mirroring the Early Retirement Now blog design.

Key assumptions pulled from the post:
* Monthly data only and no shorting.
* Three horizons (8/9/10 months), two signal formulas (rolling-average cross vs.
  N-month return), two index variants (raw vs. excess over cash) → 12 signals
  per asset. Equity uses a 2-month front average in the rolling-average signal.
* Base weights 70/20/10 (Equity/Bonds/Gold). Unused Gold weight flows to Equity,
  unused Equity flows to Bonds, and remaining weight lands in Cash.
* Annual expense ratios: 0.03% Equity, 0.15% Bonds, 0.09% Gold, 0.09% Cash
  (the blog's example funds: IVV/VOO, IEF, IAUM, SGOV). ETF proxy prices already
  have the proxy fund's own fee taken out, so it is added back before these are
  charged; each asset pays the blog's ratio exactly once.
  Transaction cost drag: 0.03% per side on traded weight.

This script downloads the longest available proxies from Yahoo Finance and
prints headline performance metrics. The historical coverage will be limited by
the available ETF/index history (typically early-2000s start because of IEF)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import leveragespace as ls
import numpy as np
import pandas as pd
import yfinance as yf
from datetime import datetime
from pandas.tseries.holiday import AbstractHolidayCalendar, GoodFriday, USMemorialDay
from pandas.tseries.offsets import CustomBusinessDay


START_DATE = "1900-01-01"
END_DATE = datetime.today().strftime("%Y-%m-%d")
HORIZONS = [8, 9, 10]
BASE_WEIGHTS = {"EQUITY": 0.70, "BONDS": 0.20, "GOLD": 0.10}
EXPENSE_RATIOS = {"EQUITY": 0.0003, "BONDS": 0.0015, "GOLD": 0.0009, "CASH": 0.0009}
# Annual fees already inside the Yahoo prices of the fund proxies (current published
# expense ratios). They are added back so each asset pays EXPENSE_RATIOS exactly once.
# Index, futures and yield proxies (^SP500TR, ^GSPC, GC=F, ^IRX) carry no fund fee.
PROXY_FUND_FEES = {
    "SPY": 0.000945,
    "IEF": 0.0015,
    "GOVT": 0.0005,
    "TLT": 0.0015,
    "GLD": 0.0040,
    "IAU": 0.0025,
    "BIL": 0.001356,
    "SHV": 0.0015,
}
TRANSACTION_COST = 0.0003  # 0.03% per side on traded weight
VOL_TARGET = 0.889 / 2 # 0.595 / 2 
VOL_WINDOW_DAYS = 32.33  # Carver's optimal volatility forecasting window for daily data
VOL_MAX_LEVERAGE = 11.2
VOL_FLOOR = 0.25  # lowest vol forecast, as a share of the median forecast so far
# The goal for leveragespace's GoalPolicy: reach GOAL_WEALTH from WEALTH_NOW by GOAL_DEADLINE.
GOAL_WEALTH = 1_000_000  # 500_000 + (25_000 * 6)
WEALTH_NOW = 550_000
GOAL_DEADLINE = "2027-12-31"
GOAL_MONTHS = ls.months_until(GOAL_DEADLINE)  # whole months left, counted from the day it runs
MONTHLY_SAVINGS = 15_000  # paid in at the end of every month
GOAL_MAX_LEVERAGE = VOL_MAX_LEVERAGE  # held for a whole month, unlike the overlay's daily leverage
OUTPUT_DIR = Path(__file__).resolve().parent / "plots"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Prefer total-return style tickers where possible; fall back to ETFs.
ASSET_CONFIG: Dict[str, Dict[str, Iterable[str]]] = {
    "EQUITY": {"tickers": ["^SP500TR", "^GSPC", "SPY"]},
    "BONDS": {"tickers": ["IEF", "GOVT", "TLT"]},
    "GOLD": {"tickers": ["GLD", "IAU", "GC=F"]},
}

CASH_PROXIES: List[Tuple[str, str]] = [
    ("BIL", "price"),  # 1-3m T-Bills
    ("SHV", "price"),  # short Treasuries
    ("^IRX", "yield"),  # 13-week T-Bill yield (annualized percent)
]

# First-choice ticker per asset; the fee helpers assume these when no proxies are passed.
DEFAULT_PROXIES: Dict[str, str] = {
    **{asset: next(iter(config["tickers"])) for asset, config in ASSET_CONFIG.items()},
    "CASH": CASH_PROXIES[0][0],
}


@dataclass
class BacktestResult:
    name: str
    returns: pd.Series
    wealth: pd.Series
    weights: pd.DataFrame
    metrics: Dict[str, float]
    extras: Dict[str, object]

def instrument_diversification_multiplier(num_instruments: int) -> float:
    """Instrument diversification multiplier (Table 16) for a diversified basket.

    Not intended for highly concentrated sets (e.g., many similar equity futures).
    """
    if num_instruments <= 0:
        raise ValueError("Number of instruments must be positive.")

    fixed_points = {
        1: 1.00,
        2: 1.20,
        3: 1.48,
        4: 1.56,
        5: 1.70,
        6: 1.90,
        7: 2.10,
    }
    if num_instruments in fixed_points:
        return fixed_points[num_instruments]
    if 8 <= num_instruments <= 14:
        return 2.20
    if 15 <= num_instruments <= 24:
        return 2.30
    if 25 <= num_instruments <= 29:
        return 2.40
    return 2.50

def download_single_ticker(
    ticker: str, start: str, end: str, auto_adjust: bool = True
) -> pd.Series:
    data = yf.download(
        ticker,
        start=start,
        end=end,
        auto_adjust=auto_adjust,
        progress=False,
        threads=False,
    )
    if data.empty:
        return pd.Series(dtype=float, name=ticker)
    if isinstance(data.columns, pd.MultiIndex):
        try:
            data = data.xs(ticker, axis=1, level=-1)
        except KeyError:
            data = data.droplevel(0, axis=1)

    preferred = ["Adj Close", "Close", "close", "adjclose"]
    column = next((col for col in preferred if col in data.columns), None)
    if column is None:
        numeric_cols = data.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) == 0:
            return pd.Series(dtype=float, name=ticker)
        column = numeric_cols[0]

    series = data[column].astype(float).dropna()
    if isinstance(series, pd.DataFrame):
        series = series.squeeze("columns")
    series.name = ticker
    return series


def fetch_price_series(asset: str, config: Dict[str, Iterable[str]]) -> Tuple[pd.Series, str]:
    for ticker in config["tickers"]:
        series = download_single_ticker(ticker, START_DATE, END_DATE, auto_adjust=True)
        if series.empty:
            continue
        series = series.dropna()
        if series.empty:
            continue
        series.name = asset
        return series, ticker
    raise ValueError(f"Could not download data for {asset}")


def fetch_cash_returns() -> Tuple[pd.Series, str]:
    for ticker, kind in CASH_PROXIES:
        auto_adjust = kind == "price"
        series = download_single_ticker(ticker, START_DATE, END_DATE, auto_adjust=auto_adjust)
        if series.empty:
            continue
        series = series.dropna()
        if series.empty:
            continue
        if kind == "price":
            returns = series.pct_change().dropna()
        else:
            # Convert annualized percent yield to forward-looking daily return.
            returns = ((1.0 + series / 100.0) ** (1.0 / 252.0)) - 1.0
            returns = returns.dropna()
        if returns.empty:
            continue
        returns.name = "CASH"
        return returns, ticker
    raise ValueError("Unable to build cash return series.")


def daily_to_monthly_returns(returns: pd.Series) -> pd.Series:
    if returns.empty:
        return returns
    monthly = (1.0 + returns).resample("ME").prod() - 1.0
    return monthly.dropna()


def normalize_price(series: pd.Series) -> pd.Series:
    clean = series.dropna()
    if clean.empty:
        return series
    first = clean.iloc[0]
    if first == 0:
        return series
    return series / first


def momentum_vs_average(
    index_series: pd.Series, horizon: int, use_two_month_avg: bool
) -> pd.Series:
    rolling = index_series.rolling(window=horizon, min_periods=horizon).mean()
    if use_two_month_avg:
        front = (index_series + index_series.shift(1)) / 2.0
    else:
        front = index_series
    return front - rolling


def momentum_n_month_change(index_series: pd.Series, horizon: int) -> pd.Series:
    return index_series - index_series.shift(horizon)


def compute_asset_signal(
    price_index: pd.Series,
    cash_index: pd.Series,
    use_two_month_avg: bool,
) -> pd.Series:
    normalized, cash_index = normalize_price(price_index).align(cash_index, join="inner")
    excess_index = normalized / cash_index
    signal_frames: List[pd.Series] = []
    for index_variant in (normalized, excess_index):
        for horizon in HORIZONS:
            ma_signal = momentum_vs_average(index_variant, horizon, use_two_month_avg)
            n_signal = momentum_n_month_change(index_variant, horizon)
            signal_frames.append((ma_signal > 0).astype(float))
            signal_frames.append((n_signal > 0).astype(float))
    combined = pd.concat(signal_frames, axis=1)
    return combined.mean(axis=1, skipna=True)


def build_momentum_scores(
    price_levels: pd.DataFrame, cash_returns: pd.Series
) -> pd.DataFrame:
    cash_index = (1.0 + cash_returns).cumprod()
    cash_index = cash_index / cash_index.iloc[0]
    scores: Dict[str, pd.Series] = {}
    for asset in price_levels.columns:
        use_two_month_avg = asset == "EQUITY"
        scores[asset] = compute_asset_signal(
            price_index=price_levels[asset],
            cash_index=cash_index,
            use_two_month_avg=use_two_month_avg,
        )
    return pd.DataFrame(scores)


def sequential_allocation(momentum_row: pd.Series) -> pd.Series:
    gold_signal = float(np.clip(momentum_row.get("GOLD", 0.0), 0.0, 1.0))
    equity_signal = float(np.clip(momentum_row.get("EQUITY", 0.0), 0.0, 1.0))
    bond_signal = float(np.clip(momentum_row.get("BONDS", 0.0), 0.0, 1.0))

    gold_weight = BASE_WEIGHTS["GOLD"] * gold_signal
    leftover_gold = BASE_WEIGHTS["GOLD"] - gold_weight

    equity_base = BASE_WEIGHTS["EQUITY"] + leftover_gold
    equity_weight = equity_base * equity_signal
    leftover_equity = equity_base - equity_weight

    bond_base = BASE_WEIGHTS["BONDS"] + leftover_equity
    bond_weight = bond_base * bond_signal
    cash_weight = bond_base - bond_weight

    return pd.Series(
        {
            "EQUITY": equity_weight,
            "BONDS": bond_weight,
            "GOLD": gold_weight,
            "CASH": cash_weight,
        }
    )


def allocate_weights(momentum_scores: pd.DataFrame) -> pd.DataFrame:
    records = {date: sequential_allocation(row) for date, row in momentum_scores.iterrows()}
    weights = pd.DataFrame.from_dict(records, orient="index")
    return weights


def net_expense_ratios(proxies: Dict[str, str] | None = None) -> Dict[str, float]:
    """Annual fee to subtract per asset: the blog's ratio minus the proxy's own fund fee.

    `proxies` maps each asset to the ticker that was loaded (see load_market_data) and
    defaults to the first-choice tickers. A negative value means the proxy fund charges
    more than the blog assumes (e.g. GLD 0.40% vs. 0.09% for gold), so returns go up.
    """
    proxies = DEFAULT_PROXIES if proxies is None else proxies
    return {
        asset: ratio - PROXY_FUND_FEES.get(proxies.get(asset, ""), 0.0)
        for asset, ratio in EXPENSE_RATIOS.items()
    }


def apply_expense_drag(
    asset_returns: pd.DataFrame,
    cash_returns: pd.Series,
    proxies: Dict[str, str] | None = None,
) -> Tuple[pd.DataFrame, pd.Series]:
    ratios = net_expense_ratios(proxies)
    adjusted = asset_returns.copy()
    for asset, ratio in ratios.items():
        if asset == "CASH":
            continue
        if asset in adjusted:
            adjusted[asset] = adjusted[asset] - ratio / 12.0
    cash_net = cash_returns - ratios["CASH"] / 12.0
    cash_net.name = "CASH"
    return adjusted, cash_net


def apply_expense_drag_daily(
    asset_returns: pd.DataFrame,
    cash_returns: pd.Series,
    proxies: Dict[str, str] | None = None,
) -> Tuple[pd.DataFrame, pd.Series]:
    ratios = net_expense_ratios(proxies)
    adjusted = asset_returns.copy()
    for asset, ratio in ratios.items():
        if asset == "CASH":
            continue
        if asset in adjusted:
            adjusted[asset] = adjusted[asset] - ratio / 252.0
    cash_net = cash_returns - ratios["CASH"] / 252.0
    cash_net.name = "CASH"
    return adjusted, cash_net


def apply_transaction_costs(weights: pd.DataFrame) -> pd.Series:
    weight_changes = weights[["EQUITY", "BONDS", "GOLD"]].diff().abs()
    turnover = weight_changes.sum(axis=1).fillna(0.0)
    t_cost = TRANSACTION_COST * turnover
    t_cost.name = "transaction_cost"
    return t_cost


def compute_portfolio_returns(
    weights: pd.DataFrame, asset_returns: pd.DataFrame, cash_returns: pd.Series
) -> pd.Series:
    asset_cols = ["EQUITY", "BONDS", "GOLD"]
    gross = (weights[asset_cols] * asset_returns[asset_cols]).sum(axis=1)
    gross = gross + weights["CASH"] * cash_returns
    t_cost = apply_transaction_costs(weights)
    net = gross - t_cost
    net.name = "strategy"
    return net


def build_daily_strategy_returns(
    monthly_weights: pd.DataFrame,
    daily_asset_returns: pd.DataFrame,
    daily_cash_returns: pd.Series,
) -> pd.Series:
    if monthly_weights.empty or daily_asset_returns.empty:
        return pd.Series(dtype=float)
    # Shift month-end weights to the first business day of the SAME month before forward-fill
    shifted = monthly_weights.copy()
    shifted.index = (
        shifted.index.to_period("M").to_timestamp(how="start") + pd.offsets.BMonthBegin(0)
    )
    weights_calendar = shifted.resample("D").ffill()
    # Align to the daily return calendar so the final month forward-fills through month-end.
    weights_daily = weights_calendar.reindex(daily_asset_returns.index, method="ffill")
    weights_daily = weights_daily.dropna(how="all")
    daily_asset_returns = daily_asset_returns.loc[weights_daily.index]
    daily_cash_returns = daily_cash_returns.reindex(weights_daily.index).fillna(0.0)
    asset_cols = ["EQUITY", "BONDS", "GOLD"]
    strategy = (weights_daily[asset_cols] * daily_asset_returns[asset_cols]).sum(axis=1)
    strategy = strategy + weights_daily["CASH"] * daily_cash_returns
    strategy.name = "strategy_daily"
    return strategy


def to_wealth(returns: pd.Series) -> pd.Series:
    wealth = (1.0 + returns).cumprod()
    wealth.name = "wealth"
    return wealth


def max_drawdown(wealth: pd.Series) -> float:
    running_max = wealth.cummax()
    drawdowns = wealth / running_max - 1.0
    return float(drawdowns.min()) if not drawdowns.empty else float("nan")


class MonthEndHolidays(AbstractHolidayCalendar):
    """US market holidays that can fall on the last weekday of a month."""

    rules = [GoodFriday, USMemorialDay]


def drop_incomplete_last_month(
    monthly: pd.DataFrame | pd.Series, last_day: pd.Timestamp
) -> pd.DataFrame | pd.Series:
    """Remove the row of the month of `last_day`, the last day with data, if it is unfinished.

    The month is finished when the next trading day is in another month. The labels of `monthly`
    cannot tell: resample("ME") labels an unfinished month with its month end too.
    """
    month = last_day.to_period("M")
    next_trading_day = last_day + CustomBusinessDay(calendar=MonthEndHolidays())
    if next_trading_day.to_period("M") != month:
        return monthly
    return monthly[monthly.index.to_period("M") != month]


def compute_metrics(
    portfolio_returns: pd.Series, cash_returns: pd.Series
) -> Dict[str, float]:
    if portfolio_returns.empty:
        nan = float("nan")
        return {
            "CAGR": nan,
            "Volatility": nan,
            "Sharpe": nan,
            "Max Drawdown": nan,
            "Calmar": nan,
            "Terminal Wealth": nan,
        }
    wealth = to_wealth(portfolio_returns)
    num_years = len(portfolio_returns) / 12.0
    cagr = wealth.iloc[-1] ** (1.0 / num_years) - 1.0 if num_years > 0 else float("nan")
    vol = portfolio_returns.std() * math.sqrt(12)
    excess = (portfolio_returns - cash_returns).mean() * 12.0
    sharpe = excess / vol if vol > 0 else float("nan")
    mdd = max_drawdown(wealth)
    calmar = cagr / abs(mdd) if mdd < 0 else float("nan")
    return {
        "CAGR": cagr,
        "Volatility": vol,
        "Sharpe": sharpe,
        "Max Drawdown": mdd,
        "Calmar": calmar,
        "Terminal Wealth": wealth.iloc[-1],
    }


def load_market_data() -> Tuple[pd.DataFrame, pd.Series, Dict[str, str]]:
    daily_prices: Dict[str, pd.Series] = {}
    proxies: Dict[str, str] = {}
    for asset, config in ASSET_CONFIG.items():
        series, ticker = fetch_price_series(asset, config)
        daily_prices[asset] = series
        proxies[asset] = ticker
    prices = pd.concat(daily_prices.values(), axis=1)
    prices.columns = list(daily_prices.keys())
    prices = prices.sort_index().dropna(how="any")

    cash_returns, cash_ticker = fetch_cash_returns()
    proxies["CASH"] = cash_ticker
    common_index = prices.index.intersection(cash_returns.index)
    prices = prices.loc[common_index]
    cash_returns = cash_returns.loc[common_index]
    return prices, cash_returns, proxies


def realized_vol(series: pd.Series, window: int) -> pd.Series:
    #return series.rolling(window=window).std() * math.sqrt(252)
    # λ = 0.06 → span ≈ 32.33 (Carver's optimal for volatility forecasting)
     # Optimal λ = 0.06 for volatility forecasting (Carver 2017)
    # span = 2/λ - 1 ≈ 32.33
    vol = series.ewm(span=window, adjust=False, min_periods=window).std(bias=False) * math.sqrt(252)
    # After months in cash the forecast falls to almost zero, and the first normal day back in the
    # market looks like a huge loss. The median uses only past data, so there is no look-ahead.
    return vol.clip(lower=vol.expanding().median() * VOL_FLOOR)

def apply_vol_target_overlay(
    base_returns: pd.Series,
    target_vol: float,
    window: int,
    rf_returns: pd.Series,
    max_leverage: float,
) -> Tuple[pd.Series, pd.Series]:
    if base_returns.empty:
        empty = pd.Series(dtype=float)
        return empty, empty
    rf_aligned = rf_returns.reindex(base_returns.index).fillna(0.0)
    realized = realized_vol(base_returns, window).shift(1)
    scaling = target_vol / realized
    scaling = scaling.replace([np.inf, -np.inf], np.nan)
    scaling = scaling.clip(lower=0.0, upper=max_leverage)
    scaling = scaling.fillna(1.0)
    overlay = scaling * base_returns + (1.0 - scaling) * rf_aligned # (1.0 - scaling) * rf_aligned: This represents the portion of your portfolio allocated to cash (risk-free asset).
    overlay.name = "vol_target_daily"
    return overlay, scaling


def run_backtest() -> BacktestResult:
    daily_prices, daily_cash_returns, proxies = load_market_data()

    monthly_prices = daily_prices.resample("ME").last().dropna(how="any")
    monthly_cash_returns = daily_to_monthly_returns(daily_cash_returns)
    # The in-progress month stays in: its weights, set by last month's signals, drive the daily
    # returns. Only the monthly metrics leave it out.
    last_day = daily_prices.index[-1]
    common_months = monthly_prices.index.intersection(monthly_cash_returns.index)
    monthly_prices = monthly_prices.loc[common_months]
    monthly_cash_returns = monthly_cash_returns.loc[common_months]

    asset_returns = monthly_prices.pct_change().dropna()
    cash_returns = monthly_cash_returns.loc[asset_returns.index]

    momentum_scores = build_momentum_scores(monthly_prices, monthly_cash_returns)
    momentum_scores = momentum_scores.loc[asset_returns.index].dropna()

    weights = allocate_weights(momentum_scores)
    # Apply a one-month lag: month-end signals set next month's weights.
    weights = weights.shift(1).dropna()
    idm_series = compute_idm_series(daily_prices, weights, corr_window=120)

    asset_returns = asset_returns.loc[weights.index]
    cash_returns = cash_returns.loc[weights.index]

    asset_returns, cash_returns = apply_expense_drag(asset_returns, cash_returns, proxies)

    portfolio_returns = compute_portfolio_returns(weights, asset_returns, cash_returns)
    complete_returns = drop_incomplete_last_month(portfolio_returns, last_day)
    metrics = compute_metrics(complete_returns, cash_returns.loc[complete_returns.index])

    daily_asset_returns = daily_prices.pct_change().dropna()
    daily_asset_returns = daily_asset_returns.loc[
        daily_asset_returns.index.intersection(daily_cash_returns.index)
    ]
    daily_cash_returns = daily_cash_returns.loc[daily_asset_returns.index]

    valid_periods = weights.index.to_period("M")
    daily_periods = daily_asset_returns.index.to_period("M")
    mask = daily_periods.isin(valid_periods)
    daily_asset_returns = daily_asset_returns.loc[mask]
    daily_cash_returns = daily_cash_returns.loc[daily_asset_returns.index]

    daily_asset_returns, daily_cash_net = apply_expense_drag_daily(
        daily_asset_returns, daily_cash_returns, proxies
    )
    daily_strategy_returns = build_daily_strategy_returns(
        weights,
        daily_asset_returns,
        daily_cash_net,
    )
    vt_daily, vt_scaling = apply_vol_target_overlay(
        daily_strategy_returns,
        target_vol=VOL_TARGET,
        window=VOL_WINDOW_DAYS,
        rf_returns=daily_cash_net,
        max_leverage=VOL_MAX_LEVERAGE,
    )
    print(vt_scaling)
    vt_monthly = daily_to_monthly_returns(vt_daily)
    vt_monthly = vt_monthly.loc[cash_returns.index.intersection(vt_monthly.index)]
    vt_complete = drop_incomplete_last_month(vt_monthly, last_day)
    vt_metrics = compute_metrics(vt_complete, cash_returns.loc[vt_complete.index])

    return BacktestResult(
        name="ERN Momentum Allocation",
        returns=portfolio_returns,
        wealth=to_wealth(portfolio_returns),
        weights=weights,
        metrics=metrics,
        extras={
            "proxies": proxies,
            "momentum_scores": momentum_scores,
            "idm": idm_series,
            "coverage": (
                complete_returns.index.min().date(),
                complete_returns.index.max().date(),
            ),
            "vol_target": {
                "daily_returns": vt_daily,
                "monthly_returns": vt_monthly,
                "scaling": vt_scaling,
                "metrics": vt_metrics,
            },
            "daily_strategy_returns": daily_strategy_returns,
            "daily_cash_returns": daily_cash_net,
        },
    )


def format_metrics(metrics: Dict[str, float]) -> str:
    lines = []
    for key, value in metrics.items():
        if math.isnan(value):
            display = "nan"
        elif key in {"CAGR", "Volatility", "Sharpe", "Calmar"}:
            display = f"{value:.3f}"
        elif key == "Max Drawdown":
            display = f"{value:.3f}"
        else:
            display = f"{value:.2f}"
        lines.append(f"{key:>15}: {display}")
    return "\n".join(lines)


def plot_strategy(result: BacktestResult, outfile: Path | None = None) -> Path | None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping plot.")
        return None

    outfile = OUTPUT_DIR / "ern_momentum_strategy.png" if outfile is None else outfile

    base_wealth = result.wealth
    vt_info = result.extras.get("vol_target", {})
    vt_monthly = vt_info.get("monthly_returns") if isinstance(vt_info, dict) else None
    vt_wealth = None
    if vt_monthly is not None and not vt_monthly.empty:
        vt_wealth = (1.0 + vt_monthly).cumprod()
        common = vt_wealth.index.intersection(base_wealth.index)
        vt_wealth = vt_wealth.loc[common]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(base_wealth.index, base_wealth.values, label="Momentum strategy", linewidth=1.5)
    if vt_wealth is not None and not vt_wealth.empty:
        ax.plot(
            vt_wealth.index,
            vt_wealth.values,
            label=f"Vol-target {VOL_TARGET:.1%}",
            linestyle="--",
            linewidth=1.2,
        )
    ax.set_title("ERN Momentum Strategy Cumulative Wealth")
    ax.set_xlabel("Date")
    ax.set_ylabel("Cumulative wealth (log scale)")
    ax.set_yscale("log")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    fig.savefig(outfile, dpi=150)
    plt.close(fig)
    return outfile


def plot_allocations(result: BacktestResult, outfile: Path | None = None) -> Path | None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping allocation plot.")
        return None

    outfile = OUTPUT_DIR / "ern_momentum_allocations.png" if outfile is None else outfile

    weights = result.weights.copy()
    if weights.empty:
        print("No weights available; skipping allocation plot.")
        return None
    weights = weights[["EQUITY", "BONDS", "GOLD", "CASH"]]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.stackplot(weights.index, [weights[col] for col in weights.columns], labels=weights.columns)
    ax.set_title("Asset Allocation Over Time")
    ax.set_xlabel("Date")
    ax.set_ylabel("Portfolio weight")
    ax.set_ylim(0, 1)
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    fig.savefig(outfile, dpi=150)
    plt.close(fig)
    return outfile


def plot_drawdowns(result: BacktestResult, outfile: Path | None = None) -> Path | None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping drawdown plot.")
        return None

    outfile = OUTPUT_DIR / "ern_momentum_drawdowns.png" if outfile is None else outfile

    base_wealth = result.wealth
    base_dd = base_wealth / base_wealth.cummax() - 1.0

    vt_info = result.extras.get("vol_target", {})
    vt_monthly = vt_info.get("monthly_returns") if isinstance(vt_info, dict) else None
    vt_dd = None
    if vt_monthly is not None and not vt_monthly.empty:
        vt_wealth = (1.0 + vt_monthly).cumprod()
        vt_dd = vt_wealth / vt_wealth.cummax() - 1.0
        common = vt_dd.index.intersection(base_dd.index)
        vt_dd = vt_dd.loc[common]
        base_dd = base_dd.loc[common] if not base_dd.empty else base_dd

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(base_dd.index, base_dd.values, label="Momentum strategy", linewidth=1.5)
    if vt_dd is not None and not vt_dd.empty:
        ax.plot(vt_dd.index, vt_dd.values, label=f"Vol-target {VOL_TARGET:.1%}", linestyle="--", linewidth=1.2)
    ax.set_title("Drawdowns Over Time")
    ax.set_xlabel("Date")
    ax.set_ylabel("Drawdown")
    ax.set_ylim(-1, 0.05)
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    fig.savefig(outfile, dpi=150)
    plt.close(fig)
    return outfile


def plot_scaling(result: BacktestResult, outfile: Path | None = None) -> Path | None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping scaling plot.")
        return None

    outfile = OUTPUT_DIR / "ern_momentum_vol_target_scaling.png" if outfile is None else outfile
    vt_info = result.extras.get("vol_target", {})
    scaling = vt_info.get("scaling") if isinstance(vt_info, dict) else None
    if scaling is None or scaling.empty:
        print("No vol-target scaling available; skipping scaling plot.")
        return None
    scaling = scaling.dropna()
    if scaling.empty:
        print("Scaling series empty after dropna; skipping scaling plot.")
        return None

    fig, ax = plt.subplots(figsize=(10, 4))
    scaling.plot(ax=ax)
    ax.set_title(f"Vol-Target Scaling ({VOL_TARGET:.1%} target, EWMA span {VOL_WINDOW_DAYS:g} days)")
    ax.set_ylabel("Leverage")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(outfile, dpi=150)
    plt.close(fig)
    return outfile


def plot_idm(result: BacktestResult, outfile: Path | None = None) -> Path | None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping IDM plot.")
        return None

    outfile = OUTPUT_DIR / "ern_momentum_idm.png" if outfile is None else outfile
    idm = result.extras.get("idm")
    if not isinstance(idm, pd.Series) or idm.empty:
        print("No IDM series available; skipping IDM plot.")
        return None

    idm = idm.dropna()
    if idm.empty:
        print("IDM series empty after dropna; skipping IDM plot.")
        return None

    fig, ax = plt.subplots(figsize=(10, 4))
    idm.plot(ax=ax)
    ax.set_title("Instrument Diversification Multiplier")
    ax.set_ylabel("IDM")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(outfile, dpi=150)
    plt.close(fig)
    return outfile


def compute_idm_series(
    daily_prices: pd.DataFrame,
    monthly_weights: pd.DataFrame,
    corr_window: int = 30,
) -> pd.Series:
    assets = ["EQUITY", "BONDS", "GOLD"]

    rets = daily_prices[assets].pct_change().dropna()
    corr = rets.rolling(corr_window).corr()

    def calc_idm(dt, w):
        if dt not in corr.index.get_level_values(0):
            return np.nan

        H = corr.loc[dt].clip(lower=0).values
        if np.isnan(H).any():
            return np.nan

        w = np.asarray(w, dtype=float)
        if w.sum() <= 0:
            return np.nan

        w = w / w.sum()
        return 1.0 / np.sqrt(w @ H @ w)

    idm = []
    for dt, row in monthly_weights[assets].iterrows():
        # use the last available daily correlation estimate on or before the month-end weight date
        eligible_dates = corr.index.get_level_values(0)
        eligible_dates = eligible_dates[eligible_dates <= dt]
        if len(eligible_dates) == 0:
            idm.append(np.nan)
            continue
        corr_dt = eligible_dates.max()
        idm.append(calc_idm(corr_dt, row.values))

    return pd.Series(idm, index=monthly_weights.index, name="idm")

def adahedge_vol_targeting(daily_strategy_returns: pd.Series):
    """AdaHedge algorithm for combining N experts based on their returns."""
    rolling_vol = daily_strategy_returns.rolling(window=32).std() * math.sqrt(252)
    vol_targets = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 7.5, 10.0]

    # Initialize DataFrame with index from original returns
    returns_df = pd.DataFrame(index=daily_strategy_returns.index)

    for target in vol_targets:
        scaling = (target / rolling_vol).shift(1)  # Shift to avoid look-ahead bias
        scaled_returns = scaling * daily_strategy_returns
        returns_df[str(target)] = scaled_returns  # Add as column

    # Drop rows with NaN values (initial periods where rolling volatility isn't available)
    returns_df = returns_df.dropna()

    N = len(vol_targets)  # Number of experts
    T = len(returns_df)
    weights = [1.0] * N  # Initialize weights uniformly
    sum_squared_losses = 0.0
    probabilities = []
    algorithm_losses = []

    # Initial probabilities (uniform)
    prob = [1.0 / N] * N
    probabilities.append(prob.copy())

    # Iterate through the DataFrame using datetime index
    for t in range(T):
        current_row = returns_df.iloc[t]
        # Calculate losses (negative returns)
        #losses = [-r for r in current_row]
        # Use log-utility loss (penalizes both direction and variance)
        losses = [-math.log(max(1 + r, 1e-8)) for r in current_row]

        # Algorithm's own loss only
        L_t = sum(prob[i] * losses[i] for i in range(N))
        algorithm_losses.append(L_t)

        # Update sum of squared losses
        # for loss in losses:
        #     sum_squared_losses += loss ** 2
        # Accumulate only algo's squared loss
        sum_squared_losses += L_t ** 2 

        # Adaptive learning rate
        eta_t = math.log(N) / math.sqrt(sum_squared_losses) if sum_squared_losses > 0 else 0.0

        # Update weights
        for i in range(N):
            weights[i] *= math.exp(-eta_t * losses[i])

        # Normalize weights to get probabilities for next step
        total_weight = sum(weights)
        prob = [w / total_weight for w in weights] if total_weight > 0 else [1.0 / N] * N
        probabilities.append(prob.copy())

    weighted_probability_df = pd.DataFrame(probabilities[1:], index=returns_df.index, columns=[str(t) for t in vol_targets])
    
    # Calculate the weighted average of vol targets
    weighted_vol_target = weighted_probability_df.multiply(vol_targets).sum(axis=1)
    print(weighted_vol_target)
    plot = weighted_vol_target.plot(title="AdaHedge Weighted Vol Target", figsize=(10, 4))
    plot.set_ylabel("Weighted Vol Target")
    plot.set_xlabel("Date")
    # Save the plot
    plot_path = OUTPUT_DIR / "adahedge_weighted_vol_target.png"
    plot.get_figure().savefig(plot_path, dpi=150)
    
    F = weighted_vol_target / rolling_vol.loc[weighted_vol_target.index]
    F_shifted = F.shift(1)

    # Calculate daily returns (already scaled by F)
    scaled_returns = F_shifted * daily_strategy_returns.loc[F_shifted.index]

    # Annualized statistics
    mean_return = scaled_returns.mean() * 252
    std_return = scaled_returns.std() * math.sqrt(252)
    sharpe_ratio = mean_return / std_return

    print(f"AdaHedge Vol Targeting Sharpe Ratio: {sharpe_ratio:.3f}")
    print(f"AdaHedge Vol Targeting Mean Return: {mean_return:.3f}")
    print(f"AdaHedge Vol Targeting Std Return: {std_return:.3f}")

    return weighted_vol_target

def rolling_sharpe_vol_targeting(daily_strategy_returns: pd.Series, lookback: int = 252) -> pd.Series:
    """
    Pick the vol target with the best Sharpe ratio over a trailing window.
    """
    rolling_vol = daily_strategy_returns.rolling(window=32).std() * math.sqrt(252)
    vol_targets = [0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0]

    returns_df = pd.DataFrame(index=daily_strategy_returns.index)
    for target in vol_targets:
        scaling = (target / rolling_vol).shift(1)
        returns_df[str(target)] = scaling * daily_strategy_returns
    returns_df = returns_df.dropna()

    def best_sharpe_target(window_returns):
        sharpes = window_returns.mean() / window_returns.std()
        best = sharpes.idxmax()
        return float(best)

    # Roll over the lookback window, picking best target each day
    chosen_targets = []
    for t in range(len(returns_df)):
        if t < lookback:
            chosen_targets.append(np.nan)
            continue
        window = returns_df.iloc[t - lookback:t]
        chosen_targets.append(best_sharpe_target(window))

    chosen_series = pd.Series(chosen_targets, index=returns_df.index)

    # Apply the chosen target: scale tomorrow's return by chosen / rolling_vol
    F = chosen_series / rolling_vol.loc[chosen_series.index]
    F_shifted = F.shift(1)
    scaled_returns = (F_shifted * daily_strategy_returns.loc[F_shifted.index]).dropna()

    mean_return = scaled_returns.mean() * 252
    std_return = scaled_returns.std() * math.sqrt(252)
    sharpe_ratio = mean_return / std_return
    print(f"Rolling Sharpe Vol Targeting Sharpe Ratio: {sharpe_ratio:.3f}")
    print(f"Rolling Sharpe Vol Targeting Mean Return:  {mean_return:.3f}")
    print(f"Rolling Sharpe Vol Targeting Std Return:   {std_return:.3f}")

    return chosen_series


def adahedge_fixed_share_vol_targeting(daily_strategy_returns: pd.Series, alpha: float = 0.01) -> pd.Series:
    """
    AdaHedge with fixed-share mixing (forgetting) to handle non-stationarity.
    alpha: mixing rate — fraction of weight redistributed uniformly each step.
           Higher alpha = more forgetting. Typical range: 0.005 to 0.05.
    """
    rolling_vol = daily_strategy_returns.rolling(window=32).std() * math.sqrt(252)
    vol_targets = [0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0]

    returns_df = pd.DataFrame(index=daily_strategy_returns.index)
    for target in vol_targets:
        scaling = (target / rolling_vol).shift(1)
        returns_df[str(target)] = scaling * daily_strategy_returns
    returns_df = returns_df.dropna()

    N = len(vol_targets)
    T = len(returns_df)
    weights = [1.0] * N
    sum_squared_losses = 0.0
    probabilities = []
    prob = [1.0 / N] * N
    probabilities.append(prob.copy())

    for t in range(T):
        current_row = returns_df.iloc[t]

        # Log-utility loss
        losses = [-math.log(max(1 + r, 1e-8)) for r in current_row]

        # Algorithm's own loss
        L_t = sum(prob[i] * losses[i] for i in range(N))

        # Accumulate only algo's squared loss
        sum_squared_losses += L_t ** 2

        # Adaptive learning rate
        eta_t = math.log(N) / math.sqrt(sum_squared_losses) if sum_squared_losses > 0 else 0.0

        # Update weights
        for i in range(N):
            weights[i] *= math.exp(-eta_t * losses[i])

        # Normalize
        total_weight = sum(weights)
        prob = [w / total_weight for w in weights] if total_weight > 0 else [1.0 / N] * N

        # Fixed-share mixing: redistribute alpha fraction uniformly
        prob = [(1 - alpha) * p + alpha / N for p in prob]

        # Sync weights back to match mixed probabilities (keeps eta scaling consistent)
        weights = [p * total_weight for p in prob]

        probabilities.append(prob.copy())

    weighted_probability_df = pd.DataFrame(
        probabilities[1:], index=returns_df.index, columns=[str(t) for t in vol_targets]
    )
    weighted_vol_target = weighted_probability_df.multiply(vol_targets).sum(axis=1)

    F = weighted_vol_target / rolling_vol.loc[weighted_vol_target.index]
    F_shifted = F.shift(1)
    scaled_returns = (F_shifted * daily_strategy_returns.loc[F_shifted.index]).dropna()

    mean_return = scaled_returns.mean() * 252
    std_return = scaled_returns.std() * math.sqrt(252)
    sharpe_ratio = mean_return / std_return
    print(f"AdaHedge Fixed-Share Sharpe Ratio: {sharpe_ratio:.3f}")
    print(f"AdaHedge Fixed-Share Mean Return:  {mean_return:.3f}")
    print(f"AdaHedge Fixed-Share Std Return:   {std_return:.3f}")

    return weighted_vol_target

def main() -> None:
    result = run_backtest()
    #adahedge_vol_targeting(result.extras.get("daily_strategy_returns"))
    #rolling_sharpe_vol_targeting(result.extras.get("daily_strategy_returns"))
    #adahedge_fixed_share_vol_targeting(result.extras.get("daily_strategy_returns"), alpha=0.01)
    
    start, end = result.extras["coverage"]
    print("===== ERN Momentum Allocation Backtest =====")
    print(f"Monthly metrics cover {start} -> {end} (completed months)")
    print("\nProxies used:")
    for asset, ticker in result.extras["proxies"].items():
        print(f"  {asset:<6}: {ticker}")
    print("\nPerformance metrics:")
    print(format_metrics(result.metrics))
    print("\nMost recent weights:")
    print(result.weights.tail().round(3))
    # Print the 200 last weights
    print("\nLast 200 months of weights:")
    print(result.weights.tail(200).round(3))
    idm = result.extras.get("idm")
    if isinstance(idm, pd.Series):
        print("\nInstrument Diversification Multiplier (IDM):")
        print(idm.tail().round(3))
    
    vt_info = result.extras.get("vol_target")
    if vt_info:
        print(f"\n===== Vol Target Overlay ({VOL_TARGET:.1%} target, EWMA span {VOL_WINDOW_DAYS:g} days) =====")
        print(format_metrics(vt_info["metrics"]))
        scaling = vt_info["scaling"].dropna()
        if not scaling.empty:
            print(
                "\nOverlay leverage stats "
                f"(mean {scaling.mean():.2f}, "
                f"median {scaling.median():.2f}, "
                f"95th pct {scaling.quantile(0.95):.2f})"
            )
            print(f"Overlay leverage used on {scaling.index[-1].date()}: {scaling.iloc[-1]:.2f}x")
    plot_path = plot_strategy(result)
    if plot_path:
        print(f"\nSaved plot to {plot_path}")
    alloc_path = plot_allocations(result)
    if alloc_path:
        print(f"Saved allocation plot to {alloc_path}")
    dd_path = plot_drawdowns(result)
    if dd_path:
        print(f"Saved drawdown plot to {dd_path}")
    scaling_path = plot_scaling(result)
    if scaling_path:
        print(f"Saved scaling plot to {scaling_path}")
    idm_path = plot_idm(result)
    if idm_path:
        print(f"Saved IDM plot to {idm_path}")
        
    # Save strategy returns to CSV
    strategy_returns = result.extras.get("daily_strategy_returns")
    csv_path = OUTPUT_DIR / "ern_momentum_strategy_returns.csv"
    strategy_returns.to_csv(csv_path)
    print(f"\nSaved strategy returns to {csv_path}")
    print("Mean annual daily return: {:.5f}".format(round(strategy_returns.mean() * 252, 5)))
    print("Std annual daily return: {:.5f}".format(round(strategy_returns.std() * math.sqrt(252), 5)))
    print("Sharpe ratio (annual): {:.3f}".format(round(strategy_returns.mean() / strategy_returns.std() * math.sqrt(252), 3)))
    
    # Optimal f with the leveragespace library:
    # | Name | What it is |
    # |---|---|
    # | **f** | The share of your capital you would lose if the strategy's worst day happened again, before any leverage cap. The optimiser picks it. |
    # | **Worst loss (BL)** | The worst day's return over cash, as a multiple of the vol forecast for that day. |
    # | **Daily vol target (G)** | What a typical day moves your capital. G = f ÷ \|worst loss\|. |
    # Uses the overlay's own vol forecast (lagged, no look-ahead) and pays the cash rate on
    # borrowed money, so the vol target found here is the one the overlay would compound at.
    cash_returns = result.extras.get("daily_cash_returns")
    vol_now = realized_vol(strategy_returns, VOL_WINDOW_DAYS)
    vol_forecast = vol_now.shift(1)
    latest_daily_vol = vol_now.dropna().iloc[-1] / math.sqrt(252)
    print("\n===== leveragespace optimal f =====")
    for cap in (None, VOL_MAX_LEVERAGE):
        best = ls.optimal_vol_target(
            strategy_returns, vol_forecast, cash=cash_returns, max_leverage=cap
        )
        print("Uncapped" if cap is None else f"With overlay leverage cap ({cap:g}x)")
        print(f"  optimal f:            {best.f:.4f}")
        print(f"  worst loss (BL):      {best.worst_loss:.3f} vol units on {best.worst_period.date()}")
        print(f"  daily vol target:     {best.vol_target:.5f}")
        print(f"  full-f vol target:    {best.annual_vol_target:.3f}  (half: {best.annual_vol_target / 2:.3f})")
        print(f"  CAGR at full f:       {best.annual_growth:.3f}")
        print(f"  next-day leverage:    {best.leverage(latest_daily_vol):.2f}x full f, "
              f"{best.leverage(latest_daily_vol, fraction=0.5):.2f}x half f")

    # The same vol target learned online: before each day, every target from 0% to 100% is weighted
    # by what it would have made so far. Optimal f above picks its target with the whole history in
    # hand. This one never sees the future, so its CAGR is not flattered by hindsight.
    print("\n===== leveragespace online vol target =====")
    for cap in (None, VOL_MAX_LEVERAGE):
        learned = ls.learn_vol_target(
            strategy_returns, vol_forecast, cash=cash_returns, max_leverage=cap
        )
        weight = learned.targets["weight"]
        low, high = weight.index[weight.cumsum().searchsorted([0.1, 0.9])]
        print("Uncapped" if cap is None else f"With overlay leverage cap ({cap:g}x)")
        print(f"  online vol target:    {learned.annual_vol_target:.3f}  (half: {learned.annual_vol_target / 2:.3f})")
        print(f"  80% of weight on:     {low:.2f} to {high:.2f}")
        print(f"  CAGR following it:    {learned.annual_growth:.3f}")
        print(f"  next-day leverage:    {learned.leverage(latest_daily_vol):.2f}x full, "
              f"{learned.leverage(latest_daily_vol, fraction=0.5):.2f}x half")

    # GoalPolicy, Browne's problem on the strategy's own months: the leverage with the best chance of
    # reaching GOAL_WEALTH by GOAL_DEADLINE, by wealth and months left. It holds the leverage for
    # a whole month and sees only month ends. A fall within a month can be deeper, and a leverage of
    # 1 / that fall would have lost everything, so the worst one is printed too.
    monthly = drop_incomplete_last_month(
        daily_to_monthly_returns(strategy_returns), strategy_returns.index[-1]
    )
    policy = ls.GoalPolicy(
        monthly, GOAL_WEALTH, GOAL_MONTHS, max_leverage=GOAL_MAX_LEVERAGE, savings=MONTHLY_SAVINGS,
        cash=daily_to_monthly_returns(cash_returns).loc[monthly.index],
    )
    within_month = (1 + strategy_returns).groupby(strategy_returns.index.to_period("M")).cumprod() - 1
    worst_fall = within_month.min()
    print("\n===== leveragespace goal policy =====")
    print(f"Reach {GOAL_WEALTH:,.0f} from {WEALTH_NOW:,.0f} by {GOAL_DEADLINE}, saving "
          f"{MONTHLY_SAVINGS:,.0f} a month, with leverage up to {GOAL_MAX_LEVERAGE:g}x")
    print(f"  months left:            {GOAL_MONTHS}")
    print(f"  chance of reaching it:  {policy.probability(WEALTH_NOW):.1%}")
    print(f"  leverage this month:    {policy.leverage(WEALTH_NOW):g}x")
    print(f"  worst fall in a month:  {worst_fall:.1%} on {within_month.idxmin().date()} "
          f"({-1 / worst_fall:.2f}x would have lost everything)")
    print("Leverage by wealth (rows) and months left (columns):")
    print(policy.table().rename(index="{:,.0f}".format))

if __name__ == "__main__":
    main()
