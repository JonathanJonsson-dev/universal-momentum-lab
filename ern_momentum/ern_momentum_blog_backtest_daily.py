"""Daily weights and daily rebalancing for the ERN momentum strategy.

ern_momentum_blog_backtest.py decides the allocation once a month from month-end
prices and holds it for the next month. Its daily return series
(`daily_strategy_returns`) applies that month's target weights to every trading day,
which is the same as rebalancing back to target every day, while its monthly
backtest lets the weights drift until the next month-end. This script simulates the
portfolio day by day, with drift, trades and trading costs, and compares:

  A  monthly signal, rebalanced at month-end, drifting in between (the blog)
  B  monthly signal, rebalanced to target every day (the original daily series)
  C  daily signal, rebalanced whenever the target changes and at month-end
  D  daily signal, rebalanced to target every day

It also runs A and D traded one close after the decision, the monthly signal
decided on each of the last 19 trading days of the month instead of the last, and
the capital split into 19 equal tranches, one per decision day. Every result is
shown with and without the monthly script's vol-target overlay.

The daily signal applies the blog's rules on every trading day with a month of 21
trading days: the 8/9/10-month horizons become 168/189/210 days, the moving average
is the mean of the 8/9/10 points spaced 21 days apart, and the equity front average
is (P[t] + P[t-21]) / 2. With a step of one row on month-end prices the same code
gives the blog's monthly signal; main() checks it against build_momentum_scores.

Timing: an allocation decided from the close of day t is traded at that close and
earns from day t+1 on, as in the monthly script. Fees are charged daily with
apply_expense_drag_daily; trades cost the monthly script's 0.03% per side on traded
Equity/Bond/Gold weight. All variants share one window, starting at the first
month-end where every allocation exists, so the warm-up months in which the monthly
script's signals are still incomplete are left out.

Run `python ern_momentum/ern_momentum_blog_backtest_daily.py`. Plots and the daily
weights CSV go to ern_momentum/plots/ under names starting with ern_momentum_daily_,
so the monthly script's outputs are not overwritten.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import numpy as np
import pandas as pd

# Allow running as a script (`python ern_momentum/ern_momentum_blog_backtest_daily.py`)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ern_momentum.ern_momentum_blog_backtest import (
    HORIZONS,
    OUTPUT_DIR,
    TRANSACTION_COST,
    VOL_MAX_LEVERAGE,
    VOL_TARGET,
    VOL_WINDOW_DAYS,
    MonthEndHolidays,
    allocate_weights,
    apply_expense_drag_daily,
    apply_vol_target_overlay,
    build_momentum_scores,
    compute_metrics,
    daily_to_monthly_returns,
    load_market_data,
    max_drawdown,
)

TRADING_DAYS_PER_MONTH = 21
RISKY = ["EQUITY", "BONDS", "GOLD"]
ASSETS = RISKY + ["CASH"]
# Decision days tried in the rebalance-day check, in trading days before month-end.
# Every month has at least 19 trading days.
TIMING_OFFSETS = range(19)
SHOW_DAYS = 15  # trading days of daily weights to print
WEIGHTS_PLOT_DAYS = 504  # trading days in the weights plot, about two years

A = "A monthly signal, monthly rebal"
B = "B monthly signal, daily rebal"
C = "C daily signal, rebal on change"
D = "D daily signal, daily rebal"
A_LATE = "A traded at the next close"
D_LATE = "D traded at the next close"

# Plot colors: categorical slots 1-4 of the dataviz reference palette, fixed order.
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]
INK = "#191919"
INK_SECONDARY = "#666666"
GRIDLINE = "#e7e7e7"
BASELINE = "#c2c2c2"


@dataclass
class Simulation:
    returns: pd.Series  # daily return after fees and trading costs
    weights: pd.DataFrame  # weights held during each day, set at the previous close
    turnover: pd.Series  # traded Equity/Bond/Gold weight at each close, sum of |change|


def momentum_score(
    prices: pd.Series, cash_index: pd.Series, use_two_month_avg: bool, step: int
) -> pd.Series:
    """Share of the blog's 12 momentum votes that are positive; NaN until all can be cast.

    The rules of compute_asset_signal in the monthly script, with one month = `step`
    rows: step=1 on month-end prices is the blog's signal, step=21 on daily prices
    evaluates the same rules on every trading day.
    """
    prices, cash_index = prices.align(cash_index, join="inner")
    votes = []
    for index in (prices, prices / cash_index):  # raw and excess over cash
        front = (index + index.shift(step)) / 2.0 if use_two_month_avg else index
        for months in HORIZONS:
            average = sum(index.shift(step * k) for k in range(months)) / months
            votes.append(front > average)
            votes.append(index > index.shift(step * months))
    score = pd.concat(votes, axis=1).mean(axis=1)
    return score.where(prices.shift(step * max(HORIZONS)).notna())


def momentum_scores(prices: pd.DataFrame, cash_index: pd.Series, step: int) -> pd.DataFrame:
    return pd.DataFrame(
        {
            asset: momentum_score(prices[asset], cash_index, asset == "EQUITY", step)
            for asset in RISKY
        }
    )


def month_is_complete(day: pd.Timestamp) -> bool:
    """True if `day` is the last trading day of its month. Counting plain weekdays would
    miss months whose last weekday is Good Friday or Memorial Day."""
    next_trading_day = day + pd.offsets.CustomBusinessDay(calendar=MonthEndHolidays())
    return next_trading_day.month != day.month


def monthly_sample(prices: pd.DataFrame, days_before_month_end: int = 0) -> pd.DataFrame:
    """Prices on one trading day per month, `days_before_month_end` trading days before
    the month's last one (0 = month-end, as in the blog). A month still in progress is
    left out: its decision day has not come yet."""
    months = prices.index.to_period("M")
    if not month_is_complete(prices.index[-1]):
        prices = prices[months < months[-1]]
        months = prices.index.to_period("M")
    from_end = prices.groupby(months).cumcount(ascending=False).to_numpy()
    return prices[from_end == days_before_month_end]


def simulate(
    targets: pd.DataFrame,
    trade: pd.Series,
    returns: pd.DataFrame,
    cost: float = TRANSACTION_COST,
) -> Simulation:
    """Hold the portfolio day by day: weights drift with prices and are reset to the
    target at the close of each day where `trade` is True. The inputs share one index,
    whose first day is the close at which the first target is bought."""
    target = targets[ASSETS].to_numpy()
    asset_returns = returns[ASSETS].to_numpy()
    trade_flags = trade.to_numpy()
    risky = slice(0, len(RISKY))
    n = len(target)
    held = np.empty((n, len(ASSETS)))
    result = np.zeros(n)
    turnover = np.zeros(n)
    weights = target[0].copy()
    for t in range(1, n):
        held[t] = weights
        gross = weights @ asset_returns[t]
        weights = weights * (1.0 + asset_returns[t]) / (1.0 + gross)
        if trade_flags[t]:
            turnover[t] = np.abs(target[t, risky] - weights[risky]).sum()
            weights = target[t].copy()
        result[t] = (1.0 + gross) * (1.0 - cost * turnover[t]) - 1.0
    index = targets.index[1:]
    return Simulation(
        returns=pd.Series(result[1:], index=index),
        weights=pd.DataFrame(held[1:], index=index, columns=ASSETS),
        turnover=pd.Series(turnover[1:], index=index),
    )


def run() -> Dict[str, object]:
    prices, cash_returns, proxies = load_market_data()
    asset_returns, cash_net = apply_expense_drag_daily(
        prices[RISKY].pct_change(), cash_returns, proxies
    )
    returns = asset_returns.assign(CASH=cash_net)
    cash_index = (1.0 + cash_returns).cumprod()

    month_end_scores = momentum_scores(monthly_sample(prices), cash_index, step=1)
    daily_scores = momentum_scores(prices, cash_index, step=TRADING_DAYS_PER_MONTH)
    month_end = allocate_weights(month_end_scores.dropna())
    daily = allocate_weights(daily_scores.dropna())
    offsets = {
        k: allocate_weights(
            momentum_scores(monthly_sample(prices, k), cash_index, step=1).dropna()
        )
        for k in TIMING_OFFSETS
    }

    # One window for every variant: from the first month-end close at which all
    # allocations exist, through the last day of data (metrics: complete months only).
    first = max(frame.index[0] for frame in [month_end, daily, *offsets.values()])
    start = month_end.index[month_end.index >= first][0]
    days = returns.index[returns.index >= start]
    end = days[-1] if month_is_complete(days[-1]) else month_end.index[-1]
    period_returns = returns.loc[days]

    def in_force(allocation: pd.DataFrame, lag: int = 0) -> pd.DataFrame:
        """Target to hold after each close: the latest allocation decided `lag` closes
        earlier or before."""
        return allocation.reindex(returns.index).ffill().shift(lag).loc[days]

    def on(dates: pd.Index, lag: int = 0) -> pd.Series:
        """Trade flags: `lag` closes after each of `dates`."""
        flags = pd.Series(returns.index.isin(dates), index=returns.index)
        return flags.shift(lag, fill_value=False).loc[days]

    every_day = pd.Series(True, index=days)
    daily_targets = in_force(daily)
    target_changed = daily_targets.ne(daily_targets.shift()).any(axis=1)
    simulations = {
        A: simulate(in_force(month_end), on(month_end.index), period_returns),
        B: simulate(in_force(month_end), every_day, period_returns),
        C: simulate(daily_targets, target_changed | on(month_end.index), period_returns),
        D: simulate(daily_targets, every_day, period_returns),
        A_LATE: simulate(
            in_force(month_end, lag=1), on(month_end.index, lag=1), period_returns
        ),
        D_LATE: simulate(in_force(daily, lag=1), every_day, period_returns),
    }
    timing = {
        k: simulate(in_force(allocation), on(allocation.index), period_returns)
        for k, allocation in offsets.items()
    }
    # Equal tranches, one per decision day; averaging the daily returns keeps the
    # tranches equal in size.
    tranches = pd.concat({k: sim.returns for k, sim in timing.items()}, axis=1).mean(axis=1)
    return {
        "prices": prices,
        "cash_returns": cash_returns,
        "cash_net": cash_net,
        "month_end_scores": month_end_scores,
        "daily_scores": daily_scores,
        "month_end": month_end,
        "daily": daily,
        "simulations": simulations,
        "timing": timing,
        "tranches": tranches,
        "start": start,
        "end": end,
    }


def vol_target_overlay(
    returns: pd.Series, cash_net: pd.Series
) -> Tuple[pd.Series, pd.Series]:
    """The monthly script's overlay: returns scaled to VOL_TARGET, rest in cash."""
    return apply_vol_target_overlay(
        returns,
        target_vol=VOL_TARGET,
        window=VOL_WINDOW_DAYS,
        rf_returns=cash_net,
        max_leverage=VOL_MAX_LEVERAGE,
    )


def summarize(
    returns: pd.Series, monthly_cash: pd.Series, end: pd.Timestamp
) -> Dict[str, float]:
    """CAGR, volatility and Sharpe from monthly returns, as compute_metrics in the
    monthly script, plus the max drawdown of daily wealth; complete months only."""
    returns = returns.loc[:end]
    monthly = daily_to_monthly_returns(returns)
    metrics = compute_metrics(monthly, monthly_cash.reindex(monthly.index))
    return {
        "CAGR": metrics["CAGR"],
        "Vol": metrics["Volatility"],
        "Sharpe": metrics["Sharpe"],
        "MaxDD daily": max_drawdown((1.0 + returns).cumprod()),
    }


def trading_stats(turnover: pd.Series, end: pd.Timestamp) -> Dict[str, float]:
    turnover = turnover.loc[:end]
    years = turnover.index.to_period("M").nunique() / 12.0
    return {
        "Turnover/yr": turnover.sum() / years,
        "Trade days/yr": (turnover > 1e-12).sum() / years,
        "Costs/yr": TRANSACTION_COST * turnover.sum() / years,
    }


def check_against_monthly_script(
    prices: pd.DataFrame, cash_returns: pd.Series, month_end_scores: pd.DataFrame
) -> str:
    """Compare the step=1 signal with build_momentum_scores from the monthly script."""
    original = build_momentum_scores(
        prices.resample("ME").last(), daily_to_monthly_returns(cash_returns)
    )
    original.index = original.index.to_period("M")
    ours = month_end_scores.dropna()
    ours.index = ours.index.to_period("M")
    common = ours.index.intersection(original.index)
    differing = (ours.loc[common] - original.loc[common, RISKY]).abs().max(axis=1) > 1e-9
    return f"{len(common) - int(differing.sum())} of {len(common)} months identical"


def column_format(column: str) -> Callable[[float], str]:
    if "Sharpe" in column:
        return "{:.3f}".format
    if column == "Turnover/yr":
        return "{:.0%}".format
    if column == "Trade days/yr":
        return "{:.1f}".format
    if column == "Mean leverage":
        return "{:.2f}x".format
    return "{:.2%}".format


def print_table(rows: Dict[object, Dict[str, float]]) -> None:
    frame = pd.DataFrame(rows).T
    print(frame.to_string(formatters={col: column_format(col) for col in frame.columns}))


def format_weights(row: pd.Series) -> str:
    return "  ".join(f"{asset} {row[asset]:.3f}" for asset in ASSETS)


def style_axes(ax) -> None:
    ax.grid(color=GRIDLINE, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(BASELINE)
    ax.tick_params(colors=INK_SECONDARY, labelsize=9)


def plot_wealth(simulations: Dict[str, Simulation], names: List[str], outfile: Path) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, LogLocator, NullLocator

    wealth = pd.DataFrame({name: (1.0 + simulations[name].returns).cumprod() for name in names})
    fig, (top, bottom) = plt.subplots(
        2, 1, figsize=(10, 7), sharex=True, gridspec_kw={"height_ratios": [2, 1]}
    )
    for name, color in zip(names, COLORS):
        top.plot(wealth.index, wealth[name], color=color, linewidth=1.2, label=name)
        bottom.plot(wealth.index, wealth[name] / wealth[names[0]], color=color, linewidth=1.2)
    top.set_yscale("log")
    top.yaxis.set_major_locator(LogLocator(subs=(1.0, 2.0, 3.0, 5.0)))
    top.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    top.yaxis.set_minor_locator(NullLocator())
    top.set_title("Growth of 1 (log scale)", color=INK, loc="left", fontsize=11)
    bottom.set_title(f"Relative to {names[0][0]}", color=INK, loc="left", fontsize=11)
    top.legend(frameon=False, fontsize=9, labelcolor=INK_SECONDARY)
    for ax in (top, bottom):
        style_axes(ax)
    fig.tight_layout()
    fig.savefig(outfile, dpi=150)
    plt.close(fig)


def plot_daily_weights(
    simulations: Dict[str, Simulation], names: List[str], outfile: Path
) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, axes = plt.subplots(len(names), 1, figsize=(10, 3.2 * len(names)), sharex=True)
    for ax, name in zip(axes, names):
        weights = simulations[name].weights.tail(WEIGHTS_PLOT_DAYS)
        ax.stackplot(
            weights.index,
            weights.T.to_numpy(),
            colors=COLORS,
            labels=ASSETS,
            edgecolor="white",
            linewidth=0.4,
        )
        ax.set_ylim(0, 1)
        ax.margins(x=0)
        ax.yaxis.set_major_formatter(PercentFormatter(1.0))
        ax.set_title(f"{name}: weights held each day", color=INK, loc="left", fontsize=11)
        style_axes(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper right", ncol=len(ASSETS), frameon=False,
        fontsize=9, labelcolor=INK_SECONDARY,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(outfile, dpi=150)
    plt.close(fig)


def main() -> None:
    result = run()
    prices = result["prices"]
    simulations: Dict[str, Simulation] = result["simulations"]
    start, end = result["start"], result["end"]
    cash_net = result["cash_net"]
    monthly_cash = daily_to_monthly_returns(cash_net)

    print("===== ERN momentum: daily weights and daily rebalancing =====")
    print(f"Data: {prices.index[0].date()} -> {prices.index[-1].date()}")
    print(
        f"Window: bought at the {start.date()} close, metrics through {end.date()} "
        "(complete months)"
    )
    month_end_scores = result["month_end_scores"]
    print(
        "Check, monthly signal vs. build_momentum_scores: "
        + check_against_monthly_script(prices, result["cash_returns"], month_end_scores)
    )
    at_month_end = result["daily_scores"].reindex(month_end_scores.index)
    valid = month_end_scores.notna().all(axis=1)
    agreement = (at_month_end[valid] == month_end_scores[valid]).mean()
    print(
        "Daily signal on month-end days equals the monthly signal in: "
        + ", ".join(f"{asset} {agreement[asset]:.0%}" for asset in RISKY)
        + " of months"
    )

    print(f"\nVariants ({TRANSACTION_COST:.2%} per side on traded risky weight):")
    print_table(
        {
            name: {
                **summarize(sim.returns, monthly_cash, end),
                **trading_stats(sim.turnover, end),
            }
            for name, sim in simulations.items()
        }
    )

    print(
        f"\nWith the monthly script's vol-target overlay ({VOL_TARGET:.2%} target, "
        f"max {VOL_MAX_LEVERAGE}x; leverage changes not costed):"
    )
    overlay_rows = {}
    for name, sim in simulations.items():
        levered, scaling = vol_target_overlay(sim.returns, cash_net)
        overlay_rows[name] = {
            **summarize(levered, monthly_cash, end),
            "Mean leverage": scaling.loc[:end].mean(),
        }
    print_table(overlay_rows)

    def with_overlay(returns: pd.Series) -> Dict[str, float]:
        plain = summarize(returns, monthly_cash, end)
        levered = summarize(vol_target_overlay(returns, cash_net)[0], monthly_cash, end)
        return {
            "CAGR": plain["CAGR"],
            "Sharpe": plain["Sharpe"],
            "MaxDD daily": plain["MaxDD daily"],
            "Overlay CAGR": levered["CAGR"],
            "Overlay Sharpe": levered["Sharpe"],
            "Overlay MaxDD": levered["MaxDD daily"],
        }

    timing = pd.DataFrame(
        {k: with_overlay(sim.returns) for k, sim in result["timing"].items()}
    ).T
    print(
        "\nRebalance day: monthly signal decided k trading days before month-end "
        f"(k = 0..{max(TIMING_OFFSETS)}, k = 0 is A).\n"
        "Lowest, median and highest of each column, then all k held as equal tranches:"
    )
    rows = timing.describe().loc[["min", "50%", "max"]].to_dict(orient="index")
    rows = dict(zip(["lowest", "median", "highest"], rows.values()))
    rows[f"{len(timing)} tranches"] = with_overlay(result["tranches"])
    print_table(rows)
    print(
        f"Highest CAGR at k = {int(timing['CAGR'].idxmax())}, "
        f"lowest at k = {int(timing['CAGR'].idxmin())}"
    )

    print(f"\nDaily weights, last {SHOW_DAYS} trading days (held during each day):")
    for name in (A, D):
        print(f"\n{name}")
        print(simulations[name].weights.tail(SHOW_DAYS).round(3).to_string())
    month_end, daily = result["month_end"], result["daily"]
    print("\nCurrent targets:")
    print(
        f"  monthly signal, decided at the {month_end.index[-1].date()} close: "
        + format_weights(month_end.iloc[-1])
    )
    print(
        f"  daily signal, decided at the {daily.index[-1].date()} close:   "
        + format_weights(daily.iloc[-1])
    )

    weights_path = OUTPUT_DIR / "ern_momentum_daily_weights.csv"
    pd.concat({name: sim.weights for name, sim in simulations.items()}, axis=1).to_csv(
        weights_path
    )
    print(f"\nSaved daily weights of all variants to {weights_path}")
    try:
        import matplotlib  # noqa: F401
    except ImportError:
        print("matplotlib not installed; skipping plots.")
        return
    wealth_path = OUTPUT_DIR / "ern_momentum_daily_wealth.png"
    plot_wealth(simulations, [A, B, C, D], wealth_path)
    weights_plot_path = OUTPUT_DIR / "ern_momentum_daily_weights.png"
    plot_daily_weights(simulations, [A, D], weights_plot_path)
    print(f"Saved plots to {wealth_path} and {weights_plot_path}")


if __name__ == "__main__":
    main()
