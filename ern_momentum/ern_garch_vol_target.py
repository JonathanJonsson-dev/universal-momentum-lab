"""Does a GARCH volatility forecast improve the vol-target overlay of the ERN strategy?

The overlay in ern_momentum_blog_backtest.py sizes tomorrow's position as
target vol / forecast vol, where the forecast is an EWMA (span 32.33) of the strategy's own
past returns. Two things can be improved, and they are tested separately:

* Model: EWMA, GARCH(1,1), or GJR-GARCH (losses raise vol more than gains).
* History the model sees:
    - "strategy": the strategy's past returns. After a monthly rebalance these still describe
      the old portfolio.
    - "holdings": the past returns that TODAY'S weights would have had. The weights are known
      before the month starts, so this has no look-ahead.

GARCH parameters are re-estimated each month on all data before that month (Gaussian
quasi-maximum likelihood, zero mean). Every forecast for day t uses returns up to t-1, and every
forecast gets the overlay's vol floor and leverage cap, so only the forecast differs.

Forecasts are scored two ways:
* Statistically, with QLIKE, log(h) + r^2 / h, which ranks variance forecasts correctly even
  though r^2 is a noisy stand-in for the true variance (Patton 2011). Lower is better.
* Economically, as the overlay's results after trading costs, with a block bootstrap of the Sharpe
  difference against the current EWMA.

Result on data to 2026-06-12: GARCH forecasts vol clearly better, and better still from today's
holdings, but no variant beats the current EWMA's Sharpe after costs.
"""

from __future__ import annotations

import math
from typing import Callable, Dict, Tuple

import leveragespace as ls
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.signal import lfilter

try:
    from . import ern_momentum_blog_backtest as ern
except ImportError:  # run as a script
    import ern_momentum_blog_backtest as ern


EVAL_START = "2010-01-01"  # leaves about 2.5 years for the first GARCH fit
LOW_TARGET = 0.15  # the leverage cap rarely binds here, so the forecasts can be told apart
RISKY = ["EQUITY", "BONDS", "GOLD"]
MIN_RISKY_WEIGHT = 0.10  # days (almost) fully in cash say nothing about forecast quality
BOOTSTRAP_DRAWS = 5000
BOOTSTRAP_BLOCK = 21  # mean block length in days
BASELINE = "EWMA strategy"


# ---------------------------------------------------------------- GARCH


def garch_variance(params: np.ndarray, returns: np.ndarray, start: float) -> np.ndarray:
    """Variance forecast for each day from the returns before it.

    h[t] = omega + (alpha + gamma * (r[t-1] < 0)) * r[t-1]^2 + beta * h[t-1],  h[0] = start
    """
    omega, alpha, gamma, beta = params
    shock = omega + (alpha + gamma * (returns[:-1] < 0)) * returns[:-1] ** 2
    rest, _ = lfilter([1.0], [1.0, -beta], shock, zi=[beta * start])
    return np.concatenate([[start], rest])


def fit_garch(returns: np.ndarray, asymmetric: bool) -> np.ndarray:
    """(omega, alpha, gamma, beta) by Gaussian quasi-maximum likelihood. gamma = 0 if symmetric."""
    scale = returns.std()
    x = returns / scale

    def unpack(p):
        return np.array([p[0], p[1], p[2] if asymmetric else 0.0, p[-1]])

    def loss(p):
        h = garch_variance(unpack(p), x, 1.0)
        return 0.5 * np.mean(np.log(h) + x**2 / h)

    def stationary(p):
        _, alpha, gamma, beta = unpack(p)
        return 0.9999 - alpha - gamma / 2 - beta

    starts = [(0.02, 0.08, 0.90), (0.10, 0.15, 0.75)]
    bounds = [(1e-6, 1.0), (0.0, 1.0), (0.0, 0.9999)]
    if asymmetric:
        starts = [(o, a / 2, a, b) for o, a, b in starts]
        bounds.insert(2, (0.0, 1.0))
    fits = [
        minimize(loss, s, method="SLSQP", bounds=bounds,
                 constraints={"type": "ineq", "fun": stationary}, options={"maxiter": 300})
        for s in starts
    ]
    best = unpack(min((f for f in fits if np.isfinite(f.fun)), key=lambda f: f.fun).x)
    best[0] *= scale**2
    return best


# ---------------------------------------------------------------- forecasts
# A model takes the return history and the first day of the month, and returns the annualised
# vol forecast FOR each day of the history (made the day before).


def ewma_model(history: pd.Series, month_start: pd.Timestamp) -> pd.Series:
    return ern.realized_vol(history, ern.VOL_WINDOW_DAYS).shift(1)


def garch_model(asymmetric: bool) -> Callable[[pd.Series, pd.Timestamp], pd.Series]:
    def model(history: pd.Series, month_start: pd.Timestamp) -> pd.Series:
        train = history[history.index < month_start].to_numpy()
        params = fit_garch(train, asymmetric)
        h = garch_variance(params, history.to_numpy(), train.var())
        vol = pd.Series(np.sqrt(h * 252), index=history.index)
        # Same floor as ern.realized_vol. vol[t] is already known at t-1, so no look-ahead.
        return vol.clip(lower=vol.expanding().median() * ern.VOL_FLOOR)

    return model


MODELS = {"EWMA": ewma_model, "GARCH": garch_model(False), "GJR": garch_model(True)}


def build_forecasts(
    strategy: pd.Series, weights: pd.DataFrame, assets: pd.DataFrame
) -> pd.DataFrame:
    """Annualised vol forecast for each day from EVAL_START on, one column per model and history.

    strategy  daily strategy returns
    weights   the weights held each month, by month end
    assets    daily returns of every column of weights, as far back as they go
    """
    months = strategy.index.to_period("M")
    pieces: Dict[str, list] = {}
    for month in months[strategy.index >= EVAL_START].unique():
        days = strategy.index[months == month]
        held = weights.loc[weights.index.to_period("M") == month].iloc[0]
        histories = {
            "strategy": strategy.loc[: days[-1]],
            "holdings": (assets.loc[: days[-1]] * held).sum(axis=1),
        }
        for source, history in histories.items():
            for name, model in MODELS.items():
                forecast = model(history, days[0]).loc[days]
                pieces.setdefault(f"{name} {source}", []).append(forecast)
    return pd.DataFrame({name: pd.concat(parts) for name, parts in pieces.items()})


# ---------------------------------------------------------------- scores


def newey_west_t(x: np.ndarray, lags: int = 21) -> float:
    """t-statistic of the mean of x, allowing for autocorrelation (Diebold-Mariano test)."""
    d = x - x.mean()
    variance = d @ d / len(d)
    for lag in range(1, lags + 1):
        variance += 2 * (1 - lag / (lags + 1)) * (d[lag:] @ d[:-lag]) / len(d)
    return float(x.mean() / math.sqrt(variance / len(d)))


def score_forecasts(
    forecasts: pd.DataFrame, excess: pd.Series, invested: pd.Series
) -> pd.DataFrame:
    """QLIKE per forecast, with the Diebold-Mariano t-stat against the baseline (negative = better).

    "Realised/forecast" is the vol of returns divided by their forecast: 1 is unbiased.
    """
    h = (forecasts[invested] / math.sqrt(252)) ** 2
    r2 = excess[invested] ** 2
    loss = np.log(h) + (1 / h).mul(r2, axis=0)
    rows = {}
    for name in forecasts:
        gap = (loss[name] - loss[BASELINE]).to_numpy()
        rows[name] = {
            "QLIKE": loss[name].mean(),
            "vs baseline": gap.mean(),
            "DM t-stat": float("nan") if name == BASELINE else newey_west_t(gap),
            "Realised/forecast": math.sqrt((r2 / h[name]).mean()),
        }
    return pd.DataFrame(rows).T


def run_overlay(
    forecast: pd.Series,
    strategy: pd.Series,
    cash: pd.Series,
    daily_weights: pd.DataFrame,
    target: float,
) -> Tuple[pd.Series, pd.Series, pd.Series]:
    """Overlay returns after trading costs, its leverage, and its daily turnover.

    The overlay in the main script trades for free. Forecasts that jump around trade more, so a
    fair comparison has to charge for it.
    """
    leverage = (target / forecast).clip(upper=ern.VOL_MAX_LEVERAGE)
    position = daily_weights[RISKY].mul(leverage, axis=0)
    turnover = position.diff().abs().sum(axis=1)
    returns = leverage * strategy + (1 - leverage) * cash - ern.TRANSACTION_COST * turnover
    return returns, leverage, turnover


def sharpe(excess: np.ndarray, axis: int = 0) -> np.ndarray:
    return excess.mean(axis=axis) / excess.std(axis=axis, ddof=1) * math.sqrt(252)


def bootstrap_sharpe_gap(a: np.ndarray, b: np.ndarray, seed: int = 0) -> Tuple[float, float]:
    """90% interval of sharpe(a) - sharpe(b), resampling the same blocks of days from both."""
    rng = np.random.default_rng(seed)
    n = len(a)
    gaps = []
    for _ in range(BOOTSTRAP_DRAWS):
        jump = rng.random(n) < 1 / BOOTSTRAP_BLOCK
        jump[0] = True
        starts = np.flatnonzero(jump)
        block = np.cumsum(jump) - 1
        index = (rng.integers(0, n, len(starts))[block] + np.arange(n) - starts[block]) % n
        gaps.append(sharpe(a[index]) - sharpe(b[index]))
    low, high = np.quantile(gaps, [0.05, 0.95])
    return float(low), float(high)


def vol_wobble(excess: pd.Series, invested: pd.Series, window: int = 63) -> float:
    """How unsteady the overlay's vol is: spread of its 3-month vol, as a share of the average.

    0 would be a perfectly constant vol. Only windows fully outside cash count.
    """
    vol = excess.rolling(window).std()[invested.rolling(window).min() == 1]
    return float(vol.std() / vol.mean())


def score_overlays(
    forecasts: pd.DataFrame,
    strategy: pd.Series,
    cash: pd.Series,
    daily_weights: pd.DataFrame,
    target: float,
) -> pd.DataFrame:
    runs = {
        name: run_overlay(forecasts[name], strategy, cash, daily_weights, target)
        for name in forecasts
    }
    base = (runs[BASELINE][0] - cash).to_numpy()
    invested = daily_weights[RISKY].sum(axis=1) >= MIN_RISKY_WEIGHT
    rows = {}
    for name, (returns, leverage, turnover) in runs.items():
        excess = (returns - cash).to_numpy()
        wealth = ern.to_wealth(returns)
        low, high = (0.0, 0.0) if name == BASELINE else bootstrap_sharpe_gap(excess, base)
        rows[name] = {
            "CAGR": wealth.iloc[-1] ** (252 / len(returns)) - 1,
            "Vol": returns.std() * math.sqrt(252),
            "Vol wobble": vol_wobble(returns - cash, invested),
            "Sharpe": sharpe(excess),
            "dSharpe 5%": low,
            "dSharpe 95%": high,
            "Max DD": ern.max_drawdown(wealth),
            "Worst day": returns.min(),
            "Days at cap": (leverage >= ern.VOL_MAX_LEVERAGE).mean(),
            "Turnover/yr": turnover.mean() * 252,
        }
    return pd.DataFrame(rows).T


def score_optimal_f(forecasts: pd.DataFrame, strategy: pd.Series, cash: pd.Series) -> pd.DataFrame:
    """Growth when each forecast runs at its own best vol target (chosen in hindsight, no costs)."""
    rows = {}
    for name in forecasts:
        best = ls.optimal_vol_target(
            strategy, forecasts[name], cash=cash, max_leverage=ern.VOL_MAX_LEVERAGE
        )
        rows[name] = {
            "Worst loss (vols)": best.worst_loss,
            "Full-f vol target": best.annual_vol_target,
            "CAGR at full f": best.annual_growth,
        }
    return pd.DataFrame(rows).T


# ---------------------------------------------------------------- plot


def plot_comparison(
    forecasts: pd.DataFrame,
    strategy: pd.Series,
    cash: pd.Series,
    daily_weights: pd.DataFrame,
) -> None:
    import matplotlib.pyplot as plt

    shown = {BASELINE: "#257de0", "EWMA holdings": "#f47230", "GJR holdings": "#00b894"}
    fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
    for name, color in shown.items():
        label = f"{name} (current)" if name == BASELINE else name
        axes[0].plot(forecasts[name], color=color, linewidth=1.0, label=label)
        returns, _, _ = run_overlay(forecasts[name], strategy, cash, daily_weights, ern.VOL_TARGET)
        axes[1].plot(ern.to_wealth(returns), color=color, linewidth=1.5, label=label)
    axes[0].set_title("Forecast volatility of the unleveraged strategy (annualised)")
    axes[1].set_title(f"Overlay wealth at the {ern.VOL_TARGET:.1%} target, after costs (log scale)")
    axes[1].set_yscale("log")
    for ax in axes:
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    outfile = ern.OUTPUT_DIR / "ern_garch_vol_target.png"
    fig.savefig(outfile, dpi=150)
    plt.close(fig)
    print(f"\nSaved plot to {outfile}")


def prepare() -> Tuple[pd.DataFrame, pd.Series, pd.Series, pd.DataFrame]:
    """Forecasts, strategy returns, cash returns and daily weights over the evaluation period."""
    result = ern.run_backtest()
    strategy = result.extras["daily_strategy_returns"]
    cash = result.extras["daily_cash_returns"]

    prices, cash_raw, _ = ern.load_market_data()
    assets = prices.pct_change().assign(CASH=cash_raw).dropna()
    weights = result.weights[[*RISKY, "CASH"]]
    forecasts = build_forecasts(strategy, weights, assets[weights.columns])

    by_month = weights.set_axis(weights.index.to_period("M"))
    daily_weights = by_month.loc[forecasts.index.to_period("M")].set_axis(forecasts.index)
    return forecasts, strategy.loc[forecasts.index], cash.loc[forecasts.index], daily_weights


def main() -> None:
    forecasts, strategy, cash, daily_weights = prepare()
    invested = daily_weights[RISKY].sum(axis=1) >= MIN_RISKY_WEIGHT

    print(f"\n===== Vol forecasts, {forecasts.index[0].date()} -> {forecasts.index[-1].date()} =====")
    print(f"QLIKE on the {invested.sum()} of {len(invested)} days with at least "
          f"{MIN_RISKY_WEIGHT:.0%} outside cash (lower is better)")
    print(score_forecasts(forecasts, strategy - cash, invested).round(3).to_string())
    for target in (LOW_TARGET, ern.VOL_TARGET):
        print(f"\n===== Overlay at a {target:.1%} vol target, after costs =====")
        print(score_overlays(forecasts, strategy, cash, daily_weights, target).round(3).to_string())
    print("\n===== Each forecast at its own optimal f (hindsight, before costs) =====")
    print(score_optimal_f(forecasts, strategy, cash).round(3).to_string())
    plot_comparison(forecasts, strategy, cash, daily_weights)


if __name__ == "__main__":
    main()
