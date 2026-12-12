"""Ralph Vince optimal f for a volatility-targeted daily strategy.

Vince's optimal f is the fraction f in (0, 1] that maximises the terminal wealth
relative (TWR) over the history:

    TWR(f) = prod_t HPR_t(f),    HPR_t(f) = 1 + f * (-X_t / BL)

where X_t is the outcome of trade t and BL is the biggest loss (most negative X).

Here a "trade" is one day of the strategy, measured in units of the volatility
forecast that the vol-target overlay uses (X_t = excess return / forecast daily
vol). That makes f map directly to a vol target:

    G = f / |BL|            daily vol target (what one typical day moves capital)
    annual target = G * sqrt(252)
    leverage_t   = G / forecast_daily_vol_t

The overlay borrows (or lends) at the cash rate, so the HPR includes cash:

    HPR_t = 1 + rf_t + leverage_t * (r_t - rf_t)

and optionally the overlay's leverage cap: leverage_t = min(leverage_t, max_leverage).
Without the cash term, f is overstated, because each unit of leverage is assumed free.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

TRADING_DAYS = 252


@dataclass
class OptimalFResult:
    f: float  # Vince optimal f, fraction of capital lost on a repeat of the worst day
    worst_loss: float  # BL: worst day, in units of forecast daily vol (negative)
    worst_loss_date: pd.Timestamp
    G: float  # daily vol target, f / |BL|
    annual_vol_target: float  # G * sqrt(252): the matching VOL_TARGET
    log_growth: float  # annualised log growth at f (ln TWR / years)
    cagr: float  # exp(log_growth) - 1
    max_leverage: float | None  # leverage cap used in the optimisation, if any

    def leverage(self, daily_vol: float, fraction: float = 1.0) -> float:
        """Leverage for a given forecast daily vol, at a fraction of optimal f (0.5 = half)."""
        lev = fraction * self.G / daily_vol
        return min(lev, self.max_leverage) if self.max_leverage is not None else lev


def standardised_excess_returns(
    returns: pd.Series, annual_vol: pd.Series, rf_returns: pd.Series | None = None
) -> pd.DataFrame:
    """Align returns, cash and the vol forecast; X = excess return / forecast daily vol.

    `annual_vol` must already be a forecast known before each day (shifted), as the
    overlay uses it, or X contains look-ahead.
    """
    rf = (
        pd.Series(0.0, index=returns.index)
        if rf_returns is None
        else rf_returns.reindex(returns.index).fillna(0.0)
    )
    daily_vol = annual_vol.reindex(returns.index) / math.sqrt(TRADING_DAYS)
    frame = pd.DataFrame({"r": returns, "rf": rf, "vol": daily_vol})
    frame = frame.replace([np.inf, -np.inf], np.nan).dropna()
    frame = frame[frame["vol"] > 0]
    frame["X"] = (frame["r"] - frame["rf"]) / frame["vol"]
    return frame


def _log_twr(fs: np.ndarray, frame: pd.DataFrame, bl: float, max_leverage: float | None) -> np.ndarray:
    """Sum of log HPRs for each f in fs (vectorised over f)."""
    G = fs[:, None] / abs(bl)
    lev = G / frame["vol"].to_numpy()[None, :]
    if max_leverage is not None:
        lev = np.minimum(lev, max_leverage)
    rf = frame["rf"].to_numpy()[None, :]
    excess = (frame["r"] - frame["rf"]).to_numpy()[None, :]
    hpr = 1.0 + rf + lev * excess
    with np.errstate(divide="ignore", invalid="ignore"):
        logs = np.where(hpr > 0, np.log(np.where(hpr > 0, hpr, 1.0)), -np.inf)
    return logs.sum(axis=1)


def optimal_f(
    returns: pd.Series,
    annual_vol: pd.Series,
    rf_returns: pd.Series | None = None,
    max_leverage: float | None = None,
    grid_step: float = 0.001,
) -> OptimalFResult:
    """Find Vince's optimal f by a grid search over (0, 1], refined around the best point.

    returns:      daily strategy returns (unlevered)
    annual_vol:   annualised vol forecast for each day, already shifted (no look-ahead)
    rf_returns:   daily cash returns paid/earned on (1 - leverage); None = free leverage
    max_leverage: the overlay's leverage cap; None = uncapped (classic Vince)
    """
    frame = standardised_excess_returns(returns, annual_vol, rf_returns)
    if frame.empty:
        raise ValueError("No overlapping returns and vol forecasts to optimise over.")
    bl = float(frame["X"].min())
    if bl >= 0:
        raise ValueError("No losing days: optimal f is unbounded.")

    fs = np.arange(grid_step, 1.0 + grid_step / 2, grid_step)
    twr = _log_twr(fs, frame, bl, max_leverage)
    best = int(np.argmax(twr))
    lo, hi = fs[max(best - 1, 0)], fs[min(best + 1, len(fs) - 1)]
    fine = np.linspace(lo, hi, 201)
    fine_twr = _log_twr(fine, frame, bl, max_leverage)
    best_fine = int(np.argmax(fine_twr))
    f = float(fine[best_fine])

    years = len(frame) / TRADING_DAYS
    log_growth = float(fine_twr[best_fine]) / years
    G = f / abs(bl)
    return OptimalFResult(
        f=f,
        worst_loss=bl,
        worst_loss_date=frame["X"].idxmin(),
        G=G,
        annual_vol_target=G * math.sqrt(TRADING_DAYS),
        log_growth=log_growth,
        cagr=math.exp(log_growth) - 1.0,
        max_leverage=max_leverage,
    )


def format_optimal_f(result: OptimalFResult, label: str) -> str:
    cap = "none" if result.max_leverage is None else f"{result.max_leverage:g}x"
    return "\n".join(
        [
            f"{label} (leverage cap: {cap})",
            f"  optimal f:            {result.f:.4f}",
            f"  worst loss (BL):      {result.worst_loss:.3f} vol units on {result.worst_loss_date.date()}",
            f"  G = f / |BL|:         {result.G:.5f} daily",
            f"  full-f vol target:    {result.annual_vol_target:.3f}  (half: {result.annual_vol_target / 2:.3f})",
            f"  CAGR at full f:       {result.cagr:.3f}",
        ]
    )
