"""Cloud spend forecasting with Holt-Winters exponential smoothing.

Daily spend has a growth trend and a strong weekly cycle (weekends are cheaper),
so the model uses an additive trend and a multiplicative 7-day season. Accuracy
is measured on a holdout window and compared with a seasonal-naive baseline
(same weekday last week), which is the bar any forecast has to beat.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing


def daily_total(df: pd.DataFrame, cost_col: str = "BilledCost") -> pd.Series:
    s = df.groupby("ChargePeriodStart")[cost_col].sum().sort_index()
    s.index = pd.DatetimeIndex(s.index).to_period("D").to_timestamp()
    return s.asfreq("D").fillna(0.0)


def mape(actual: np.ndarray, predicted: np.ndarray) -> float:
    actual, predicted = np.asarray(actual, float), np.asarray(predicted, float)
    mask = actual != 0
    return float(np.mean(np.abs((actual[mask] - predicted[mask]) / actual[mask])) * 100)


def _fit(series: pd.Series):
    model = ExponentialSmoothing(
        series,
        trend="add",
        damped_trend=True,
        seasonal="mul",
        seasonal_periods=7,
        initialization_method="estimated",
    )
    return model.fit(optimized=True)


@dataclass
class BacktestResult:
    holdout_days: int
    model_mape: float
    naive_mape: float
    actual: pd.Series
    predicted: pd.Series

    @property
    def accuracy(self) -> float:
        return 100.0 - self.model_mape

    @property
    def improvement_vs_naive(self) -> float:
        """Relative error reduction against the seasonal-naive baseline, in %."""
        return (self.naive_mape - self.model_mape) / self.naive_mape * 100


def backtest(series: pd.Series, holdout_days: int = 60) -> BacktestResult:
    train, test = series.iloc[:-holdout_days], series.iloc[-holdout_days:]
    fit = _fit(train)
    pred = pd.Series(fit.forecast(holdout_days).to_numpy(), index=test.index)
    # Seasonal naive: repeat the last observed week across the holdout.
    last_week = train.iloc[-7:].to_numpy()
    naive = np.resize(last_week, holdout_days)
    return BacktestResult(holdout_days, mape(test, pred), mape(test, naive), test, pred)


def forecast(series: pd.Series, horizon_days: int = 90, z: float = 1.645) -> pd.DataFrame:
    """Forecast with a 90% band built from in-sample residual spread."""
    fit = _fit(series)
    future = fit.forecast(horizon_days)
    resid_pct = (series - fit.fittedvalues) / fit.fittedvalues
    spread = float(np.nanstd(resid_pct.iloc[-90:]))
    steps = np.sqrt(np.arange(1, horizon_days + 1) / 7.0).clip(min=1.0)
    out = pd.DataFrame({"forecast": future.to_numpy()}, index=future.index)
    out["lower"] = out["forecast"] * (1 - z * spread * steps)
    out["upper"] = out["forecast"] * (1 + z * spread * steps)
    return out


def month_end_projection(series: pd.Series) -> dict:
    """Month-to-date actuals plus forecast for the rest of the current month."""
    last_day = series.index.max()
    month_start = last_day.replace(day=1)
    month_end = month_start + pd.offsets.MonthEnd(0)
    mtd = float(series.loc[month_start:last_day].sum())
    remaining = (month_end - last_day).days
    rest = float(forecast(series, max(remaining, 1))["forecast"].iloc[:remaining].sum()) if remaining else 0.0
    prev_month_start = month_start - pd.offsets.MonthBegin(1)
    prev_total = float(series.loc[prev_month_start:month_start - pd.Timedelta(days=1)].sum())
    projected = mtd + rest
    return {
        "month": month_start.strftime("%B %Y"),
        "mtd": mtd,
        "projected_total": projected,
        "previous_month_total": prev_total,
        "change_vs_previous_pct": (projected - prev_total) / prev_total * 100 if prev_total else float("nan"),
    }
