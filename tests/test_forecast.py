from __future__ import annotations

import pandas as pd
import pytest

pytest.importorskip("prophet")

from src.forecast import backtest_last_horizon, fit_and_forecast, split_future_forecast


def _build_sample_ts(points: int = 36) -> pd.DataFrame:
    ds = pd.date_range("2020-01-01", periods=points, freq="MS")
    y = [100 + idx * 1.5 for idx in range(points)]
    return pd.DataFrame({"ds": ds, "y": y})


def test_fit_and_forecast_returns_future_periods() -> None:
    ts = _build_sample_ts()
    forecast = fit_and_forecast(ts, periods=12)
    future = split_future_forecast(ts, forecast)

    assert len(future) == 12
    assert {"ds", "yhat", "yhat_lower", "yhat_upper"}.issubset(forecast.columns)


def test_backtest_metrics_exist() -> None:
    ts = _build_sample_ts()
    metrics = backtest_last_horizon(ts, horizon=6)

    assert "mae" in metrics
    assert "mape" in metrics
    assert metrics["mae"] >= 0
