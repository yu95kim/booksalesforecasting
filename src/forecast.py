from __future__ import annotations

import pandas as pd
from prophet import Prophet


def create_prophet_model() -> Prophet:
    return Prophet(
        growth="linear",
        yearly_seasonality=True,
        weekly_seasonality=False,
        daily_seasonality=False,
        seasonality_mode="additive",
    )


def _prepare_ts(ts: pd.DataFrame) -> pd.DataFrame:
    required_columns = {"ds", "y"}
    missing = required_columns.difference(ts.columns)
    if missing:
        raise ValueError(f"시계열에 필수 컬럼이 없습니다: {sorted(missing)}")

    prepared = ts[["ds", "y"]].copy()
    prepared["ds"] = pd.to_datetime(prepared["ds"], errors="coerce")
    prepared["y"] = pd.to_numeric(prepared["y"], errors="coerce")
    prepared = prepared.dropna(subset=["ds", "y"]).copy()
    prepared = (
        prepared.groupby("ds", as_index=False)["y"]
        .sum()
        .sort_values("ds")
        .reset_index(drop=True)
    )
    return prepared


def fit_model(ts: pd.DataFrame) -> Prophet:
    prepared = _prepare_ts(ts)
    if len(prepared) < 2:
        raise ValueError("Prophet 학습에 필요한 최소 데이터(2개 시점)가 부족합니다.")

    model = create_prophet_model()
    model.fit(prepared)
    return model


def predict_with_model(model: Prophet, periods: int = 12) -> pd.DataFrame:
    future = model.make_future_dataframe(periods=periods, freq="MS")
    forecast = model.predict(future)[["ds", "yhat", "yhat_lower", "yhat_upper"]]
    return forecast.sort_values("ds").reset_index(drop=True)


def fit_and_forecast(ts: pd.DataFrame, periods: int = 12) -> pd.DataFrame:
    model = fit_model(ts)
    return predict_with_model(model, periods=periods)


def split_future_forecast(ts: pd.DataFrame, forecast: pd.DataFrame) -> pd.DataFrame:
    prepared = _prepare_ts(ts)
    max_ds = prepared["ds"].max()
    return forecast.loc[forecast["ds"] > max_ds].copy().reset_index(drop=True)


def backtest_last_horizon(ts: pd.DataFrame, horizon: int = 6) -> dict[str, float]:
    prepared = _prepare_ts(ts)
    if len(prepared) <= horizon:
        raise ValueError("백테스트용 데이터가 부족합니다.")

    train_df = prepared.iloc[:-horizon].copy()
    test_df = prepared.iloc[-horizon:].copy()

    if len(train_df) < 2:
        raise ValueError("백테스트 학습 구간 데이터가 부족합니다.")

    model = fit_model(train_df)
    prediction = predict_with_model(model, periods=horizon)
    prediction = prediction[["ds", "yhat"]]

    merged = test_df.merge(prediction, on="ds", how="left").dropna(subset=["yhat"])
    if merged.empty:
        raise ValueError("백테스트 예측 결과가 비어 있습니다.")

    abs_error = (merged["y"] - merged["yhat"]).abs()
    mae = float(abs_error.mean())

    non_zero = merged["y"].abs() > 1e-12
    if non_zero.any():
        mape = float((abs_error[non_zero] / merged.loc[non_zero, "y"].abs()).mean() * 100)
    else:
        mape = float("nan")

    return {
        "mae": mae,
        "mape": mape,
        "train_size": float(len(train_df)),
        "test_size": float(len(merged)),
    }
