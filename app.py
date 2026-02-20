from __future__ import annotations

from io import StringIO
from pathlib import Path

import pandas as pd
import streamlit as st

from src.charts import make_forecast_figure
from src.data_loader import (
    build_aggregate_ts,
    build_book_ts,
    get_data_last_updated,
    list_books,
    load_and_normalize,
)
from src.forecast import (
    backtest_last_horizon,
    fit_and_forecast,
    fit_model,
    predict_with_model,
    split_future_forecast,
)

DATA_DIR = Path(__file__).parent / "Data"
MIN_BOOK_POINTS = 18
BACKTEST_HORIZON = 6


def ts_to_cache_key(ts: pd.DataFrame) -> str:
    cache_df = ts[["ds", "y"]].copy()
    cache_df["ds"] = pd.to_datetime(cache_df["ds"]).dt.strftime("%Y-%m-%d")
    return cache_df.to_json(orient="records", force_ascii=False)


def cache_key_to_ts(cache_key: str) -> pd.DataFrame:
    df = pd.read_json(StringIO(cache_key), orient="records")
    df["ds"] = pd.to_datetime(df["ds"])
    df["y"] = pd.to_numeric(df["y"], errors="coerce")
    return df.dropna(subset=["ds", "y"]).sort_values("ds").reset_index(drop=True)


@st.cache_data(show_spinner=False)
def load_data_cached(data_dir: str) -> pd.DataFrame:
    return load_and_normalize(data_dir)


@st.cache_resource(show_spinner=False)
def get_aggregate_model_cached(ts_cache_key: str):
    ts = cache_key_to_ts(ts_cache_key)
    return fit_model(ts)


@st.cache_data(show_spinner=False)
def get_backtest_cached(ts_cache_key: str, horizon: int) -> dict[str, float]:
    ts = cache_key_to_ts(ts_cache_key)
    return backtest_last_horizon(ts, horizon=horizon)


@st.cache_data(show_spinner=False, max_entries=5)
def get_book_forecast_cached(
    ts_cache_key: str, periods: int, horizon: int
) -> tuple[pd.DataFrame, dict[str, float]]:
    ts = cache_key_to_ts(ts_cache_key)
    forecast = fit_and_forecast(ts, periods=periods)
    metrics = backtest_last_horizon(ts, horizon=horizon)
    return forecast, metrics


def format_metric(value: float | None, is_percent: bool = False) -> str:
    if value is None or pd.isna(value):
        return "N/A"
    if is_percent:
        return f"{value:,.2f}%"
    return f"{value:,.2f}"


def format_future_table(future_df: pd.DataFrame) -> pd.DataFrame:
    table = future_df.copy()
    table["월"] = pd.to_datetime(table["ds"]).dt.strftime("%Y-%m")
    table = table[["월", "yhat", "yhat_lower", "yhat_upper"]]
    table = table.rename(
        columns={
            "yhat": "예측값",
            "yhat_lower": "하한",
            "yhat_upper": "상한",
        }
    )
    for column in ["예측값", "하한", "상한"]:
        table[column] = table[column].round(2)
    return table


def render_data_header(aggregate_ts: pd.DataFrame, data_dir: Path) -> None:
    min_ds = pd.to_datetime(aggregate_ts["ds"]).min().strftime("%Y-%m")
    max_ds = pd.to_datetime(aggregate_ts["ds"]).max().strftime("%Y-%m")
    last_updated = get_data_last_updated(data_dir)

    if last_updated is None:
        updated_text = "알 수 없음"
    else:
        updated_text = last_updated.strftime("%Y-%m-%d %H:%M:%S")

    st.caption(f"데이터 기준 기간: {min_ds} ~ {max_ds} | 마지막 갱신 시각: {updated_text}")


def render_results(
    title: str,
    ts: pd.DataFrame,
    forecast: pd.DataFrame,
    metrics: dict[str, float],
    periods: int,
) -> None:
    st.subheader(title)
    figure = make_forecast_figure(ts, forecast, title=f"{title} 월별 판매 예측")
    st.plotly_chart(figure, use_container_width=True)

    future_df = split_future_forecast(ts, forecast).head(periods)

    col1, col2, col3 = st.columns(3)
    col1.metric("학습 데이터 길이", f"{len(ts)}개월")
    col2.metric(
        f"MAE (최근 {BACKTEST_HORIZON}개월)", format_metric(metrics.get("mae"))
    )
    col3.metric(
        f"MAPE (최근 {BACKTEST_HORIZON}개월)",
        format_metric(metrics.get("mape"), is_percent=True),
    )

    st.markdown("### 향후 예측값")
    st.dataframe(format_future_table(future_df), use_container_width=True)


def run() -> None:
    st.set_page_config(page_title="도서 판매 예측 파일럿", layout="wide")
    st.title("도서 판매 예측 파일럿")

    try:
        normalized_df = load_data_cached(str(DATA_DIR))
    except Exception as exc:
        st.error("데이터 로드 중 오류가 발생했습니다. Data 폴더의 CSV 형식을 확인해 주세요.")
        st.exception(exc)
        st.stop()

    if normalized_df.empty:
        st.error("학습 가능한 데이터가 없습니다. CSV 내용을 확인해 주세요.")
        st.stop()

    aggregate_ts = build_aggregate_ts(normalized_df)
    if aggregate_ts.empty:
        st.error("전체 시계열이 비어 있습니다. 데이터 정합성을 확인해 주세요.")
        st.stop()

    render_data_header(aggregate_ts, DATA_DIR)

    st.sidebar.header("설정")
    periods = st.sidebar.selectbox("예측 개월 수", options=[6, 12, 18], index=1)
    target = st.sidebar.radio("예측 대상", options=["전체", "도서별"], index=0)

    if target == "전체":
        ts = aggregate_ts
        ts_key = ts_to_cache_key(ts)
        try:
            with st.spinner("전체 모델을 학습하는 중입니다..."):
                model = get_aggregate_model_cached(ts_key)
                forecast = predict_with_model(model, periods=periods)
            metrics = get_backtest_cached(ts_key, BACKTEST_HORIZON)
        except Exception as exc:
            st.error("전체 예측 계산 중 오류가 발생했습니다.")
            st.exception(exc)
            st.stop()

        render_results("전체 판매", ts, forecast, metrics, periods)
        return

    books = list_books(normalized_df)
    if books.empty:
        st.warning("도서별로 표시할 데이터가 없습니다.")
        st.stop()

    book_labels = {
        row["도서코드"]: f"{row['도서코드']} - {row['도서명']}"
        for _, row in books.iterrows()
    }

    selected_code = st.sidebar.selectbox(
        "도서 선택",
        options=books["도서코드"].tolist(),
        format_func=lambda code: book_labels.get(code, code),
    )
    selected_name = book_labels.get(selected_code, selected_code)

    ts = build_book_ts(normalized_df, selected_code)
    if len(ts) < MIN_BOOK_POINTS:
        st.warning(
            f"{selected_name}: 학습 데이터가 {MIN_BOOK_POINTS}개월 미만이라 예측을 제공하지 않습니다."
        )
        st.markdown("### 실제 판매 이력")
        history_table = ts.copy()
        history_table["월"] = pd.to_datetime(history_table["ds"]).dt.strftime("%Y-%m")
        history_table = history_table[["월", "y"]].rename(columns={"y": "판매량"})
        st.dataframe(history_table, use_container_width=True)
        st.stop()

    ts_key = ts_to_cache_key(ts)
    try:
        with st.spinner("도서별 모델을 학습하는 중입니다..."):
            forecast, metrics = get_book_forecast_cached(
                ts_key, periods=periods, horizon=BACKTEST_HORIZON
            )
    except Exception as exc:
        st.error("도서별 예측 계산 중 오류가 발생했습니다.")
        st.exception(exc)
        st.stop()

    render_results(selected_name, ts, forecast, metrics, periods)


if __name__ == "__main__":
    run()
