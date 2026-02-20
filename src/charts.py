from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go


def make_forecast_figure(
    actual_ts: pd.DataFrame, forecast_df: pd.DataFrame, title: str
) -> go.Figure:
    actual = actual_ts.copy().sort_values("ds")
    forecast = forecast_df.copy().sort_values("ds")
    cutoff = pd.to_datetime(actual["ds"]).max()
    future = forecast.loc[forecast["ds"] > cutoff].copy()

    figure = go.Figure()

    figure.add_trace(
        go.Scatter(
            x=actual["ds"],
            y=actual["y"],
            mode="lines+markers",
            name="실적",
            line={"color": "#1f77b4"},
        )
    )

    if not future.empty:
        figure.add_trace(
            go.Scatter(
                x=future["ds"],
                y=future["yhat_lower"],
                mode="lines",
                line={"width": 0},
                showlegend=False,
                hoverinfo="skip",
            )
        )
        figure.add_trace(
            go.Scatter(
                x=future["ds"],
                y=future["yhat_upper"],
                mode="lines",
                line={"width": 0},
                fill="tonexty",
                fillcolor="rgba(255,127,14,0.20)",
                name="예측 신뢰구간",
                hovertemplate="%{y:.2f}<extra>상한</extra>",
            )
        )
        figure.add_trace(
            go.Scatter(
                x=future["ds"],
                y=future["yhat"],
                mode="lines+markers",
                name="예측",
                line={"color": "#ff7f0e", "dash": "dash"},
            )
        )

    figure.update_layout(
        title=title,
        xaxis_title="월",
        yaxis_title="판매량",
        hovermode="x unified",
        legend_title="구분",
        margin={"l": 30, "r": 20, "t": 60, "b": 30},
    )

    return figure
