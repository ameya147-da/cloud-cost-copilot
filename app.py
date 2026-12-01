"""Cloud Cost Copilot: forecast cloud spend, flag cost anomalies, and write the
executive summary for a quarterly business review.

Run locally:  streamlit run app.py
"""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src import anomaly, data_source, forecast, insights

st.set_page_config(page_title="Cloud Cost Copilot", page_icon=":material/savings:", layout="wide")

df_all, source = data_source.load()

# ---- Filters --------------------------------------------------------------
with st.sidebar:
    st.header("Filters")
    teams = st.multiselect("Team", sorted(df_all["SubAccountName"].unique()))
    services = st.multiselect("Service", sorted(df_all["ServiceName"].unique()))
    providers = st.multiselect("Provider", sorted(df_all["ProviderName"].unique()))
    st.divider()
    st.subheader("Anomaly sensitivity")
    z_threshold = st.slider("Score threshold", 3.0, 8.0, 5.0, 0.5, help="Robust z-score of actual vs expected.")
    min_excess = st.number_input("Minimum excess spend ($)", 0, 5000, 150, 50)
    st.caption(f"Data source: {source}")

df = df_all
if teams:
    df = df[df["SubAccountName"].isin(teams)]
if services:
    df = df[df["ServiceName"].isin(services)]
if providers:
    df = df[df["ProviderName"].isin(providers)]
if df.empty:
    st.warning("No spend matches these filters.")
    st.stop()


@st.cache_data(show_spinner="Scoring anomalies...")
def scored_for(frame: pd.DataFrame, z: float, excess: float) -> pd.DataFrame:
    return anomaly.score(frame, z_threshold=z, min_excess=excess)


@st.cache_data(show_spinner="Fitting forecast...")
def forecast_for(series: pd.Series) -> tuple[pd.DataFrame, forecast.BacktestResult, dict]:
    return forecast.forecast(series, 90), forecast.backtest(series, 60), forecast.month_end_projection(series)


total = forecast.daily_total(df)
fc, bt, proj = forecast_for(total)
scored = scored_for(df, z_threshold, min_excess)
anoms = anomaly.anomaly_table(scored)
last_day = total.index.max()
recent_anoms = anoms[anoms["Date"] > last_day - pd.Timedelta(days=30)]

# ---- Header and KPIs --------------------------------------------------------
st.title("Cloud Cost Copilot")
st.caption(f"Spend through {last_day:%b %d, %Y}. Forecast, anomaly detection and an executive summary for QBR prep.")

k1, k2, k3, k4 = st.columns(4)
k1.metric(f"{proj['month']} to date", f"${proj['mtd']:,.0f}")
k2.metric("Projected month total", f"${proj['projected_total']:,.0f}",
          f"{proj['change_vs_previous_pct']:+.1f}% vs last month", delta_color="inverse")
k3.metric("Anomalies, last 30 days", len(recent_anoms),
          f"${recent_anoms['Excess ($)'].sum():,.0f} excess", delta_color="off")
k4.metric("Forecast accuracy (60-day backtest)", f"{bt.accuracy:.1f}%",
          f"{bt.improvement_vs_naive:.0f}% less error than naive", delta_color="off")

tab_summary, tab_forecast, tab_anoms, tab_breakdown = st.tabs(["Executive summary", "Forecast", "Anomalies", "Breakdown"])

# ---- Executive summary --------------------------------------------------------
with tab_summary:
    facts = insights.build_fact_pack(proj, recent_anoms, insights.service_growth(df))
    try:
        api_key = st.secrets.get("ANTHROPIC_API_KEY")
    except Exception:  # no secrets.toml
        api_key = None
    if st.button("Generate summary", type="primary") or "summary" not in st.session_state:
        st.session_state["summary"] = insights.llm_summary(facts, api_key=api_key)
    text, how = st.session_state["summary"]
    st.markdown(text)
    st.caption("Written by Claude from the computed facts below." if how == "claude"
               else "Template summary. Add ANTHROPIC_API_KEY to secrets for an LLM-written version.")
    with st.expander("Fact pack sent to the model"):
        st.json(facts)

# ---- Forecast ---------------------------------------------------------------
with tab_forecast:
    hist = total.iloc[-180:]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=fc.index, y=fc["upper"], line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=fc.index, y=fc["lower"], fill="tonexty", line=dict(width=0),
                             fillcolor="rgba(41,128,185,0.18)", name="90% band"))
    fig.add_trace(go.Scatter(x=hist.index, y=hist.values, name="Actual", line=dict(color="#34495e")))
    fig.add_trace(go.Scatter(x=fc.index, y=fc["forecast"], name="Forecast", line=dict(color="#2980b9", dash="dash")))
    fig.update_layout(height=420, yaxis_title="Daily spend ($)", margin=dict(t=10), hovermode="x unified")
    st.plotly_chart(fig, width="stretch")
    c1, c2 = st.columns(2)
    c1.metric("Next 90 days, forecast", f"${fc['forecast'].sum():,.0f}")
    c2.metric("Backtest MAPE (Holt-Winters vs seasonal naive)", f"{bt.model_mape:.1f}% vs {bt.naive_mape:.1f}%")

# ---- Anomalies ---------------------------------------------------------------
with tab_anoms:
    st.write(f"{len(anoms)} anomalous service-days found in the full history, "
             f"${anoms['Excess ($)'].sum():,.0f} above expected spend.")
    st.dataframe(
        anoms,
        hide_index=True,
        width="stretch",
        column_config={
            "Date": st.column_config.DateColumn(format="YYYY-MM-DD"),
            "Actual ($)": st.column_config.NumberColumn(format="$%.0f"),
            "Expected ($)": st.column_config.NumberColumn(format="$%.0f"),
            "Excess ($)": st.column_config.NumberColumn(format="$%.0f"),
            "Score": st.column_config.NumberColumn(format="%.1f"),
        },
    )

# ---- Breakdown ---------------------------------------------------------------
with tab_breakdown:
    recent = df[df["ChargePeriodStart"] > last_day - pd.Timedelta(days=90)]
    pivot = (recent.groupby(["SubAccountName", "ServiceName"])["BilledCost"].sum()
             .unstack(fill_value=0).round(0))
    pivot["Total"] = pivot.sum(axis=1)
    st.subheader("Last 90 days by team and service ($)")
    st.dataframe(pivot.sort_values("Total", ascending=False), width="stretch")
    growth = insights.service_growth(df)
    st.subheader("Service growth, last 30 days vs prior 30")
    st.bar_chart(growth.set_index("ServiceName")["growth_pct"], horizontal=True)
