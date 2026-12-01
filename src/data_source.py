"""Load billing data from Snowflake when configured, otherwise from the local CSV.

Snowflake: add a [connections.snowflake] block to .streamlit/secrets.toml
(see secrets.example.toml) and load sql/01_setup.sql first.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

CSV_PATH = Path(__file__).resolve().parent.parent / "data" / "cloud_billing_focus.csv"

QUERY = """
select charge_period_start as "ChargePeriodStart",
       provider_name       as "ProviderName",
       service_name        as "ServiceName",
       service_category    as "ServiceCategory",
       sub_account_name    as "SubAccountName",
       billed_cost         as "BilledCost",
       effective_cost      as "EffectiveCost"
from cloud_billing_focus
"""


def snowflake_configured() -> bool:
    try:
        return "snowflake" in st.secrets.get("connections", {})
    except Exception:
        return False


@st.cache_data(ttl=3600, show_spinner="Loading billing data...")
def load() -> tuple[pd.DataFrame, str]:
    if snowflake_configured():
        conn = st.connection("snowflake")
        df = conn.query(QUERY, ttl=3600)
        source = "Snowflake"
    else:
        if not CSV_PATH.exists():
            from src.generate_data import generate

            CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
            data, labels = generate()
            data.to_csv(CSV_PATH, index=False)
            labels.to_csv(CSV_PATH.parent / "injected_anomalies.csv", index=False)
        df = pd.read_csv(CSV_PATH)
        source = "local CSV (simulated FOCUS export)"
    df["ChargePeriodStart"] = pd.to_datetime(df["ChargePeriodStart"])
    return df, source
