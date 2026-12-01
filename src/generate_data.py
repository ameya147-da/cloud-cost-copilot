"""Generate a simulated daily cloud billing dataset.

Columns follow the FinOps FOCUS specification naming (ChargePeriodStart,
ServiceName, ServiceCategory, BilledCost, ...), so the same pipeline works on
a real FOCUS export from AWS, Azure or GCP.

Known cost anomalies are injected and written to a separate label file, so the
anomaly detector can be scored against ground truth.

Usage:
    python -m src.generate_data --days 540 --seed 7
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

SERVICES = {
    # ServiceName: (ServiceCategory, base daily cost USD, annual growth)
    "Compute Warehouse": ("Compute", 4200.0, 0.35),
    "Object Storage": ("Storage", 1100.0, 0.25),
    "Kubernetes Engine": ("Compute", 2600.0, 0.30),
    "Managed Database": ("Databases", 1500.0, 0.15),
    "Data Transfer": ("Networking", 650.0, 0.20),
    "ML Training GPUs": ("AI and Machine Learning", 1800.0, 0.60),
    "Logging and Monitoring": ("Management and Governance", 420.0, 0.10),
}

TEAMS = {
    # SubAccountName (team): share of each service's spend
    "Query Engine": 0.34,
    "Storage Platform": 0.22,
    "Data Sharing": 0.16,
    "Cortex AI": 0.18,
    "Developer Tools": 0.10,
}

PROVIDERS = ["AWS", "Azure", "GCP"]
PROVIDER_SPLIT = [0.62, 0.23, 0.15]


def generate(days: int = 540, seed: int = 7, end: str = "2026-11-20") -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    dates = pd.date_range(end=pd.Timestamp(end), periods=days, freq="D")
    t = np.arange(days) / 365.0
    weekday = dates.dayofweek.to_numpy()
    weekly = np.where(weekday >= 5, 0.78, 1.0)  # weekends are cheaper
    month_end = np.where(dates.is_month_end, 1.06, 1.0)  # batch jobs at month end

    rows = []
    for service, (category, base, growth) in SERVICES.items():
        trend = base * (1 + growth) ** t
        for team, share in TEAMS.items():
            team_noise = rng.normal(1.0, 0.05, size=days)
            cost = trend * share * weekly * month_end * team_noise
            for provider, p_share in zip(PROVIDERS, PROVIDER_SPLIT):
                rows.append(
                    pd.DataFrame(
                        {
                            "ChargePeriodStart": dates,
                            "ProviderName": provider,
                            "ServiceName": service,
                            "ServiceCategory": category,
                            "SubAccountName": team,
                            "BilledCost": cost * p_share * rng.normal(1.0, 0.03, size=days),
                        }
                    )
                )
    df = pd.concat(rows, ignore_index=True)

    # Inject anomalies on (date, service, team): runaway jobs, misconfigured
    # autoscaling, forgotten GPU clusters. Multipliers from 1.6x to 4x.
    labels = []
    series_keys = [(s, tm) for s in SERVICES for tm in TEAMS]
    older = rng.choice(np.arange(30, days - 30), size=21, replace=False)
    recent = rng.choice(np.arange(days - 28, days - 1), size=3, replace=False)  # keep the last 30 days interesting
    chosen_days = np.concatenate([older, recent])
    for d_idx in chosen_days:
        service, team = series_keys[rng.integers(len(series_keys))]
        mult = float(rng.uniform(1.6, 4.0))
        duration = int(rng.integers(1, 4))  # 1 to 3 days
        for k in range(duration):
            if d_idx + k >= days:
                break
            day = dates[d_idx + k]
            mask = (df["ChargePeriodStart"] == day) & (df["ServiceName"] == service) & (df["SubAccountName"] == team)
            df.loc[mask, "BilledCost"] *= mult
            labels.append({"ChargePeriodStart": day, "ServiceName": service, "SubAccountName": team, "multiplier": round(mult, 2)})

    df["BilledCost"] = df["BilledCost"].round(2)
    df["EffectiveCost"] = (df["BilledCost"] * 0.88).round(2)  # after commitment discounts
    df["BillingCurrency"] = "USD"
    labels_df = pd.DataFrame(labels).drop_duplicates(["ChargePeriodStart", "ServiceName", "SubAccountName"])
    return df, labels_df


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--days", type=int, default=540)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--out", type=Path, default=Path("data"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    df, labels = generate(args.days, args.seed)
    df.to_csv(args.out / "cloud_billing_focus.csv", index=False)
    labels.to_csv(args.out / "injected_anomalies.csv", index=False)
    print(f"Wrote {len(df):,} billing rows and {len(labels)} labelled anomaly days to {args.out}/")


if __name__ == "__main__":
    main()
