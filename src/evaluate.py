"""Score the forecast and the anomaly detectors on the simulated dataset.

Usage:
    python -m src.generate_data
    python -m src.evaluate
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from src import anomaly, forecast


def main(data_dir: Path = Path("data")) -> dict:
    df = pd.read_csv(data_dir / "cloud_billing_focus.csv", parse_dates=["ChargePeriodStart"])
    labels = pd.read_csv(data_dir / "injected_anomalies.csv", parse_dates=["ChargePeriodStart"])

    total = forecast.daily_total(df)
    bt = forecast.backtest(total, holdout_days=60)

    scored = anomaly.score(df)
    robust = anomaly.precision_recall(scored["is_anomaly"], scored, labels)
    iso = anomaly.precision_recall(anomaly.isolation_forest_flags(scored), scored, labels)
    excess = scored.loc[scored["is_anomaly"], "excess_cost"].sum()

    print(f"Rows: {len(df):,} | days: {total.size} | total spend: ${total.sum():,.0f}")
    print(f"Forecast, {bt.holdout_days}-day holdout: MAPE {bt.model_mape:.1f}% "
          f"(accuracy {bt.accuracy:.1f}%) vs seasonal-naive MAPE {bt.naive_mape:.1f}% "
          f"-> {bt.improvement_vs_naive:.0f}% lower error")
    for name, r in (("Robust baseline", robust), ("IsolationForest", iso)):
        print(f"{name}: caught {r['caught']}/{r['true_anomalies']} | flagged {r['flagged']} | "
              f"precision {r['precision']:.0%} recall {r['recall']:.0%} F1 {r['f1']:.2f}")
    print(f"Excess spend flagged by robust baseline: ${excess:,.0f}")
    return {"backtest": bt, "robust": robust, "iso": iso, "excess": excess}


if __name__ == "__main__":
    main()
