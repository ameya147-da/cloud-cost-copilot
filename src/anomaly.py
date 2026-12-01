"""Cost anomaly detection per (service, team) daily series.

Primary method (robust baseline):
    expected cost = median of the same weekday over the previous 4 weeks,
    score = robust z-score of log(actual / expected), using a rolling MAD.
    A day is flagged when the z-score and the dollar excess both clear thresholds,
    so tiny series do not raise alerts over a few dollars.

Comparison method: scikit-learn IsolationForest on engineered features
(log ratio to baseline, day of week, 7-day change). Both are scored against the
injected ground-truth labels in evaluate.py.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

KEYS = ["ServiceName", "SubAccountName"]


def series_frame(df: pd.DataFrame, cost_col: str = "BilledCost") -> pd.DataFrame:
    g = df.groupby(["ChargePeriodStart", *KEYS], as_index=False)[cost_col].sum()
    g = g.rename(columns={cost_col: "cost"}).sort_values([*KEYS, "ChargePeriodStart"])
    g["ChargePeriodStart"] = pd.to_datetime(g["ChargePeriodStart"])
    return g.reset_index(drop=True)


def _baseline(group: pd.DataFrame) -> pd.DataFrame:
    group = group.copy()
    group["dow"] = group["ChargePeriodStart"].dt.dayofweek
    # Same weekday, previous 4 weeks, excluding today.
    group["expected"] = group.groupby("dow")["cost"].transform(
        lambda s: s.shift(1).rolling(4, min_periods=3).median()
    )
    group["log_ratio"] = np.log(group["cost"] / group["expected"])
    med = group["log_ratio"].shift(1).rolling(56, min_periods=21).median()
    mad = (group["log_ratio"] - med).abs().shift(1).rolling(56, min_periods=21).median()
    group["z"] = (group["log_ratio"] - med) / (1.4826 * mad.replace(0, np.nan))
    group["excess_cost"] = (group["cost"] - group["expected"]).clip(lower=0)
    group["chg_7d"] = group["cost"].pct_change(7)
    return group


def score(df: pd.DataFrame, z_threshold: float = 5.0, min_excess: float = 150.0) -> pd.DataFrame:
    frame = series_frame(df)
    scored = pd.concat([_baseline(g) for _, g in frame.groupby(KEYS, sort=False)])
    scored["is_anomaly"] = (scored["z"] > z_threshold) & (scored["excess_cost"] > min_excess)
    return scored.reset_index(drop=True)


def isolation_forest_flags(scored: pd.DataFrame, contamination: float = 0.006, seed: int = 0) -> pd.Series:
    feats = scored[["log_ratio", "dow", "chg_7d"]].replace([np.inf, -np.inf], np.nan)
    valid = feats.notna().all(axis=1)
    model = IsolationForest(n_estimators=300, contamination=contamination, random_state=seed)
    flags = pd.Series(False, index=scored.index)
    pred = model.fit_predict(feats[valid])
    # Only upward spikes are cost anomalies.
    flags.loc[valid] = (pred == -1) & (feats.loc[valid, "log_ratio"] > 0)
    return flags


def anomaly_table(scored: pd.DataFrame) -> pd.DataFrame:
    cols = ["ChargePeriodStart", *KEYS, "cost", "expected", "excess_cost", "z"]
    out = scored.loc[scored["is_anomaly"], cols].sort_values("ChargePeriodStart", ascending=False)
    return out.rename(
        columns={
            "ChargePeriodStart": "Date",
            "ServiceName": "Service",
            "SubAccountName": "Team",
            "cost": "Actual ($)",
            "expected": "Expected ($)",
            "excess_cost": "Excess ($)",
            "z": "Score",
        }
    )


def precision_recall(flags: pd.Series, scored: pd.DataFrame, labels: pd.DataFrame) -> dict:
    labels = labels.copy()
    labels["ChargePeriodStart"] = pd.to_datetime(labels["ChargePeriodStart"])
    truth_keys = set(map(tuple, labels[["ChargePeriodStart", *KEYS]].to_numpy()))
    flagged = scored.loc[flags, ["ChargePeriodStart", *KEYS]]
    flagged_keys = set(map(tuple, flagged.to_numpy()))
    tp = len(flagged_keys & truth_keys)
    precision = tp / len(flagged_keys) if flagged_keys else 0.0
    recall = tp / len(truth_keys) if truth_keys else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"flagged": len(flagged_keys), "true_anomalies": len(truth_keys), "caught": tp,
            "precision": precision, "recall": recall, "f1": f1}
