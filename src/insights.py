"""Executive summary generation.

All numbers are computed in Python first and passed to the LLM as a JSON "fact
pack". The prompt tells the model to use only those facts, so the summary
cannot invent figures. Without an API key, a deterministic template writes the
same summary, so the app always works.
"""
from __future__ import annotations

import json
import os

import pandas as pd

SYSTEM_PROMPT = """You are a finance analyst writing for engineering and finance leaders \
who review cloud spend each quarter.

Rules:
- Use ONLY the numbers in the fact pack. Never estimate, round differently or add figures.
- Lead with the single most important point for the budget owner.
- Then give at most 4 bullets: forecast vs last month, the largest anomalies with their \
dollar impact and owning team, the fastest-growing service, and one concrete next step.
- Plain language, no hype, under 160 words. Money as $12,345."""


def build_fact_pack(projection: dict, anomalies: pd.DataFrame, by_service: pd.DataFrame) -> dict:
    top = anomalies.sort_values("Excess ($)", ascending=False).head(3)
    return {
        "month": projection["month"],
        "month_to_date_spend": round(projection["mtd"]),
        "projected_month_total": round(projection["projected_total"]),
        "previous_month_total": round(projection["previous_month_total"]),
        "change_vs_previous_month_pct": round(projection["change_vs_previous_pct"], 1),
        "anomalies_last_30_days": int(len(anomalies)),
        "anomaly_excess_spend_last_30_days": round(float(anomalies["Excess ($)"].sum())),
        "top_anomalies": [
            {
                "date": r["Date"].strftime("%Y-%m-%d"),
                "service": r["Service"],
                "team": r["Team"],
                "excess_spend": round(r["Excess ($)"]),
                "times_expected": round(r["Actual ($)"] / r["Expected ($)"], 1),
            }
            for _, r in top.iterrows()
        ],
        "service_growth": [
            {"service": r["ServiceName"], "last_30_days": round(r["last_30"]), "growth_vs_prior_30_pct": round(r["growth_pct"], 1)}
            for _, r in by_service.iterrows()
        ],
    }


def service_growth(df: pd.DataFrame) -> pd.DataFrame:
    last = df["ChargePeriodStart"].max()
    cur = df[df["ChargePeriodStart"] > last - pd.Timedelta(days=30)]
    prev = df[(df["ChargePeriodStart"] <= last - pd.Timedelta(days=30)) & (df["ChargePeriodStart"] > last - pd.Timedelta(days=60))]
    out = pd.DataFrame({
        "last_30": cur.groupby("ServiceName")["BilledCost"].sum(),
        "prior_30": prev.groupby("ServiceName")["BilledCost"].sum(),
    }).reset_index()
    out["growth_pct"] = (out["last_30"] - out["prior_30"]) / out["prior_30"] * 100
    return out.sort_values("growth_pct", ascending=False)


def template_summary(f: dict) -> str:
    direction = "up" if f["change_vs_previous_month_pct"] >= 0 else "down"
    lines = [
        f"**{f['month']} is projected to close at ${f['projected_month_total']:,}, "
        f"{direction} {abs(f['change_vs_previous_month_pct']):.1f}% on last month (${f['previous_month_total']:,}).**",
        "",
        f"- Month to date: ${f['month_to_date_spend']:,}.",
        f"- {f['anomalies_last_30_days']} cost anomalies in the last 30 days added "
        f"${f['anomaly_excess_spend_last_30_days']:,} above expected spend.",
    ]
    for a in f["top_anomalies"]:
        lines.append(f"  - {a['date']}: {a['service']} ({a['team']}) ran {a['times_expected']}x expected, +${a['excess_spend']:,}.")
    g = f["service_growth"][0]
    lines.append(f"- Fastest growing: {g['service']}, +{g['growth_vs_prior_30_pct']}% vs the prior 30 days.")
    if f["top_anomalies"]:
        a = f["top_anomalies"][0]
        lines.append(f"- Next step: ask {a['team']} to review {a['service']} usage on {a['date']} and set a budget alert.")
    return "\n".join(lines)


def llm_summary(facts: dict, api_key: str | None = None, model: str | None = None) -> tuple[str, str]:
    """Return (summary, source). Falls back to the template if no key or on error."""
    api_key = api_key or os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        return template_summary(facts), "template"
    try:
        import anthropic

        client = anthropic.Anthropic(api_key=api_key)
        msg = client.messages.create(
            model=model or os.getenv("CLAUDE_MODEL", "claude-sonnet-5-5"),
            max_tokens=500,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": "Fact pack:\n" + json.dumps(facts, indent=2)}],
        )
        return msg.content[0].text, "claude"
    except Exception as exc:  # network, auth, model name
        return template_summary(facts) + f"\n\n_(LLM unavailable: {type(exc).__name__}; showing template summary.)_", "template"
