# Cloud Cost Copilot

A Streamlit app for Product Finance teams. It forecasts cloud spend, flags cost anomalies by service and team, and writes the executive summary for a quarterly business review (QBR) with an LLM that is only allowed to use numbers the code computed.

It reads billing data in the [FinOps FOCUS](https://focus.finops.org/) format, so the same pipeline runs on a real AWS, Azure or GCP FOCUS export. It also works out of the box on a simulated 18-month dataset with known anomalies injected, so every metric below can be checked.

## Results on the simulated dataset

`python -m src.evaluate` reproduces these. The dataset covers 540 days, 56,700 billing rows and $7.75M of spend across 7 services, 5 teams and 3 providers.

| What | Result |
| --- | --- |
| Spend forecast (Holt-Winters, 60-day holdout) | MAPE 2.6% (97.4% accuracy), 21% less error than a seasonal-naive baseline |
| Anomaly detection (robust same-weekday baseline) | Caught 48 of 50 injected anomalies with 100% precision (F1 0.98) |
| Anomaly detection (scikit-learn IsolationForest, for comparison) | Caught 50 of 50, but 60% precision (F1 0.75) |
| Excess spend surfaced | $41,329 above expected spend across 48 anomalous service-days |

The robust baseline beats IsolationForest because cost data has a strong weekly cycle. Comparing each day with the same weekday in previous weeks removes that cycle before scoring, and requiring a minimum dollar excess keeps tiny series from raising alerts.

## What the app does

- **KPIs**: month-to-date spend, projected month-end total vs last month, anomalies in the last 30 days, backtest accuracy.
- **Executive summary**: computes a JSON fact pack (projection, top anomalies with dollar impact and owning team, fastest-growing service) and sends it to Claude with a prompt that forbids any number not in the pack. Without an API key, a template writes the same summary.
- **Forecast**: 90-day forecast with a 90% band, and the backtest against the naive baseline.
- **Anomalies**: every flagged service-day with actual, expected and excess cost. Sensitivity is adjustable in the sidebar.
- **Breakdown**: last 90 days by team and service, and 30-day growth by service.
- Filters by team, service and provider apply to everything.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m src.generate_data      # writes data/cloud_billing_focus.csv
python -m src.evaluate           # prints the metrics above
streamlit run app.py
```

Optional: copy `.streamlit/secrets.example.toml` to `.streamlit/secrets.toml` and add an `ANTHROPIC_API_KEY` for LLM summaries.

## Run it on Snowflake

1. Start a free Snowflake trial and run `sql/01_setup.sql` in a worksheet.
2. Upload `data/cloud_billing_focus.csv` to `@billing_stage` (Snowsight: Data > Add Data) and run the `copy into` line.
3. Add the `[connections.snowflake]` block to `.streamlit/secrets.toml`. The app then reads from Snowflake instead of the CSV.

The SQL also builds three reporting views: daily cost by service and team, month-over-month trend (`lag`, `ratio_to_report`, `rank`), and a same-weekday baseline for a SQL-only anomaly screen.

## Deploy

Push to GitHub, then deploy on [Streamlit Community Cloud](https://streamlit.io/cloud) (free): pick the repo, set `app.py` as the entry point, and paste your secrets in the app settings. Or create it as a Streamlit app inside Snowflake (Projects > Streamlit).

## Project layout

```
app.py                  Streamlit app
src/generate_data.py    simulated FOCUS billing data + injected anomaly labels
src/forecast.py         Holt-Winters forecast, backtest, month-end projection
src/anomaly.py          robust baseline detector, IsolationForest, scoring
src/insights.py         fact pack, prompt, Claude call, template fallback
src/data_source.py      Snowflake or CSV loader
src/evaluate.py         reproduces the results table
sql/01_setup.sql        Snowflake tables, stage and reporting views
```
