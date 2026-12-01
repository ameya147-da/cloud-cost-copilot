-- Load the FOCUS-format billing data into Snowflake and build reporting views.
-- Run in a Snowflake worksheet (free trial works). Upload data/cloud_billing_focus.csv
-- to the stage with Snowsight (Data > Add Data) or `PUT file://... @billing_stage`.

create database if not exists finops;
create schema if not exists finops.cloud;
use schema finops.cloud;

create or replace table cloud_billing_focus (
    charge_period_start date,
    provider_name       varchar,
    service_name        varchar,
    service_category    varchar,
    sub_account_name    varchar,
    billed_cost         number(14, 2),
    effective_cost      number(14, 2),
    billing_currency    varchar(3)
);

create or replace stage billing_stage file_format = (type = csv skip_header = 1 field_optionally_enclosed_by = '"');

-- copy into cloud_billing_focus from @billing_stage/cloud_billing_focus.csv;

-- Daily spend per service and team, the grain the app and the anomaly detector use.
create or replace view daily_service_cost as
select charge_period_start,
       service_name,
       sub_account_name,
       sum(billed_cost)    as billed_cost,
       sum(effective_cost) as effective_cost
from cloud_billing_focus
group by 1, 2, 3;

-- Month-over-month spend by service with window functions.
create or replace view monthly_service_trend as
with monthly as (
    select date_trunc('month', charge_period_start) as month,
           service_name,
           sum(billed_cost) as billed_cost
    from cloud_billing_focus
    group by 1, 2
)
, with_prior as (
    select month,
           service_name,
           billed_cost,
           lag(billed_cost) over (partition by service_name order by month) as prior_month_cost,
           ratio_to_report(billed_cost) over (partition by month) * 100    as share_of_month_pct,
           rank() over (partition by month order by billed_cost desc)      as cost_rank
    from monthly
)
select *,
       div0(billed_cost - prior_month_cost, prior_month_cost) * 100 as mom_change_pct
from with_prior;

-- Same-weekday baseline in SQL: a quick anomaly screen that mirrors src/anomaly.py
-- (average of the same weekday over the previous 4 weeks).
create or replace view daily_cost_vs_baseline as
with baseline as (
    select d.*,
           avg(billed_cost) over (
               partition by service_name, sub_account_name, dayofweek(charge_period_start)
               order by charge_period_start
               rows between 4 preceding and 1 preceding
           ) as expected_cost
    from daily_service_cost d
)
select *,
       div0(billed_cost, expected_cost) as ratio_to_expected
from baseline;
