

import numpy as np
import pandas as pd
from modules.data_loader import build_daily


def income_analysis(df: pd.DataFrame) -> dict:
    series = df["total_amount"].dropna()

    if series.empty:
        return _empty()

    # ── Descriptive stats ──────────────────────────────────────
    mean   = float(np.mean(series))
    median = float(np.median(series))
    std    = float(np.std(series, ddof=1))
    var    = float(np.var(series, ddof=1))
    cv     = round(std / mean * 100, 2) if mean > 0 else 0  # Coefficient of Variation %

    # ── Daily time-series ──────────────────────────────────────
    daily = build_daily(df)

    # High/low risk periods: days where earnings deviate > 1 std from mean
    daily_mean = daily["daily_earnings"].mean()
    daily_std  = daily["daily_earnings"].std()
    high_risk = daily[daily["daily_earnings"] < daily_mean - daily_std]
    low_risk  = daily[daily["daily_earnings"] > daily_mean + daily_std]

    # Serialise for JSON (dates as strings)
    ts_labels    = daily["date"].dt.strftime("%Y-%m-%d").tolist()
    ts_daily     = [round(v, 2) for v in daily["daily_earnings"].tolist()]
    ts_rolling   = [round(v, 2) for v in daily["rolling_7d"].tolist()]
    ts_cv        = [round(v, 3) for v in daily["rolling_cv"].tolist()]

    return {
        # Descriptive
        "min":    round(float(np.min(series)), 2),
        "avg":    round(mean, 2),
        "median": round(median, 2),
        "max":    round(float(np.max(series)), 2),
        "std":    round(std, 2),
        "var":    round(var, 2),
        "cv":     cv,                    # Coefficient of Variation (%)
        "p25":    round(float(np.percentile(series, 25)), 2),
        "p75":    round(float(np.percentile(series, 75)), 2),
        # Time-series
        "ts_labels":  ts_labels,
        "ts_daily":   ts_daily,
        "ts_rolling": ts_rolling,
        "ts_cv":      ts_cv,
        # Risk periods (count + worst 5 dates)
        "high_risk_days": int(len(high_risk)),
        "high_risk_dates": high_risk["date"].dt.strftime("%Y-%m-%d").tolist()[:5],
        "low_risk_days":  int(len(low_risk)),
    }


def _empty():
    return {k: 0 for k in ["min","avg","median","max","std","var","cv","p25","p75",
                             "high_risk_days","low_risk_days"]}
