

import pandas as pd
from modules.income import income_analysis
from modules.workload import workload_analysis
from modules.sentiment import sentiment_analysis


DMN_RULES = [
    {
        "id":        "R1",
        "label":     "Income Volatility",
        "metric":    "Coefficient of Variation",
        "threshold": "> 40 %",
        "weight":    40,
        "icon":      "💰",
    },
    {
        "id":        "R2",
        "label":     "Workload Intensity",
        "metric":    "Avg Trip Duration",
        "threshold": "> 25 min",
        "weight":    20,
        "icon":      "⏱",
    },
    {
        "id":        "R3",
        "label":     "Workforce Morale",
        "metric":    "Negative vs Positive sentiment",
        "threshold": "Negative > Positive",
        "weight":    30,
        "icon":      "😟",
    },
    {
        "id":        "R4",
        "label":     "Long Working Days",
        "metric":    "Days > 8 hours worked",
        "threshold": "> 10 % of working days",
        "weight":    10,
        "icon":      "🕐",
    },
]


def decision(df: pd.DataFrame) -> dict:
    income    = income_analysis(df)
    workload  = workload_analysis(df)
    sentiment = sentiment_analysis(df)

    # ── Evaluate each DMN rule ────────────────────────────────────────────────
    cv_ratio  = income["cv"] / 100   # convert % back to ratio

    total_days  = max(workload.get("total_sessions", 1), 1)
    long_ratio  = workload.get("long_days_count", 0) / total_days

    rules = []

    # R1 — Income Volatility
    r1 = cv_ratio > 0.40
    rules.append({**DMN_RULES[0],
        "triggered": r1,
        "actual":    f"CV = {income['cv']}%",
        "points":    DMN_RULES[0]["weight"] if r1 else 0,
    })

    # R2 — Workload Intensity
    r2 = workload["avg_duration"] > 25
    rules.append({**DMN_RULES[1],
        "triggered": r2,
        "actual":    f"Avg = {workload['avg_duration']} min",
        "points":    DMN_RULES[1]["weight"] if r2 else 0,
    })

    # R3 — Workforce Morale
    r3 = sentiment["Negative"] > sentiment["Positive"]
    rules.append({**DMN_RULES[2],
        "triggered": r3,
        "actual":    f"Neg={sentiment['Negative']} vs Pos={sentiment['Positive']}",
        "points":    DMN_RULES[2]["weight"] if r3 else 0,
    })

    # R4 — Long Working Days
    r4 = long_ratio > 0.10
    rules.append({**DMN_RULES[3],
        "triggered": r4,
        "actual":    f"{workload.get('long_days_count',0)} long days ({long_ratio*100:.1f}%)",
        "points":    DMN_RULES[3]["weight"] if r4 else 0,
    })

    risk_score = sum(r["points"] for r in rules)
    reasons    = [r["label"] + ": " + r["actual"] for r in rules if r["triggered"]]

    risk_level = "Low"
    if risk_score >= 70:   risk_level = "High"
    elif risk_score >= 40: risk_level = "Medium"

    # Risk score gauge data (for Chart.js doughnut)
    gauge_remaining = max(0, 100 - risk_score)

    return {
        "risk":            risk_level,
        "score":           risk_score,
        "gauge_remaining": gauge_remaining,
        "reasons":         reasons,
        "rules":           rules,
        "income":          income,
        "workload":        workload,
        "sentiment":       sentiment,
    }
