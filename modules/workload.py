

import numpy as np
import pandas as pd
from modules.data_loader import build_sessions

LONG_DAY_HOURS = 8.0   # threshold for "long working day"
DOW_LABELS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def workload_analysis(df: pd.DataFrame) -> dict:
    # ── Trip-level metrics ─────────────────────────────────────
    durations = df["duration_min"].dropna()
    peak_counts = df["pickup_hour"].value_counts().sort_index().to_dict()

    dow_counts_raw = df["dow"].value_counts().sort_index()
    dow_counts = {DOW_LABELS[k]: int(v) for k, v in dow_counts_raw.items()}

    # ── Heatmap: avg trips per (hour × day-of-week) ───────────
    heatmap = df.groupby(["dow", "pickup_hour"]).size().reset_index(name="count")
    heatmap_data = {}
    for _, row in heatmap.iterrows():
        d = int(row["dow"])
        h = int(row["pickup_hour"])
        heatmap_data[f"{d}_{h}"] = int(row["count"])

    # ── Session-level metrics ──────────────────────────────────
    sessions = build_sessions(df)

    if sessions.empty:
        return _fallback(durations, peak_counts, dow_counts, heatmap_data)

    # Daily hours worked (sum of session hours per day)
    daily_hours = sessions.groupby("date")["hours_worked"].sum()
    long_days   = int((daily_hours > LONG_DAY_HOURS).sum())

    # Recovery time: gap between sessions (in hours)
    sessions_sorted = sessions.sort_values("date")
    # Average trips per session
    avg_trips_per_session = float(sessions["n_trips"].mean())

    # Weekly hours
    sessions["week"] = pd.to_datetime(sessions["date"]).dt.isocalendar().week.astype(int)
    weekly_hours = sessions.groupby("week")["hours_worked"].sum()

    # Serialise daily hours for chart
    daily_hours_df = daily_hours.reset_index()
    daily_hours_df.columns = ["date", "hours"]
    daily_hours_df["date"] = pd.to_datetime(daily_hours_df["date"])
    daily_hours_labels = daily_hours_df["date"].dt.strftime("%Y-%m-%d").tolist()
    daily_hours_values = [round(v, 2) for v in daily_hours_df["hours"].tolist()]

    return {
        # Trip-level
        "avg_duration":    round(float(durations.mean()), 2),
        "median_duration": round(float(durations.median()), 2),
        "max_duration":    round(float(durations.max()), 2),
        "total_trips":     int(len(df)),
        "peak_hours":      peak_counts,
        "dow_counts":      dow_counts,
        "heatmap_data":    heatmap_data,
        # Session-level
        "total_sessions":        int(len(sessions)),
        "avg_session_hours":     round(float(sessions["hours_worked"].mean()), 2),
        "avg_trips_per_session": round(avg_trips_per_session, 1),
        "long_days_count":       long_days,
        "long_day_threshold":    LONG_DAY_HOURS,
        "avg_weekly_hours":      round(float(weekly_hours.mean()), 2),
        # Time-series for chart
        "daily_hours_labels":    daily_hours_labels,
        "daily_hours_values":    daily_hours_values,
    }


def _fallback(durations, peak_counts, dow_counts, heatmap_data):
    return {
        "avg_duration": round(float(durations.mean()), 2),
        "median_duration": round(float(durations.median()), 2),
        "max_duration": round(float(durations.max()), 2),
        "total_trips": int(len(durations)),
        "peak_hours": peak_counts, "dow_counts": dow_counts,
        "heatmap_data": heatmap_data,
        "total_sessions": 0, "avg_session_hours": 0,
        "avg_trips_per_session": 0, "long_days_count": 0,
        "long_day_threshold": LONG_DAY_HOURS, "avg_weekly_hours": 0,
        "daily_hours_labels": [], "daily_hours_values": [],
    }
