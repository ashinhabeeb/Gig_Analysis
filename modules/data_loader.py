import pandas as pd

SESSION_GAP_MIN = 30   # minutes gap → new session
MAX_DURATION_MIN = 480 # cap implausible trips


def load_data(path: str) -> pd.DataFrame:
    """Load, clean, and enrich the raw CSV. Called once at startup."""
    df = pd.read_csv(
        path,
        parse_dates=["lpep_pickup_datetime", "lpep_dropoff_datetime"],
    )
    df = df[df["total_amount"] > 0].copy()
    df["feedback"] = df["feedback"].fillna("").astype(str)
    df["duration_min"] = (
        (df["lpep_dropoff_datetime"] - df["lpep_pickup_datetime"])
        .dt.total_seconds() / 60
    )
    df = df[(df["duration_min"] >= 0) & (df["duration_min"] <= MAX_DURATION_MIN)].copy()
    df["pickup_hour"] = df["lpep_pickup_datetime"].dt.hour
    df["date"] = df["lpep_pickup_datetime"].dt.date
    df["week"] = df["lpep_pickup_datetime"].dt.isocalendar().week.astype(int)
    df["dow"]  = df["lpep_pickup_datetime"].dt.dayofweek   # 0=Mon
    df = df.sort_values("lpep_pickup_datetime").reset_index(drop=True)
    return df


def build_daily(df: pd.DataFrame) -> pd.DataFrame:
    """Daily aggregation with 7-day rolling stats (for income time-series)."""
    agg = df.groupby("date").agg(
        daily_earnings=("total_amount", "sum"),
        n_trips=("total_amount", "count"),
        total_minutes=("duration_min", "sum"),
    ).reset_index()
    agg["date"] = pd.to_datetime(agg["date"])
    agg = agg.sort_values("date").reset_index(drop=True)
    agg["rolling_7d"] = agg["daily_earnings"].rolling(7, min_periods=1).mean()
    agg["rolling_cv"] = (
        agg["daily_earnings"].rolling(7, min_periods=2).std() /
        agg["daily_earnings"].rolling(7, min_periods=2).mean().replace(0, float("nan"))
    ).fillna(0)
    return agg


def build_sessions(df: pd.DataFrame) -> pd.DataFrame:
    """Reconstruct working sessions from consecutive trips."""
    rows = []
    session = []
    prev_drop = None

    for _, row in df.iterrows():
        gap_ok = (
            prev_drop is not None and
            (row["lpep_pickup_datetime"] - prev_drop).total_seconds() / 60 <= SESSION_GAP_MIN
        )
        if not gap_ok:
            if session:
                rows.append(_sum_session(session))
            session = [row]
        else:
            session.append(row)
        prev_drop = row["lpep_dropoff_datetime"]
    if session:
        rows.append(_sum_session(session))

    return pd.DataFrame(rows) if rows else pd.DataFrame()


def _sum_session(trips):
    start = trips[0]["lpep_pickup_datetime"]
    end   = trips[-1]["lpep_dropoff_datetime"]
    return {
        "date":         start.date(),
        "hours_worked": round((end - start).total_seconds() / 3600, 2),
        "n_trips":      len(trips),
        "earnings":     round(sum(t["total_amount"] for t in trips), 2),
    }
