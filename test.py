

import sys
import os
import json
import unittest
import pandas as pd
import numpy as np

# Make sure project modules are importable
sys.path.insert(0, os.path.dirname(__file__))

from modules.data_loader import load_data, build_daily, build_sessions
from modules.income    import income_analysis
from modules.workload  import workload_analysis
from modules.sentiment import sentiment_analysis, _tokenise, _lemmatise, _classify
from modules.decision  import decision

DATA_PATH = "data/final_dataset.csv"



def _sample_df(n=200):
    """Return first n rows of the real dataset."""
    return load_data(DATA_PATH).head(n)


def _tiny_df():
    """Minimal synthetic DataFrame for edge-case testing."""
    return pd.DataFrame({
        "lpep_pickup_datetime":  pd.to_datetime(["2020-01-01 08:00", "2020-01-01 08:10",
                                                   "2020-01-01 10:00", "2020-01-02 09:00"]),
        "lpep_dropoff_datetime": pd.to_datetime(["2020-01-01 08:15", "2020-01-01 08:30",
                                                   "2020-01-01 10:20", "2020-01-02 09:25"]),
        "total_amount": [7.3, 9.5, 12.0, 6.8],
        "feedback":     ["great service", "not happy at all", "okay trip", ""],
        "duration_min": [15.0, 20.0, 20.0, 25.0],
        "pickup_hour":  [8, 8, 10, 9],
        "date":         [pd.Timestamp("2020-01-01").date(),
                         pd.Timestamp("2020-01-01").date(),
                         pd.Timestamp("2020-01-01").date(),
                         pd.Timestamp("2020-01-02").date()],
        "week":         [1, 1, 1, 2],
        "dow":          [2, 2, 2, 3],
    })


# ─────────────────────────────────────────────────────────────────────────────
# 1. Data Loader Tests
# ─────────────────────────────────────────────────────────────────────────────

class TestDataLoader(unittest.TestCase):

    def test_load_returns_dataframe(self):
        df = load_data(DATA_PATH)
        self.assertIsInstance(df, pd.DataFrame)

    def test_no_negative_fares(self):
        df = load_data(DATA_PATH)
        self.assertTrue((df["total_amount"] > 0).all(),
                        "All fares must be positive after cleaning")

    def test_no_negative_durations(self):
        df = load_data(DATA_PATH)
        self.assertTrue((df["duration_min"] >= 0).all(),
                        "All durations must be >= 0")

    def test_required_columns_present(self):
        df = load_data(DATA_PATH)
        for col in ["total_amount", "feedback", "duration_min",
                    "pickup_hour", "date", "week", "dow"]:
            self.assertIn(col, df.columns, f"Column '{col}' missing")

    def test_feedback_no_nan(self):
        df = load_data(DATA_PATH)
        self.assertFalse(df["feedback"].isna().any(),
                         "feedback column must not contain NaN")

    def test_build_daily_has_rolling(self):
        df = _sample_df()
        daily = build_daily(df)
        self.assertIn("rolling_7d", daily.columns)
        self.assertIn("rolling_cv", daily.columns)

    def test_build_sessions_output(self):
        df = _tiny_df()
        sessions = build_sessions(df)
        self.assertIsInstance(sessions, pd.DataFrame)
        if not sessions.empty:
            self.assertIn("hours_worked", sessions.columns)
            self.assertIn("n_trips", sessions.columns)
            self.assertTrue((sessions["hours_worked"] >= 0).all())

    def test_session_groups_close_trips(self):
        """Trips 10 min apart should share a session."""
        df = _tiny_df().head(2)   # 08:00–08:15 and 08:10–08:30
        sessions = build_sessions(df)
        self.assertEqual(len(sessions), 1,
                         "Two trips 10 min apart should be one session")


# ─────────────────────────────────────────────────────────────────────────────
# 2. Income Analysis Tests (Ayush Suresh)
# ─────────────────────────────────────────────────────────────────────────────

class TestIncomeAnalysis(unittest.TestCase):

    def setUp(self):
        self.df   = _sample_df()
        self.data = income_analysis(self.df)

    def test_returns_dict(self):
        self.assertIsInstance(self.data, dict)

    def test_required_keys(self):
        for k in ["min", "avg", "median", "max", "std", "var", "cv",
                  "p25", "p75", "ts_labels", "ts_daily", "ts_rolling", "ts_cv",
                  "high_risk_days", "low_risk_days"]:
            self.assertIn(k, self.data, f"Key '{k}' missing from income_analysis")

    def test_mean_greater_than_zero(self):
        self.assertGreater(self.data["avg"], 0)

    def test_median_less_than_max(self):
        self.assertLess(self.data["median"], self.data["max"])

    def test_percentile_ordering(self):
        self.assertLessEqual(self.data["min"], self.data["p25"])
        self.assertLessEqual(self.data["p25"], self.data["median"])
        self.assertLessEqual(self.data["median"], self.data["p75"])
        self.assertLessEqual(self.data["p75"], self.data["max"])

    def test_cv_is_percentage(self):
        """CoV should be expressed as a percentage (> 0)."""
        self.assertGreater(self.data["cv"], 0)

    def test_std_sample_ddof1(self):
        """Verify std matches numpy ddof=1."""
        expected = float(np.std(self.df["total_amount"], ddof=1))
        self.assertAlmostEqual(self.data["std"], round(expected, 2), places=1)

    def test_time_series_aligned(self):
        n = len(self.data["ts_labels"])
        self.assertEqual(len(self.data["ts_daily"]),   n)
        self.assertEqual(len(self.data["ts_rolling"]), n)
        self.assertEqual(len(self.data["ts_cv"]),      n)

    def test_empty_df_returns_defaults(self):
        empty = self.df.iloc[0:0].copy()
        result = income_analysis(empty)
        self.assertEqual(result["avg"], 0)

    def test_high_risk_days_non_negative(self):
        self.assertGreaterEqual(self.data["high_risk_days"], 0)


# ─────────────────────────────────────────────────────────────────────────────
# 3. Workload Analysis Tests (Amrutha Valiya Veetil)
# ─────────────────────────────────────────────────────────────────────────────

class TestWorkloadAnalysis(unittest.TestCase):

    def setUp(self):
        self.df   = _sample_df()
        self.data = workload_analysis(self.df)

    def test_returns_dict(self):
        self.assertIsInstance(self.data, dict)

    def test_required_keys(self):
        for k in ["avg_duration", "median_duration", "max_duration", "total_trips",
                  "peak_hours", "dow_counts", "heatmap_data",
                  "total_sessions", "avg_session_hours", "long_days_count",
                  "avg_weekly_hours", "daily_hours_labels", "daily_hours_values"]:
            self.assertIn(k, self.data, f"Key '{k}' missing from workload_analysis")

    def test_avg_duration_positive(self):
        self.assertGreater(self.data["avg_duration"], 0)

    def test_median_lte_max(self):
        self.assertLessEqual(self.data["median_duration"], self.data["max_duration"])

    def test_peak_hours_24_entries(self):
        """Peak hours dict may have up to 24 keys (0–23)."""
        self.assertLessEqual(len(self.data["peak_hours"]), 24)

    def test_dow_counts_keys(self):
        for day in ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"]:
            # Not every day must be present, but all present keys must be valid
            pass
        valid = {"Mon","Tue","Wed","Thu","Fri","Sat","Sun"}
        for k in self.data["dow_counts"].keys():
            self.assertIn(k, valid, f"Unexpected dow key: {k}")

    def test_heatmap_keys_format(self):
        """Heatmap keys must be 'dow_hour' e.g. '0_8'."""
        for key in list(self.data["heatmap_data"].keys())[:5]:
            parts = key.split("_")
            self.assertEqual(len(parts), 2)
            dow, hour = int(parts[0]), int(parts[1])
            self.assertIn(dow, range(7))
            self.assertIn(hour, range(24))

    def test_sessions_count_positive(self):
        self.assertGreaterEqual(self.data["total_sessions"], 0)

    def test_long_days_lte_total_sessions(self):
        self.assertLessEqual(self.data["long_days_count"], self.data["total_sessions"])

    def test_daily_hours_aligned(self):
        n = len(self.data["daily_hours_labels"])
        self.assertEqual(len(self.data["daily_hours_values"]), n)


# ─────────────────────────────────────────────────────────────────────────────
# 4. Sentiment Analysis Tests (Raman HariharaSubramaniyan)
# ─────────────────────────────────────────────────────────────────────────────

class TestSentimentAnalysis(unittest.TestCase):

    def setUp(self):
        self.df   = _sample_df()
        self.data = sentiment_analysis(self.df)

    def test_returns_dict(self):
        self.assertIsInstance(self.data, dict)

    def test_required_keys(self):
        for k in ["Positive","Negative","Neutral","total","mood",
                  "logs","top_keywords","theme_labels","theme_counts"]:
            self.assertIn(k, self.data, f"Key '{k}' missing")

    def test_counts_sum_to_total(self):
        self.assertEqual(
            self.data["Positive"] + self.data["Negative"] + self.data["Neutral"],
            self.data["total"]
        )

    def test_mood_valid_value(self):
        self.assertIn(self.data["mood"], ["Optimistic 😊","Stressed 😟","Balanced"])

    # NLP pipeline unit tests
    def test_tokenise_removes_urls(self):
        tokens = _tokenise("visit http://example.com for more")
        self.assertNotIn("http://example.com", tokens)

    def test_tokenise_removes_stopwords(self):
        tokens = _tokenise("the quick brown fox")
        self.assertNotIn("the", tokens)

    def test_tokenise_lowercase(self):
        tokens = _tokenise("GREAT Service")
        for t in tokens:
            self.assertEqual(t, t.lower())

    def test_lemmatise_strips_ing(self):
        self.assertEqual(_lemmatise("crashing"), "crash")

    def test_lemmatise_strips_tion(self):
        self.assertEqual(_lemmatise("frustration"), "frustra")

    def test_lemmatise_preserves_short(self):
        self.assertEqual(_lemmatise("go"), "go")

    def test_negation_flips_positive(self):
        """'not great' should score negative, not positive."""
        score, _ = _classify(["not", "great"])
        self.assertLessEqual(score, 0, "'not great' must not be positive")

    def test_positive_text_scores_positive(self):
        score, _ = _classify(["excellent", "smooth", "happy"])
        self.assertGreater(score, 0)

    def test_negative_text_scores_negative(self):
        score, _ = _classify(["terrible", "awful", "unfair"])
        self.assertLess(score, 0)

    def test_tfidf_keywords_non_empty(self):
        self.assertGreater(len(self.data["top_keywords"]), 0)

    def test_tfidf_keywords_have_score(self):
        for kw in self.data["top_keywords"]:
            self.assertIn("word", kw)
            self.assertIn("score", kw)
            self.assertGreaterEqual(kw["score"], 0)

    def test_theme_labels_count_matches_counts(self):
        self.assertEqual(len(self.data["theme_labels"]), len(self.data["theme_counts"]))

    def test_logs_capped_at_15(self):
        self.assertLessEqual(len(self.data["logs"]), 15)

    def test_log_entries_have_required_fields(self):
        for log in self.data["logs"]:
            self.assertIn("text", log)
            self.assertIn("score", log)
            self.assertIn(log["score"], ["Positive","Negative","Neutral"])


# ─────────────────────────────────────────────────────────────────────────────
# 5. Decision Engine Tests (Ashin Habeeb)
# ─────────────────────────────────────────────────────────────────────────────

class TestDecisionEngine(unittest.TestCase):

    def setUp(self):
        self.df   = _sample_df(500)
        self.data = decision(self.df)

    def test_returns_dict(self):
        self.assertIsInstance(self.data, dict)

    def test_required_keys(self):
        for k in ["risk","score","rules","reasons","income","workload","sentiment","gauge_remaining"]:
            self.assertIn(k, self.data, f"Key '{k}' missing from decision()")

    def test_risk_level_valid(self):
        self.assertIn(self.data["risk"], ["Low","Medium","High"])

    def test_score_in_range(self):
        self.assertGreaterEqual(self.data["score"], 0)
        self.assertLessEqual(self.data["score"], 100)

    def test_gauge_complements_score(self):
        self.assertEqual(self.data["score"] + self.data["gauge_remaining"], 100)

    def test_four_rules_returned(self):
        self.assertEqual(len(self.data["rules"]), 4)

    def test_rule_ids_correct(self):
        ids = [r["id"] for r in self.data["rules"]]
        self.assertEqual(ids, ["R1","R2","R3","R4"])

    def test_triggered_rules_add_points(self):
        for r in self.data["rules"]:
            if r["triggered"]:
                self.assertGreater(r["points"], 0)
            else:
                self.assertEqual(r["points"], 0)

    def test_score_matches_rule_sum(self):
        expected = sum(r["points"] for r in self.data["rules"])
        self.assertEqual(self.data["score"], expected)

    def test_high_risk_threshold(self):
        if self.data["score"] >= 70:
            self.assertEqual(self.data["risk"], "High")

    def test_medium_risk_threshold(self):
        if 40 <= self.data["score"] < 70:
            self.assertEqual(self.data["risk"], "Medium")

    def test_low_risk_threshold(self):
        if self.data["score"] < 40:
            self.assertEqual(self.data["risk"], "Low")

    def test_reasons_match_triggered_rules(self):
        triggered_count = sum(1 for r in self.data["rules"] if r["triggered"])
        self.assertEqual(len(self.data["reasons"]), triggered_count)

    def test_sub_analyses_present(self):
        self.assertIn("avg", self.data["income"])
        self.assertIn("avg_duration", self.data["workload"])
        self.assertIn("Positive", self.data["sentiment"])


# ─────────────────────────────────────────────────────────────────────────────
# 6. Flask Route Tests (functional)
# ─────────────────────────────────────────────────────────────────────────────

class TestFlaskRoutes(unittest.TestCase):

    def setUp(self):
        # Import app after modules are set up
        import app as flask_app
        flask_app.app.config["TESTING"] = True
        self.client = flask_app.app.test_client()

    def test_home_200(self):
        r = self.client.get("/")
        self.assertEqual(r.status_code, 200)

    def test_income_page_200(self):
        r = self.client.get("/income")
        self.assertEqual(r.status_code, 200)

    def test_workload_page_200(self):
        r = self.client.get("/workload")
        self.assertEqual(r.status_code, 200)

    def test_sentiment_page_200(self):
        r = self.client.get("/sentiment")
        self.assertEqual(r.status_code, 200)

    def test_dashboard_page_200(self):
        r = self.client.get("/dashboard")
        self.assertEqual(r.status_code, 200)

    def test_api_income_returns_json(self):
        r = self.client.get("/api/income")
        self.assertEqual(r.status_code, 200)
        data = json.loads(r.data)
        self.assertIn("avg", data)
        self.assertIn("cv", data)

    def test_api_workload_returns_json(self):
        r = self.client.get("/api/workload")
        self.assertEqual(r.status_code, 200)
        data = json.loads(r.data)
        self.assertIn("avg_duration", data)
        self.assertIn("total_sessions", data)

    def test_api_sentiment_returns_json(self):
        r = self.client.get("/api/sentiment")
        self.assertEqual(r.status_code, 200)
        data = json.loads(r.data)
        self.assertIn("Positive", data)
        self.assertIn("top_keywords", data)

    def test_api_dashboard_returns_json(self):
        r = self.client.get("/api/dashboard")
        self.assertEqual(r.status_code, 200)
        data = json.loads(r.data)
        self.assertIn("risk", data)
        self.assertIn("rules", data)
        self.assertEqual(len(data["rules"]), 4)

    def test_404_unknown_route(self):
        r = self.client.get("/nonexistent")
        self.assertEqual(r.status_code, 404)


# ─────────────────────────────────────────────────────────────────────────────
# Runner
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    loader  = unittest.TestLoader()
    suite   = unittest.TestSuite()

    suite.addTests(loader.loadTestsFromTestCase(TestDataLoader))
    suite.addTests(loader.loadTestsFromTestCase(TestIncomeAnalysis))
    suite.addTests(loader.loadTestsFromTestCase(TestWorkloadAnalysis))
    suite.addTests(loader.loadTestsFromTestCase(TestSentimentAnalysis))
    suite.addTests(loader.loadTestsFromTestCase(TestDecisionEngine))
    suite.addTests(loader.loadTestsFromTestCase(TestFlaskRoutes))

    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)
