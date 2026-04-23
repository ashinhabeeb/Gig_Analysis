# Gig Worker Analysis System
**UWS MSc Group Project 2025/26 — Decision-Level Data-Driven Analysis of Platform Work and Algorithmic Management in the Gig Economy**

Supervisor: Prof. Abel Usoro | Moderator: Abida Aslam

---

## Group Members & Contributions

| Student | Banner ID | Component |
|---|---|---|
| Ayush Suresh | B01812296 | Income Analytics — `modules/income.py` |
| Amrutha Valiya Veetil | B01818550 | Workload Analysis — `modules/workload.py` |
| Raman HariharaSubramaniyan Sindhu | B01818310 | Sentiment Analysis — `modules/sentiment.py` |
| Ashin Habeeb Chullikulavan | B01801269 | Web DSS & DMN Engine — `app.py`, `modules/decision.py` |

---

## Project Structure

```
gig_worker/
├── app.py                    # Flask entry point + REST API endpoints
├── test.py                   # 70-test unit + functional test suite
├── data/
│   └── final_dataset.csv     # NYC TLC 2020 + Sentiment140 (20,000 rows)
├── modules/
│   ├── data_loader.py        # Centralised CSV load, session reconstruction, daily aggregation
│   ├── income.py             # Earnings stats: CoV, rolling avg, time-series, risk periods
│   ├── workload.py           # Session hours, heatmap, long-day detection, DOW analysis
│   ├── sentiment.py          # NLP: tokenise → lemmatise → TF-IDF → topic model → classify
│   └── decision.py           # DMN rule engine: 4 rules → risk score → Low/Medium/High
├── templates/
│   ├── header.html / footer.html
│   ├── index.html            # Landing page (module overview)
│   ├── income.html           # Income page (4 tabs: time-series, CoV, distribution, risk)
│   ├── workload.html         # Workload page (4 tabs: peak, heatmap, daily hrs, DOW)
│   ├── sentiment.html        # Sentiment page (5 tabs: split, topics, TF-IDF, logs, method)
│   └── dashboard.html        # Executive dashboard (DMN table, gauge, 3 mini-charts)
└── static/css/style.css      # Full UI theme (Inter font, CSS variables, heatmap, DMN table)
```

---

## Running the App

```bash
pip install flask pandas numpy
python app.py
# Open http://localhost:3000
```

---

## Running Tests

```bash
python test.py
# Expected: Ran 70 tests in ~11s — OK
```

---

## Analytical Modules

### Income Analytics (Ayush Suresh)
| Metric | Method |
|---|---|
| Mean, Median, Min, Max | NumPy descriptive stats |
| Std Dev | Sample std (ddof=1) |
| Coefficient of Variation | Std/Mean × 100 (relative volatility %) |
| 7-day Rolling Average | Pandas `.rolling(7).mean()` |
| Rolling CoV | Rolling std/mean (temporal volatility) |
| High-risk periods | Days below mean − 1σ |
| Percentiles | P25, P75 via `np.percentile` |

### Workload Analysis (Amrutha Valiya Veetil)
| Metric | Method |
|---|---|
| Session Reconstruction | Trips ≤30 min apart grouped into sessions |
| Daily Hours Worked | Sum of session hours per date |
| Long Working Days | Sessions > 8 hours (configurable threshold) |
| Weekly Hours | Session hours aggregated by ISO week |
| Peak Heatmap | Trip count per hour × day-of-week (canvas-rendered) |
| Day-of-Week Distribution | Pickup dow counts |

### Sentiment Analysis (Raman HariharaSubramaniyan)
| Step | Method |
|---|---|
| Text Cleaning | Regex: remove URLs, special chars, normalise case |
| Tokenisation | Whitespace split, filter short tokens |
| Stop-word Removal | 80-word stop list (negators preserved) |
| Lemmatisation | Rule-based suffix stripping (ing, tion, ness, ed, er…) |
| TF-IDF | Mean TF × log-IDF across corpus |
| Topic Modelling | Frequency-based theme detection (5 themes) |
| Classification | Lexicon scoring + bigram negation detection |
| Confidence | High / Medium / Low based on score magnitude |

### DMN Rule Engine (Ashin Habeeb)

```
┌──────────────────────────┬──────────────────────────┬────────┐
│ Rule                     │ Threshold                │ Weight │
├──────────────────────────┼──────────────────────────┼────────┤
│ R1: Income Volatility    │ CoV > 40%                │ +40    │
│ R2: Workload Intensity   │ Avg duration > 25 min    │ +20    │
│ R3: Workforce Morale     │ Negative > Positive      │ +30    │
│ R4: Long Working Days    │ Long days > 10% of total │ +10    │
├──────────────────────────┴──────────────────────────┴────────┤
│ Score ≥70 → HIGH   │   Score ≥40 → MEDIUM   │   <40 → LOW   │
└───────────────────────────────────────────────────────────────┘
```

### REST API Endpoints
| Endpoint | Description |
|---|---|
| `GET /api/income` | Income analysis JSON |
| `GET /api/workload` | Workload analysis JSON |
| `GET /api/sentiment` | Sentiment analysis JSON |
| `GET /api/dashboard` | Full DMN decision output JSON |

---

## Dataset
- **NYC TLC Green Taxi 2020** — trip timestamps, fare amounts, location IDs
- **Sentiment140** — 1.6M tweets merged as `feedback` column (worker voice proxy)
- Merged into `data/final_dataset.csv` (20,000 rows, 20 columns)

## Ethics
All data is publicly available and anonymised. No personal identifiers used. No individual-level performance assessment performed.
