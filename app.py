

from flask import Flask, render_template, jsonify
from modules.data_loader import load_data
from modules.income import income_analysis
from modules.workload import workload_analysis
from modules.sentiment import sentiment_analysis
from modules.decision import decision

app = Flask(__name__)

# ── Load data ONCE at startup ───────────────────────────────────────────────
df = load_data("data/final_dataset.csv")

# ── Page routes ─────────────────────────────────────────────────────────────
@app.route('/')
def home():
    return render_template("index.html")

@app.route('/income')
def income():
    return render_template("income.html", data=income_analysis(df))

@app.route('/workload')
def workload():
    return render_template("workload.html", data=workload_analysis(df))

@app.route('/sentiment')
def sentiment():
    return render_template("sentiment.html", data=sentiment_analysis(df))

@app.route('/dashboard')
def dashboard():
    return render_template("dashboard.html", data=decision(df))

# ── REST API endpoints (for interactive AJAX charts) ────────────────────────
@app.route('/api/income')
def api_income():
    return jsonify(income_analysis(df))

@app.route('/api/workload')
def api_workload():
    return jsonify(workload_analysis(df))

@app.route('/api/sentiment')
def api_sentiment():
    return jsonify(sentiment_analysis(df))

@app.route('/api/dashboard')
def api_dashboard():
    return jsonify(decision(df))

if __name__ == "__main__":
    app.run(host='0.0.0.0', port=3000, debug=True)
