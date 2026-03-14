import json
import joblib
import pandas as pd
import numpy as np
import os
import csv
import requests
from flask import Flask, jsonify, render_template, request, send_file
from apscheduler.schedulers.background import BackgroundScheduler
from datetime import datetime, timezone
from feature_engineering import build_feature_row, compute_actual_vol_for_hour


app = Flask(__name__)

# -----------------------------
# Paths (keep everything in deployment/)
# -----------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "rf_model.pkl")
FEATURES_PATH = os.path.join(BASE_DIR, "feature_columns.json")
LOG_PATH = "/data/predictions_log_rf.csv"

# -----------------------------
# Load model + feature list
# -----------------------------
model = joblib.load(MODEL_PATH)
with open(FEATURES_PATH, "r") as f:
    feature_columns = json.load(f)

COINBASE_BASE = "https://api.exchange.coinbase.com"


# -----------------------------
# CSV helpers
# -----------------------------
def ensure_log_exists():
    if not os.path.isfile(LOG_PATH):
        with open(LOG_PATH, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["timestamp", "predicted_volatility", "baseline_volatility", "actual_volatility", "error"])


def log_prediction(timestamp_str, prediction, baseline):
    """
    Append a prediction row ONLY if this timestamp doesn't already exist.
    """
    ensure_log_exists()
    df = pd.read_csv(LOG_PATH)

    if not df.empty and "timestamp" in df.columns and (df["timestamp"] == timestamp_str).any():
        return False

    with open(LOG_PATH, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([timestamp_str, float(prediction), float(baseline), "", ""])
    return True


def fill_actual_for_hour(hour_ts_utc: pd.Timestamp, actual_value: float):
    """
    Fill actual_volatility + error for the row whose timestamp == hour_ts_utc.
    """
    ensure_log_exists()
    df = pd.read_csv(LOG_PATH)

    if df.empty or "timestamp" not in df.columns:
        return False

    hour_str = hour_ts_utc.strftime("%Y-%m-%d %H:%M:%S")
    mask = df["timestamp"] == hour_str
    if not mask.any():
        return False

    idx = df[mask].index[-1]

    existing_actual = df.loc[idx, "actual_volatility"] if "actual_volatility" in df.columns else ""
    if pd.notna(existing_actual) and str(existing_actual).strip() != "":
        return True  # already filled

    pred = float(df.loc[idx, "predicted_volatility"])
    df.loc[idx, "actual_volatility"] = float(actual_value)
    df.loc[idx, "error"] = float(actual_value) - pred

    df.to_csv(LOG_PATH, index=False)
    return True


# -----------------------------
# Market data + feature building
# -----------------------------

def run_prediction_and_log():
    input_df, current_vol, baseline, target_hour_ts = build_feature_row(feature_columns)
    pred = float(model.predict(input_df)[0])

    ts_str = target_hour_ts.strftime("%Y-%m-%d %H:%M:%S")
    appended = log_prediction(ts_str, pred, baseline)

    return ts_str, current_vol, pred, baseline, appended


def fill_actual_for_previous_completed_hour():
    """
    At time ~HH:02/03, hour (HH-1) is complete.
    Fill actual for (HH-1).
    """
    now = pd.Timestamp.now(tz="UTC")
    current_hour = now.floor("h")
    prev_hour = current_hour - pd.Timedelta(hours=1)

    actual = compute_actual_vol_for_hour(prev_hour)
    if actual is None:
        return False

    return fill_actual_for_hour(prev_hour, actual)


# -----------------------------
# Routes
# -----------------------------
@app.route("/")
@app.route("/dashboard")
def dashboard():
    return render_template("dashboard.html")


@app.route("/health")
def health():
    return jsonify({"ok": True, "time_utc": datetime.now(timezone.utc).isoformat()})


@app.route("/api/latest")
def api_latest():
    ensure_log_exists()
    df = pd.read_csv(LOG_PATH)
    if df.empty:
        return jsonify({"ok": True, "data": None})

    row = df.iloc[-1].to_dict()
    cleaned = {k: (None if pd.isna(v) else v) for k, v in row.items()}
    return jsonify({"ok": True, "data": cleaned})


@app.route("/api/history")
def api_history():
    ensure_log_exists()
    n = int(request.args.get("n", 200))

    df = pd.read_csv(LOG_PATH).tail(n)

    for col in ["predicted_volatility", "baseline_volatility", "actual_volatility", "error"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["predicted_volatility"])

    records = []
    for _, row in df.iterrows():
        cleaned = {k: (None if pd.isna(v) else v) for k, v in row.items()}
        records.append(cleaned)

    return jsonify({"ok": True, "data": records})


@app.route("/api/metrics")
def api_metrics():
    ensure_log_exists()

    df = pd.read_csv(LOG_PATH)

    df["predicted_volatility"] = pd.to_numeric(df["predicted_volatility"], errors="coerce")
    df["baseline_volatility"]  = pd.to_numeric(df["baseline_volatility"], errors="coerce")
    df["actual_volatility"]    = pd.to_numeric(df["actual_volatility"], errors="coerce")

    df_done = df.dropna(subset=["actual_volatility", "predicted_volatility", "baseline_volatility"])

    if df_done.empty:
        return jsonify({"ok": True, "data": {"count": 0}})

    def compute_metrics(d):
        y = d["actual_volatility"].values
        yhat = d["predicted_volatility"].values
        ybase = d["baseline_volatility"].values

        mae = float(np.mean(np.abs(y - yhat)))
        rmse = float(np.sqrt(np.mean((y - yhat) ** 2)))

        b_mae = float(np.mean(np.abs(y - ybase)))
        b_rmse = float(np.sqrt(np.mean((y - ybase) ** 2)))

        mae_improve = float((b_mae - mae) / b_mae * 100) if b_mae != 0 else None
        rmse_improve = float((b_rmse - rmse) / b_rmse * 100) if b_rmse != 0 else None

        return {
            "count": int(len(d)),
            "mae": mae,
            "rmse": rmse,
            "baseline_mae": b_mae,
            "baseline_rmse": b_rmse,
            "mae_improvement_pct": mae_improve,
            "rmse_improvement_pct": rmse_improve,
        }

    overall = compute_metrics(df_done)
    recent_24 = compute_metrics(df_done.tail(24))
    last_hour = compute_metrics(df_done.tail(1))

    return jsonify({
        "ok": True,
        "data": {
            "overall": overall,
            "last24": recent_24,
            "lastHour": last_hour
        }
    })



@app.route("/api/run_once")
def api_run_once():
    try:
        ts, current_vol, pred, baseline, appended = run_prediction_and_log()
        return jsonify({
            "ok": True,
            "timestamp": ts,
            "current_volatility": current_vol,
            "predicted_next_hour_volatility": pred,
            "baseline_volatility": baseline,
            "appended_new_row": bool(appended),
        })
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 200


@app.route("/api/catch_up")
def api_catch_up():
    """
    SAFE endpoint to call from an external pinger:
    - makes sure at least ONE prediction exists (for next hour)
    - fills actual for previous completed hour (if possible)
    """
    try:
        ts, current_vol, pred, baseline, appended = run_prediction_and_log()
        filled = fill_actual_for_previous_completed_hour()
        return jsonify({
            "ok": True,
            "ran_prediction_for": ts,
            "appended_new_row": bool(appended),
            "filled_actual_prev_hour": bool(filled),
        })
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 200

@app.route('/download')
def download():
    return send_file('/data/predictions_log_rf.csv', as_attachment=True)

# -----------------------------
# Scheduler (runs only while container is awake)
# -----------------------------
scheduler = BackgroundScheduler(timezone="UTC")

def scheduled_prediction():
    try:
        run_prediction_and_log()
    except Exception as e:
        print("[scheduled_prediction error]", e)

def scheduled_actual_fill():
    try:
        fill_actual_for_previous_completed_hour()
    except Exception as e:
        print("[scheduled_actual_fill error]", e)

scheduler.add_job(
    scheduled_prediction,
    "cron",
    minute=0,
    coalesce=True,
    max_instances=1,
    misfire_grace_time=300
)
scheduler.add_job(
    scheduled_actual_fill,
    "cron",
    minute=3,
    coalesce=True,
    max_instances=1,
    misfire_grace_time=300
)


if __name__ == "__main__":
    ensure_log_exists()
    scheduler.start()

    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False, use_reloader=False)