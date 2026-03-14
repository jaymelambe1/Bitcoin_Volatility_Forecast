import pandas as pd
import numpy as np
import requests

COINBASE_BASE = "https://api.exchange.coinbase.com"

_session = requests.Session()
_session.headers.update({
    "User-Agent": "volatility-dashboard/1.0",
    "Accept": "application/json",
})

# ---------------------------------------------------
# Fetch Coinbase minute candles
# ---------------------------------------------------
def get_minutely_closes(symbol: str, limit: int = 2500) -> pd.DataFrame:
    product_map = {
        "BTCUSDT": "BTC-USD",
        "ETHUSDT": "ETH-USD",
        "BTCUSD": "BTC-USD",
        "ETHUSD": "ETH-USD",
    }
    product_id = product_map.get(symbol, symbol)

    granularity = 60
    max_per_request = 300
    end = pd.Timestamp.now(tz="UTC").floor("min")

    parts = []
    pages = int(np.ceil(limit / max_per_request))

    for _ in range(pages):
        start = end - pd.Timedelta(minutes=max_per_request)

        url = f"{COINBASE_BASE}/products/{product_id}/candles"
        params = {
            "granularity": granularity,
            "start": start.isoformat(),
            "end": end.isoformat(),
        }

        r = _session.get(url, params=params, timeout=20)
        if r.status_code != 200:
            raise RuntimeError(f"Coinbase error {r.status_code}: {r.text[:200]}")

        data = r.json()
        if not isinstance(data, list) or len(data) == 0:
            break

        df = pd.DataFrame(data, columns=["time","low","high","open","close","volume"])
        df["open_time"] = pd.to_datetime(df["time"], unit="s", utc=True)
        df["close"] = df["close"].astype(float)

        df = df.set_index("open_time").sort_index()
        parts.append(df[["close"]])

        end = start

    if not parts:
        raise RuntimeError("No Coinbase data returned")

    return pd.concat(parts).sort_index().tail(limit)


# ---------------------------------------------------
# Build hourly data
# ---------------------------------------------------
def build_hourly(min_df):
    df = min_df.copy()
    df["log_return"] = np.log(df["close"] / df["close"].shift(1))
    df = df.dropna()

    hourly = pd.DataFrame()
    hourly["volatility"] = df["log_return"].resample("1h").std()
    hourly["walking_distance"] = df["log_return"].abs().resample("1h").sum()

    hourly = hourly.dropna()

    # Drop last partial hour
    if len(hourly) > 1:
        hourly = hourly.iloc[:-1]

    return hourly


# ---------------------------------------------------
# Actual volatility for completed hour
# ---------------------------------------------------
def compute_actual_vol_for_hour(hour_ts_utc):
    btc_min = get_minutely_closes("BTCUSDT")
    btc_hourly = build_hourly(btc_min)

    if hour_ts_utc not in btc_hourly.index:
        return None

    return float(btc_hourly.loc[hour_ts_utc, "volatility"])


# ---------------------------------------------------
# MAIN FEATURE BUILDER (CORE RF FEATURES ONLY)
# ---------------------------------------------------
def build_feature_row(feature_columns):

    btc_min = get_minutely_closes("BTCUSDT")
    eth_min = get_minutely_closes("ETHUSDT")

    btc_hourly = build_hourly(btc_min)
    eth_hourly = build_hourly(eth_min)

    df = btc_hourly.copy()

    # ETH volatility
    df["eth_volatility"] = eth_hourly["volatility"]

    # ---------------------------
    # Lag features (core set)
    # ---------------------------
    for lag in [1, 2, 3]:
        df[f"volatility_lag_{lag}"] = df["volatility"].shift(lag)
        df[f"walking_lag_{lag}"] = df["walking_distance"].shift(lag)

    df["eth_volatility_lag_1"] = df["eth_volatility"].shift(1)

    # ---------------------------
    # Rolling statistics
    # ---------------------------
    df["vol_roll_mean_3"] = df["volatility"].rolling(3).mean().shift(1)
    df["vol_roll_mean_6"] = df["volatility"].rolling(6).mean().shift(1)
    df["vol_roll_std_6"]  = df["volatility"].rolling(6).std().shift(1)
    df["vol_roll_max_6"]  = df["volatility"].rolling(6).max().shift(1)

    df["vol_change"] = df["volatility"].diff()
    df["abs_vol_change"] = df["vol_change"].abs()

    df = df.dropna()

    if df.empty:
        raise RuntimeError("Not enough data after feature engineering")

    # Ensure model-required columns exist
    missing = [c for c in feature_columns if c not in df.columns]
    if missing:
        raise RuntimeError(f"Missing required feature(s): {missing}")

    latest = df.iloc[-1]
    feature_hour_ts = df.index[-1]
    target_hour_ts = feature_hour_ts + pd.Timedelta(hours=1)

    baseline = float(latest["volatility"])
    current_vol = float(latest["volatility"])

    input_df = pd.DataFrame(
        [[float(latest[c]) for c in feature_columns]],
        columns=feature_columns
    )

    return input_df, current_vol, baseline, target_hour_ts