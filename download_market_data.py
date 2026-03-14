import requests
import pandas as pd
import time
from datetime import datetime, timedelta

BASE_URL = "https://api.binance.com/api/v3/klines"
INTERVAL = "1m"
LIMIT = 1000

def get_klines(symbol, interval, start_time, end_time):
    params = {
        "symbol": symbol,
        "interval": interval,
        "startTime": start_time,
        "endTime": end_time,
        "limit": LIMIT
    }
    response = requests.get(BASE_URL, params=params, timeout=30)
    response.raise_for_status()
    return response.json()

def download_symbol(symbol, output_file, years=2):
    end_dt = datetime.utcnow()
    start_dt = end_dt - timedelta(days=365 * years)

    start_ts = int(start_dt.timestamp() * 1000)
    end_ts = int(end_dt.timestamp() * 1000)

    all_data = []
    current_start = start_ts

    while current_start < end_ts:
        current_end = current_start + (LIMIT * 60 * 1000)
        data = get_klines(symbol, INTERVAL, current_start, current_end)

        if not data:
            break

        all_data.extend(data)
        current_start = data[-1][0] + 60 * 1000
        time.sleep(0.5)

    columns = [
        "open_time", "open", "high", "low", "close", "volume",
        "close_time", "quote_asset_volume", "num_trades",
        "taker_buy_base", "taker_buy_quote", "ignore"
    ]

    df = pd.DataFrame(all_data, columns=columns)

    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["open_time"] = pd.to_datetime(df["open_time"], unit="ms")
    df = df.sort_values("open_time").drop_duplicates(subset=["open_time"])

    df.to_csv(output_file, index=False)

download_symbol("BTCUSDT", "btc_minutely_2years.csv")
download_symbol("ETHUSDT", "eth_minutely_2years.csv")