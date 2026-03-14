import pandas as pd
import numpy as np

btc = pd.read_csv("btc_minutely_2years.csv")
eth = pd.read_csv("eth_minutely_2years.csv")

btc["open_time"] = pd.to_datetime(btc["open_time"])
eth["open_time"] = pd.to_datetime(eth["open_time"])

btc = btc.sort_values("open_time")
eth = eth.sort_values("open_time")

btc["close"] = pd.to_numeric(btc["close"], errors="coerce")
eth["close"] = pd.to_numeric(eth["close"], errors="coerce")

btc = btc.dropna(subset=["close"])
eth = eth.dropna(subset=["close"])

btc["log_return"] = np.log(btc["close"] / btc["close"].shift(1))
eth["log_return"] = np.log(eth["close"] / eth["close"].shift(1))

btc["abs_return"] = btc["log_return"].abs()
eth["abs_return"] = eth["log_return"].abs()

btc_hourly = btc.groupby(btc["open_time"].dt.floor("H")).agg(
    close=("close", "last"),
    volatility=("log_return", "std"),
    walking_distance=("abs_return", "sum")
).reset_index().rename(columns={"open_time": "hour"})

eth_hourly = eth.groupby(eth["open_time"].dt.floor("H")).agg(
    eth_volatility=("log_return", "std")
).reset_index().rename(columns={"open_time": "hour"})

df = pd.merge(btc_hourly, eth_hourly, on="hour", how="inner")

df["vol_change"] = df["volatility"].diff()
df["abs_vol_change"] = df["vol_change"].abs()

df["volatility_lag_1"] = df["volatility"].shift(1)
df["volatility_lag_2"] = df["volatility"].shift(2)
df["volatility_lag_3"] = df["volatility"].shift(3)

df["walking_lag_1"] = df["walking_distance"].shift(1)
df["walking_lag_2"] = df["walking_distance"].shift(2)
df["walking_lag_3"] = df["walking_distance"].shift(3)

df["vol_roll_mean_3"] = df["volatility"].rolling(3).mean()
df["vol_roll_mean_6"] = df["volatility"].rolling(6).mean()
df["vol_roll_std_6"] = df["volatility"].rolling(6).std()
df["vol_roll_max_6"] = df["volatility"].rolling(6).max()

df["eth_volatility_lag_1"] = df["eth_volatility"].shift(1)

df["target"] = df["volatility"].shift(-1)

df = df.dropna()

df = df.rename(columns={"hour": "open_time"})
df.to_csv("btc_with_eth.csv", index=False)

core_cols = [
    "open_time",
    "volatility",
    "target",
    "volatility_lag_1",
    "volatility_lag_2",
    "volatility_lag_3",
    "vol_roll_mean_3",
    "vol_roll_mean_6",
    "vol_roll_std_6",
    "vol_roll_max_6",
    "vol_change",
    "abs_vol_change",
    "walking_distance",
    "walking_lag_1",
    "walking_lag_2",
    "walking_lag_3",
    "eth_volatility",
    "eth_volatility_lag_1"
]

df_core = df[core_cols]
df_core.to_csv("btc_with_eth_core.csv", index=False)

print("Full dataset:", df.shape)
print("Core dataset:", df_core.shape)