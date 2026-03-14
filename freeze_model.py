import pandas as pd
import json
import joblib

from sklearn.ensemble import RandomForestRegressor

# Load core dataset
df = pd.read_csv("btc_with_eth_core.csv")

# Chronological split
split_idx = int(len(df) * 0.8)
train = df.iloc[:split_idx]

X_train = train.drop(columns=["volatility", "open_time"], errors="ignore")
y_train = train["volatility"]

# Final Random Forest (core)
rf = RandomForestRegressor(
    n_estimators=300,
    max_depth=8,
    min_samples_leaf=5,
    max_features="sqrt",
    random_state=42
)

rf.fit(X_train, y_train)

# --- Save model ---
joblib.dump(rf, "deployment/rf_model.pkl")

# --- Save feature order ---
with open("deployment/feature_columns.json", "w") as f:
    json.dump(list(X_train.columns), f)

print("✅ Model frozen successfully.")
print("Saved to deployment/")