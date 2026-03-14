import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from xgboost import XGBRegressor


# -----------------------------
# Load data
# -----------------------------
DATA = "btc_with_eth_core.csv"
df = pd.read_csv(DATA)

df = df.dropna().reset_index(drop=True)


# -----------------------------
# Chronological split (80/20)
# -----------------------------
split_idx = int(len(df) * 0.8)

train = df.iloc[:split_idx].copy()
test  = df.iloc[split_idx:].copy()

y_train = train["target"].values
y_test  = test["target"].values

X_train = train.drop(columns=["volatility", "target", "open_time"], errors="ignore")
X_test  = test.drop(columns=["volatility", "target", "open_time"], errors="ignore")


# -----------------------------
# Baseline 1: Persistence (t-1)
# -----------------------------
if "volatility_lag_1" in test.columns:
    baseline_persist = test["volatility_lag_1"].values
else:
    raise ValueError("volatility_lag_1 not found in dataset")


# -----------------------------
# Baseline 2: Rolling Mean(3)
# -----------------------------
if "vol_roll_mean_3" in test.columns:
    baseline_roll3 = test["vol_roll_mean_3"].values
else:
    baseline_roll3 = baseline_persist


# -----------------------------
# Baseline 3: AR(1)
# -----------------------------
ar = LinearRegression()
ar.fit(train[["volatility_lag_1"]], y_train)
baseline_ar1 = ar.predict(test[["volatility_lag_1"]])


# -----------------------------
# Evaluation function
# -----------------------------
def eval_model(name, y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)

    print(f"\n{name}")
    print(f"MAE:  {mae:.8f}")
    print(f"RMSE: {rmse:.8f}")
    print(f"R2:   {r2:.4f}")

    return mae, rmse, r2


def improvement(base_mae, model_mae):
    return (base_mae - model_mae) / base_mae * 100


# -----------------------------
# Evaluate baselines
# -----------------------------
b1 = eval_model("Baseline: Persistence (t-1)", y_test, baseline_persist)
b2 = eval_model("Baseline: Rolling Mean(3)", y_test, baseline_roll3)
b3 = eval_model("Baseline: AR(1)", y_test, baseline_ar1)


# -----------------------------
# Random Forest
# -----------------------------
rf = RandomForestRegressor(
    n_estimators=300,
    max_depth=8,
    min_samples_leaf=5,
    max_features="sqrt",
    random_state=42,
    n_jobs=-1
)

rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)

rf_metrics = eval_model("Random Forest", y_test, rf_pred)


# -----------------------------
# XGBoost
# -----------------------------
xgb = XGBRegressor(
    n_estimators=600,
    learning_rate=0.05,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    random_state=42,
    n_jobs=-1
)

xgb.fit(X_train, y_train)
xgb_pred = xgb.predict(X_test)

xgb_metrics = eval_model("XGBoost", y_test, xgb_pred)


# -----------------------------
# Improvement vs Persistence
# -----------------------------
print("\nImprovement vs Persistence Baseline:")
print(f"RF Improvement:  {improvement(b1[0], rf_metrics[0]):.2f}%")
print(f"XGB Improvement: {improvement(b1[0], xgb_metrics[0]):.2f}%")


print("\nImprovement vs All Baselines (MAE):")
for bname, bmet in [("Persistence", b1), ("Rolling Mean(3)", b2), ("AR(1)", b3)]:
    print(f"  RF  vs {bname}: {improvement(bmet[0], rf_metrics[0]):.2f}%")
    print(f"  XGB vs {bname}: {improvement(bmet[0], xgb_metrics[0]):.2f}%")


# -----------------------------
# Directional Accuracy
# -----------------------------
def directional_accuracy(y_true, y_pred, y_prev):
    actual_dir = np.sign(y_true - y_prev)
    pred_dir = np.sign(y_pred - y_prev)
    return np.mean(actual_dir == pred_dir) * 100


prev = test["volatility_lag_1"].values

print("\nDirectional Accuracy:")
print(f"RF:  {directional_accuracy(y_test, rf_pred, prev):.2f}%")
print(f"XGB: {directional_accuracy(y_test, xgb_pred, prev):.2f}%")


# -----------------------------
# Feature Importance Plot
# -----------------------------
feat_names = X_train.columns.tolist()
importances = rf.feature_importances_
indices = np.argsort(importances)[::-1][:15]

plt.figure(figsize=(10,6))
plt.bar(range(15), importances[indices])
plt.xticks(range(15), [feat_names[i] for i in indices], rotation=45, ha='right')
plt.title("Random Forest - Top 15 Feature Importances")
plt.tight_layout()
plt.savefig("feature_importance_final.png", dpi=150)
plt.show()


# -----------------------------
# Predicted vs Actual Plot
# -----------------------------
plt.figure(figsize=(14,5))
plt.plot(y_test[:200], label="Actual", alpha=0.7)
plt.plot(rf_pred[:200], label="RF Predicted", alpha=0.7)
plt.plot(baseline_persist[:200], label="Persistence Baseline", alpha=0.5, linestyle='--')

plt.title("Predicted vs Actual Volatility (First 200 Test Hours)")
plt.xlabel("Hour")
plt.ylabel("Volatility")
plt.legend()
plt.tight_layout()
plt.savefig("predicted_vs_actual_final.png", dpi=150)
plt.show()


# -----------------------------
# Live Deployment Evaluation
# -----------------------------
def compute_ewma(values, alpha):
    preds = np.zeros(len(values))
    preds[0] = values[0]

    for i in range(1, len(values)):
        preds[i] = alpha * values[i - 1] + (1 - alpha) * preds[i - 1]

    return preds


live = pd.read_csv("predictions_log_rf.csv")
live = live.dropna(subset=["actual_volatility"])

live["roll_mean_5"] = live["actual_volatility"].shift(1).rolling(5).mean()
live = live.dropna(subset=["roll_mean_5"])

y_live = live["actual_volatility"].values
y_live_rf = live["predicted_volatility"].values
y_live_persist = live["baseline_volatility"].values
y_live_roll5 = live["roll_mean_5"].values
y_live_ewma = compute_ewma(y_live, 0.9)


print("\n--- Live Deployment Results ---")

eval_model("RF Predicted Live", y_live, y_live_rf)
eval_model("Persistence Live", y_live, y_live_persist)
eval_model("Rolling Mean 5 Live", y_live, y_live_roll5)
eval_model("EWMA alpha = 0.9 Live", y_live, y_live_ewma)


print("\nRF Improvement over baselines Live")

live_rf_mae = mean_absolute_error(y_live, y_live_rf)

for name, preds in [
    ("Persistence", y_live_persist),
    ("Rolling Mean 5", y_live_roll5),
    ("EWMA alpha = 0.9", y_live_ewma)
]:
    print(f"vs {name}: {improvement(mean_absolute_error(y_live, preds), live_rf_mae):.2f}%")


y_live_prev = live["baseline_volatility"].values

print("\nDirectional Accuracy Live:")
print(f"RF : {directional_accuracy(y_live, y_live_rf, y_live_prev):.2f}%")