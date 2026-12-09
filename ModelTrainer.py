import time
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score, accuracy_score, log_loss
import joblib

print("Loading 'processed_features.csv'...")
df = pd.read_csv("processed_features.csv")

features = [
    "spread", 
    "mid_price", 
    "order_book_imbalance", 
    "volume_ratio",
    "relative_spread",
    "bid_volume_delta",
    "ask_volume_delta",
    "rolling_obi_mean",
    "rolling_obi_std"
]

X = df[features]
y = df["target_price_up"]

# Chronological 80/20 split (no shuffling to prevent look-ahead leakage)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

print(f"Training LightGBM classifier on {len(X_train)} samples, testing on {len(X_test)} out-of-sample ticks...")
model = lgb.LGBMClassifier(
    n_estimators=150,
    learning_rate=0.05,
    num_leaves=31,
    subsample_for_bin=500,
    class_weight="balanced",
    random_state=42,
    verbose=-1
)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

# Benchmark single-tick inference latency
sample_row = X_test.iloc[[0]]
t0 = time.perf_counter()
for _ in range(1000):
    _ = model.predict_proba(sample_row)
inf_ms = ((time.perf_counter() - t0) / 1000.0) * 1000.0

print("\n=== VERIFIED BTC/USDT MODEL METRICS ===")
print(f"Out-of-Sample Accuracy : {accuracy_score(y_test, y_pred)*100:.2f}%")
print(f"Out-of-Sample ROC-AUC  : {roc_auc_score(y_test, y_prob)*100:.2f}%")
print(f"Out-of-Sample Log-Loss : {log_loss(y_test, y_prob):.4f}")
print(f"Single-Tick Inference  : {inf_ms:.3f} ms")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

joblib.dump(model, "lob_model.pkl")
print("Saved trained model to 'lob_model.pkl'!")
