import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import joblib

# 1. Load the processed dataset with advanced features
print("Loading 'processed_features.csv'...")
df = pd.read_csv("processed_features.csv")

# 2. Define the full feature set (all 9 features)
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

# 3. Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, shuffle=False)

# 4. Train LightGBM Classifier
print("Training LightGBM model on advanced microstructure features...")
model = lgb.LGBMClassifier(random_state=42)
model.fit(X_train, y_train)

# 5. Evaluate
y_pred = model.predict(X_test)
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# 6. Save the updated model
joblib.dump(model, "lob_model.pkl")
print("\nSaved retrained advanced model to 'lob_model.pkl'!")