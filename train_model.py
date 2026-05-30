"""
Traffic Demand Prediction — Training Script
============================================
Requirements:
    pip install pandas numpy scikit-learn xgboost catboost

Usage:
    python train_model.py

Expects train.csv and test.csv in the same folder as this script.
Outputs submission.csv and saved model files.
"""

import sys
sys.stdout = open(sys.stdout.fileno(), mode='w', encoding='utf8', buffering=1)
sys.stderr = open(sys.stderr.fileno(), mode='w', encoding='utf8', buffering=1)

import pandas as pd
import numpy as np
import pickle
import os
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBRegressor
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
import warnings
warnings.filterwarnings("ignore")

print("===== TRAINING SCRIPT STARTED =====", flush=True)

# ─────────────────────────────────────────────
# 1. LOAD DATA
# ─────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

train = pd.read_csv(os.path.join(BASE_DIR, "train.csv"))
test  = pd.read_csv(os.path.join(BASE_DIR, "test.csv"))

print(f"Train shape : {train.shape}")
print(f"Test shape  : {test.shape}")


# ─────────────────────────────────────────────
# 2. FEATURE ENGINEERING
# ─────────────────────────────────────────────
def engineer_features(df):
    df = df.copy()

    # --- Time features ---
    df["hour"]      = df["timestamp"].str.split(":").str[0].astype(int)
    df["minute"]    = df["timestamp"].str.split(":").str[1].astype(int)
    df["time_slot"] = df["hour"] * 4 + df["minute"] // 15   # 0–95

    # Cyclic encoding so the model knows midnight wraps around
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"]      / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"]      / 24)
    df["slot_sin"] = np.sin(2 * np.pi * df["time_slot"] / 96)
    df["slot_cos"] = np.cos(2 * np.pi * df["time_slot"] / 96)

    # Peak hour flags
    df["is_morning_peak"] = ((df["hour"] >= 7)  & (df["hour"] <= 9)).astype(int)
    df["is_evening_peak"] = ((df["hour"] >= 17) & (df["hour"] <= 19)).astype(int)
    df["is_night"]        = ((df["hour"] >= 22) | (df["hour"] <= 5)).astype(int)
    df["is_peak"]         = ((df["is_morning_peak"] == 1) | (df["is_evening_peak"] == 1)).astype(int)

    # --- Day features ---
    df["day_of_week"] = df["day"] % 7
    df["is_weekend"]  = (df["day_of_week"] >= 5).astype(int)

    # --- Spatial features (geohash hierarchy) ---
    df["geo_prefix3"] = df["geohash"].str[:3]
    df["geo_prefix4"] = df["geohash"].str[:4]
    df["geo_prefix5"] = df["geohash"].str[:5]

    # --- Binary flags ---
    df["has_landmarks"]     = (df["Landmarks"]     == "Yes").astype(int)
    df["large_vehicles_ok"] = (df["LargeVehicles"] == "Allowed").astype(int)

    # --- Missing value handling ---
    df["RoadType"]    = df["RoadType"].fillna("Unknown")
    df["Weather"]     = df["Weather"].fillna("Unknown")
    df["Temperature"] = df["Temperature"].fillna(df["Temperature"].median())

    # Temperature bucket
    df["temp_bucket"] = pd.cut(
        df["Temperature"],
        bins=[-999, 0, 10, 20, 30, 999],
        labels=["freezing", "cold", "mild", "warm", "hot"]
    )

    return df


train = engineer_features(train)
test  = engineer_features(test)

print("Features engineered.")


# ─────────────────────────────────────────────
# 3. ENCODE CATEGORICAL COLUMNS
# ─────────────────────────────────────────────
cat_cols = ["RoadType", "Weather", "geo_prefix3", "geo_prefix4", "geo_prefix5", "temp_bucket"]
encoders = {}

for col in cat_cols:
    le = LabelEncoder()
    combined = pd.concat([train[col].astype(str), test[col].astype(str)])
    le.fit(combined)
    train[col + "_enc"] = le.transform(train[col].astype(str))
    test[col  + "_enc"] = le.transform(test[col].astype(str))
    encoders[col] = le   # save for inference later

print("Categorical columns encoded.")


# ─────────────────────────────────────────────
# 4. DEFINE FEATURE LIST
# ─────────────────────────────────────────────
FEATURE_COLS = [
    "day", "hour", "minute", "time_slot",
    "hour_sin", "hour_cos", "slot_sin", "slot_cos",
    "is_morning_peak", "is_evening_peak", "is_night", "is_peak",
    "day_of_week", "is_weekend",
    "NumberofLanes", "has_landmarks", "large_vehicles_ok",
    "Temperature",
    "RoadType_enc", "Weather_enc",
    "geo_prefix3_enc", "geo_prefix4_enc", "geo_prefix5_enc",
    "temp_bucket_enc",
]

X      = train[FEATURE_COLS]
y      = train["demand"]
X_test = test[FEATURE_COLS]

print(f"X shape: {X.shape} | X_test shape: {X_test.shape}")


# ─────────────────────────────────────────────
# 5. TRAIN ALL THREE MODELS
# ─────────────────────────────────────────────
models = {
    "RandomForest": RandomForestRegressor(
        n_estimators=300,
        max_depth=15,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
    ),
    "ExtraTrees": ExtraTreesRegressor(
        n_estimators=300,
        max_depth=15,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
    ),
    "XGBoost": XGBRegressor(
        n_estimators=500,
        learning_rate=0.05,
        max_depth=7,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1,
        verbosity=0,
    ),
    "LightGBM": LGBMRegressor(
        n_estimators=500,
        learning_rate=0.05,
        max_depth=7,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1,
        verbosity=-1,
    ),
    "CatBoost": CatBoostRegressor(
        iterations=500,
        learning_rate=0.05,
        depth=7,
        random_seed=42,
        verbose=0,
    ),
    "HistGBM": HistGradientBoostingRegressor(
        max_iter=500,
        learning_rate=0.05,
        max_depth=7,
        random_state=42,
    ),
}

results = {}
print("\nTraining models...\n")

for name, model in models.items():
    print(f"  Training {name}...", end=" ", flush=True)
    model.fit(X, y)

    preds = model.predict(X)
    mae  = mean_absolute_error(y, preds)
    rmse = mean_squared_error(y, preds) ** 0.5
    r2   = r2_score(y, preds)

    results[name] = {"mae": mae, "rmse": rmse, "r2": r2, "model": model}
    print(f"MAE={mae:.5f}  RMSE={rmse:.5f}  R²={r2:.4f}")


# ─────────────────────────────────────────────
# 6. PICK BEST MODEL & GENERATE SUBMISSION
# ─────────────────────────────────────────────
best_name  = max(results, key=lambda k: results[k]["r2"])
best_model = results[best_name]["model"]

print(f"\nBest model: {best_name}  (R²={results[best_name]['r2']:.4f})")

test_preds = best_model.predict(X_test)
test_preds = np.clip(test_preds, 0, 1)   # demand is normalised to [0, 1]

submission = pd.DataFrame({"Index": test["Index"], "demand": test_preds})
out_path   = os.path.join(BASE_DIR, "submission.csv")
submission.to_csv(out_path, index=False)
print(f"\nSubmission saved → {out_path}  ({len(submission)} rows)")


# ─────────────────────────────────────────────
# 7. SAVE BEST MODEL + ENCODERS FOR INFERENCE
# ─────────────────────────────────────────────
model_path   = os.path.join(BASE_DIR, "best_model.pkl")
encoder_path = os.path.join(BASE_DIR, "encoders.pkl")

with open(model_path, "wb") as f:
    pickle.dump(best_model, f)

with open(encoder_path, "wb") as f:
    pickle.dump({"encoders": encoders, "feature_cols": FEATURE_COLS}, f)

print(f"Model saved   → {model_path}")
print(f"Encoders saved→ {encoder_path}")


# ─────────────────────────────────────────────
# 8. PRINT FEATURE IMPORTANCES
# ─────────────────────────────────────────────
if hasattr(best_model, "feature_importances_"):
    fi = pd.Series(best_model.feature_importances_, index=FEATURE_COLS)
    fi = fi.sort_values(ascending=False)
    print("\nTop 10 feature importances:")
    print(fi.head(10).to_string())


print("\nDone!")