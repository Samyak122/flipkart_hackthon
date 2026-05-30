#!/usr/bin/env python
import sys
import os

print("Starting imports...", flush=True)

try:
    import pandas as pd
    print(f"pandas {pd.__version__} imported successfully")
except Exception as e:
    print(f"Error importing pandas: {e}")
    sys.exit(1)

try:
    import numpy as np
    print(f"numpy {np.__version__} imported successfully")
except Exception as e:
    print(f"Error importing numpy: {e}")
    sys.exit(1)

try:
    from sklearn.ensemble import RandomForestRegressor
    print("sklearn imported successfully")
except Exception as e:
    print(f"Error importing sklearn: {e}")
    sys.exit(1)

try:
    from xgboost import XGBRegressor
    print("xgboost imported successfully")
except Exception as e:
    print(f"Error importing xgboost: {e}")
    sys.exit(1)

try:
    from catboost import CatBoostRegressor
    print("catboost imported successfully")
except Exception as e:
    print(f"Error importing catboost: {e}")
    sys.exit(1)

print("All imports successful!")

# Now try loading the data
BASE_DIR = "e:\\MIT AOE\\hackthon\\flipkart"
train_path = os.path.join(BASE_DIR, "train.csv")
test_path = os.path.join(BASE_DIR, "test.csv")

print(f"Loading train from: {train_path}")
train = pd.read_csv(train_path)
print(f"Train shape: {train.shape}")

print(f"Loading test from: {test_path}")
test = pd.read_csv(test_path)
print(f"Test shape: {test.shape}")

print("Data loaded successfully!")
