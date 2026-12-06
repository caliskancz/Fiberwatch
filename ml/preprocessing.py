# ==========================================
# FiberWatch - Data Preprocessing
# ==========================================

import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from config.features import ML_FEATURES


# ==========================================
# PATH CONFIGURATION
# ==========================================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

DATA_PATH = os.path.join(
    BASE_DIR,
    "data",
    "gpon_dataset_v3.csv"
)

MODEL_DIR = os.path.join(
    BASE_DIR,
    "models"
)

PREPROCESSED_DATA_PATH = os.path.join(
    MODEL_DIR,
    "preprocessed_data.joblib"
)

SCALER_PATH = os.path.join(
    MODEL_DIR,
    "scaler.joblib"
)


# ==========================================
# DATA LOADING
# ==========================================

print("=" * 42)
print("FiberWatch Data Preprocessing")
print("=" * 42)

print("\nLoading dataset...")

df = pd.read_csv(DATA_PATH)

print(f"Dataset shape: {df.shape}")


# ==========================================
# FEATURE / TARGET SEPARATION
# ==========================================

X = df[ML_FEATURES]

y = df["label"]

print("\nFeature data shape:")
print(X.shape)

print("\nTarget data shape:")
print(y.shape)


# ==========================================
# TRAIN / TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining data shape:")
print(X_train.shape)

print("\nTesting data shape:")
print(X_test.shape)


# ==========================================
# FEATURE SCALING
# ==========================================

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)

X_test_scaled = scaler.transform(X_test)

print("\nScaled training data shape:")
print(X_train_scaled.shape)

print("\nScaled testing data shape:")
print(X_test_scaled.shape)


# ==========================================
# CREATE MODEL DIRECTORY
# ==========================================

os.makedirs(
    MODEL_DIR,
    exist_ok=True
)


# ==========================================
# SAVE PREPROCESSED DATA
# ==========================================

preprocessed_data = {
    "X_train": X_train,
    "X_test": X_test,
    "y_train": y_train,
    "y_test": y_test,
    "X_train_scaled": X_train_scaled,
    "X_test_scaled": X_test_scaled,
    "features": ML_FEATURES
}

joblib.dump(
    preprocessed_data,
    PREPROCESSED_DATA_PATH
)

joblib.dump(
    scaler,
    SCALER_PATH
)


# ==========================================
# COMPLETION MESSAGE
# ==========================================

print("\nPreprocessing completed successfully.")

print(
    f"Preprocessed data saved to: "
    f"{PREPROCESSED_DATA_PATH}"
)

print(
    f"Scaler saved to: "
    f"{SCALER_PATH}"
)