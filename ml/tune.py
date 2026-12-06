# ==========================================
# FiberWatch - Random Forest Hyperparameter Tuning
# ==========================================

import os
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)


# ==========================================
# PATH CONFIGURATION
# ==========================================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

MODEL_DIR = os.path.join(
    BASE_DIR,
    "models"
)

PREPROCESSED_DATA_PATH = os.path.join(
    MODEL_DIR,
    "preprocessed_data.joblib"
)

OPTIMIZED_MODEL_PATH = os.path.join(
    MODEL_DIR,
    "optimized_random_forest.joblib"
)


# ==========================================
# LOAD DATA
# ==========================================

print("=" * 42)
print("FiberWatch Random Forest Tuning")
print("=" * 42)

print("\nLoading preprocessed data...")

data = joblib.load(
    PREPROCESSED_DATA_PATH
)

X_train = data["X_train"]
X_test = data["X_test"]

y_train = data["y_train"]
y_test = data["y_test"]


# ==========================================
# RANDOM FOREST
# ==========================================

random_forest = RandomForestClassifier(
    random_state=42,
    n_jobs=-1
)


# ==========================================
# PARAMETER GRID
# ==========================================

parameter_grid = {
    "n_estimators": [
        100,
        200
    ],

    "max_depth": [
        None,
        10,
        20
    ],

    "min_samples_split": [
        2,
        5
    ],

    "min_samples_leaf": [
        1,
        2
    ]
}


# ==========================================
# GRID SEARCH
# ==========================================

print("\nStarting hyperparameter tuning...")

grid_search = GridSearchCV(
    estimator=random_forest,
    param_grid=parameter_grid,
    scoring="f1_weighted",
    cv=5,
    n_jobs=-1,
    verbose=1
)

grid_search.fit(
    X_train,
    y_train
)


# ==========================================
# BEST PARAMETERS
# ==========================================

print("\nHyperparameter tuning completed.")

print("\nBest Parameters:")

print(
    grid_search.best_params_
)

print("\nBest Cross-Validation F1-score:")

print(
    f"{grid_search.best_score_:.4f}"
)


# ==========================================
# OPTIMIZED MODEL
# ==========================================

optimized_model = grid_search.best_estimator_

predictions = optimized_model.predict(
    X_test
)


# ==========================================
# EVALUATION
# ==========================================

accuracy = accuracy_score(
    y_test,
    predictions
)

precision = precision_score(
    y_test,
    predictions,
    average="weighted",
    zero_division=0
)

recall = recall_score(
    y_test,
    predictions,
    average="weighted",
    zero_division=0
)

f1 = f1_score(
    y_test,
    predictions,
    average="weighted",
    zero_division=0
)


# ==========================================
# RESULTS
# ==========================================

print("\n" + "=" * 42)
print("Optimized Random Forest Evaluation")
print("=" * 42)

print(
    f"\nAccuracy : {accuracy:.4f}"
)

print(
    f"Precision: {precision:.4f}"
)

print(
    f"Recall   : {recall:.4f}"
)

print(
    f"F1-score : {f1:.4f}"
)

print(
    f"\nAccuracy Percentage: {accuracy * 100:.2f}%"
)

print(
    f"F1-score Percentage: {f1 * 100:.2f}%"
)


# ==========================================
# SAVE OPTIMIZED MODEL
# ==========================================

joblib.dump(
    optimized_model,
    OPTIMIZED_MODEL_PATH
)

print(
    "\nOptimized Random Forest model saved successfully."
)

print(
    f"Saved to: {OPTIMIZED_MODEL_PATH}"
)

print("\nTuning completed successfully.")