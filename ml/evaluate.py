# ==========================================
# FiberWatch - Model Evaluation
# ==========================================

import os
import joblib
import numpy as np

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from sklearn.model_selection import cross_val_score, StratifiedKFold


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

DATA_PATH = os.path.join(
    MODEL_DIR,
    "preprocessed_data.joblib"
)

NORMAL_MODEL_PATH = os.path.join(
    MODEL_DIR,
    "random_forest.joblib"
)

OPTIMIZED_MODEL_PATH = os.path.join(
    MODEL_DIR,
    "optimized_random_forest.joblib"
)


# ==========================================
# LOAD DATA
# ==========================================

print("=" * 42)
print("FiberWatch Model Evaluation")
print("=" * 42)

print("\nLoading preprocessed data...")

data = joblib.load(DATA_PATH)

X_train = data["X_train"]
X_test = data["X_test"]

y_train = data["y_train"]
y_test = data["y_test"]


# ==========================================
# LOAD MODELS
# ==========================================

print("\nLoading models...")

normal_model = joblib.load(
    NORMAL_MODEL_PATH
)

optimized_model = joblib.load(
    OPTIMIZED_MODEL_PATH
)

print("Normal Random Forest loaded successfully.")
print("Optimized Random Forest loaded successfully.")


# ==========================================
# EVALUATION FUNCTION
# ==========================================

def evaluate_model(model, X_test, y_test):

    predictions = model.predict(X_test)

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

    return predictions, accuracy, precision, recall, f1


# ==========================================
# NORMAL RANDOM FOREST
# ==========================================

print("\n" + "=" * 42)
print("Normal Random Forest Evaluation")
print("=" * 42)

(
    normal_predictions,
    normal_accuracy,
    normal_precision,
    normal_recall,
    normal_f1
) = evaluate_model(
    normal_model,
    X_test,
    y_test
)

print(
    f"\nAccuracy : {normal_accuracy:.4f}"
)

print(
    f"Precision: {normal_precision:.4f}"
)

print(
    f"Recall   : {normal_recall:.4f}"
)

print(
    f"F1-score : {normal_f1:.4f}"
)


# ==========================================
# OPTIMIZED RANDOM FOREST
# ==========================================

print("\n" + "=" * 42)
print("Optimized Random Forest Evaluation")
print("=" * 42)

(
    optimized_predictions,
    optimized_accuracy,
    optimized_precision,
    optimized_recall,
    optimized_f1
) = evaluate_model(
    optimized_model,
    X_test,
    y_test
)

print(
    f"\nAccuracy : {optimized_accuracy:.4f}"
)

print(
    f"Precision: {optimized_precision:.4f}"
)

print(
    f"Recall   : {optimized_recall:.4f}"
)

print(
    f"F1-score : {optimized_f1:.4f}"
)


# ==========================================
# MODEL COMPARISON
# ==========================================

print("\n" + "=" * 42)
print("Model Comparison")
print("=" * 42)

print("\n                    Accuracy    F1-score")

print(
    f"Normal RF          "
    f"{normal_accuracy:.4f}      "
    f"{normal_f1:.4f}"
)

print(
    f"Optimized RF       "
    f"{optimized_accuracy:.4f}      "
    f"{optimized_f1:.4f}"
)


# ==========================================
# SELECT BEST MODEL
# ==========================================

# Production configuration is chosen before viewing test results.
best_model = optimized_model
best_predictions = optimized_predictions
best_model_name = "Documented Random Forest"
best_accuracy = optimized_accuracy
best_precision = optimized_precision
best_recall = optimized_recall
best_f1 = optimized_f1

print("\n" + "=" * 42)
print("Selected Final Model")
print("=" * 42)

print(
    f"\nSelected model: {best_model_name}"
)

print(
    f"Accuracy : {best_accuracy:.4f}"
)

print(
    f"Precision: {best_precision:.4f}"
)

print(
    f"Recall   : {best_recall:.4f}"
)

print(
    f"F1-score : {best_f1:.4f}"
)


# ==========================================
# CLASSIFICATION REPORT
# ==========================================

print("\n" + "=" * 42)
print("Classification Report")
print("=" * 42)

print(
    classification_report(
        y_test,
        best_predictions,
        target_names=[
            "Fault Class 0",
            "Fault Class 1",
            "Fault Class 2",
            "Fault Class 3",
            "Fault Class 4"
        ],
        zero_division=0
    )
)


# ==========================================
# CONFUSION MATRIX
# ==========================================

print("\n" + "=" * 42)
print("Confusion Matrix")
print("=" * 42)

matrix = confusion_matrix(
    y_test,
    best_predictions
)

print(matrix)


# ==========================================
# CROSS-VALIDATION
# ==========================================

print("\n" + "=" * 42)
print("Cross-Validation")
print("=" * 42)

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

cv_scores = cross_val_score(
    best_model,
    X_train,
    y_train,
    cv=cv,
    scoring="f1_weighted",
    n_jobs=-1
)

print("\nCross-validation F1-scores:")

for index, score in enumerate(
    cv_scores,
    start=1
):

    print(
        f"Fold {index}: {score:.4f}"
    )


cv_mean = np.mean(cv_scores)

cv_std = np.std(cv_scores)

print(
    f"\nMean Cross-Validation F1-score: "
    f"{cv_mean:.4f}"
)

print(
    f"Cross-Validation Standard Deviation: "
    f"{cv_std:.4f}"
)


# ==========================================
# ERROR ANALYSIS
# ==========================================

print("\n" + "=" * 42)
print("Classification Error Analysis")
print("=" * 42)

total_samples = len(y_test)

correct_predictions = np.sum(
    y_test.values == best_predictions
)

incorrect_predictions = (
    total_samples - correct_predictions
)

accuracy_percentage = (
    correct_predictions /
    total_samples
) * 100

error_percentage = (
    incorrect_predictions /
    total_samples
) * 100


print(
    f"\nTotal test samples: "
    f"{total_samples}"
)

print(
    f"Correct predictions: "
    f"{correct_predictions}"
)

print(
    f"Incorrect predictions: "
    f"{incorrect_predictions}"
)

print(
    f"\nCorrect prediction rate: "
    f"{accuracy_percentage:.2f}%"
)

print(
    f"Error rate: "
    f"{error_percentage:.2f}%"
)


# ==========================================
# COMPLETION
# ==========================================

print("\n" + "=" * 42)
print("Evaluation Completed Successfully")
print("=" * 42)