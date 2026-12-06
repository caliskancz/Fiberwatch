# ==========================================
# FiberWatch - Machine Learning Training
# ==========================================

import os
import joblib

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier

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

FINAL_MODEL_PATH = os.path.join(
    MODEL_DIR,
    "random_forest.joblib"
)


# ==========================================
# LOAD PREPROCESSED DATA
# ==========================================

print("=" * 42)
print("FiberWatch Machine Learning Training")
print("=" * 42)

print("\nLoading preprocessed data...")

data = joblib.load(
    PREPROCESSED_DATA_PATH
)

X_train = data["X_train"]
X_test = data["X_test"]

y_train = data["y_train"]
y_test = data["y_test"]

X_train_scaled = data["X_train_scaled"]
X_test_scaled = data["X_test_scaled"]


# ==========================================
# HELPER FUNCTION
# ==========================================

def evaluate_model(model, X_train_data, X_test_data):
    """
    Train and evaluate a classification model.
    """

    model.fit(
        X_train_data,
        y_train
    )

    predictions = model.predict(
        X_test_data
    )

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

    return accuracy, precision, recall, f1


# ==========================================
# LOGISTIC REGRESSION
# ==========================================

print("\n--- Logistic Regression ---")

logistic_model = LogisticRegression(
    max_iter=1000,
    random_state=42
)

logistic_results = evaluate_model(
    logistic_model,
    X_train_scaled,
    X_test_scaled
)

print(
    f"Accuracy : {logistic_results[0]:.4f}"
)

print(
    f"Precision: {logistic_results[1]:.4f}"
)

print(
    f"Recall   : {logistic_results[2]:.4f}"
)

print(
    f"F1-score : {logistic_results[3]:.4f}"
)


# ==========================================
# DECISION TREE
# ==========================================

print("\n--- Decision Tree ---")

decision_tree_model = DecisionTreeClassifier(
    random_state=42
)

decision_tree_results = evaluate_model(
    decision_tree_model,
    X_train,
    X_test
)

print(
    f"Accuracy : {decision_tree_results[0]:.4f}"
)

print(
    f"Precision: {decision_tree_results[1]:.4f}"
)

print(
    f"Recall   : {decision_tree_results[2]:.4f}"
)

print(
    f"F1-score : {decision_tree_results[3]:.4f}"
)


# ==========================================
# RANDOM FOREST
# ==========================================

print("\n--- Random Forest ---")

random_forest_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

random_forest_results = evaluate_model(
    random_forest_model,
    X_train,
    X_test
)

print(
    f"Accuracy : {random_forest_results[0]:.4f}"
)

print(
    f"Precision: {random_forest_results[1]:.4f}"
)

print(
    f"Recall   : {random_forest_results[2]:.4f}"
)

print(
    f"F1-score : {random_forest_results[3]:.4f}"
)


# ==========================================
# KNN
# ==========================================

print("\n--- KNN ---")

knn_model = KNeighborsClassifier(
    n_neighbors=5
)

knn_results = evaluate_model(
    knn_model,
    X_train_scaled,
    X_test_scaled
)

print(
    f"Accuracy : {knn_results[0]:.4f}"
)

print(
    f"Precision: {knn_results[1]:.4f}"
)

print(
    f"Recall   : {knn_results[2]:.4f}"
)

print(
    f"F1-score : {knn_results[3]:.4f}"
)


# ==========================================
# MODEL COMPARISON
# ==========================================

results = {
    "Logistic Regression": logistic_results,
    "Decision Tree": decision_tree_results,
    "Random Forest": random_forest_results,
    "KNN": knn_results
}


print("\n" + "=" * 42)
print("Model Comparison")
print("=" * 42)

for model_name, metrics in results.items():

    print(
        f"\n{model_name}"
    )

    print(
        f"Accuracy : {metrics[0]:.4f}"
    )

    print(
        f"Precision: {metrics[1]:.4f}"
    )

    print(
        f"Recall   : {metrics[2]:.4f}"
    )

    print(
        f"F1-score : {metrics[3]:.4f}"
    )


# ==========================================
# FINAL MODEL SELECTION
# ==========================================

final_model = random_forest_model

final_results = random_forest_results


print("\n" + "=" * 42)
print("Final Model")
print("=" * 42)

print("\nFinal model: Random Forest")

print(
    f"Final Accuracy: "
    f"{final_results[0] * 100:.2f}%"
)

print(
    f"Final Precision: "
    f"{final_results[1] * 100:.2f}%"
)

print(
    f"Final Recall: "
    f"{final_results[2] * 100:.2f}%"
)

print(
    f"Final F1-score: "
    f"{final_results[3] * 100:.2f}%"
)


# ==========================================
# SAVE FINAL MODEL
# ==========================================

os.makedirs(
    MODEL_DIR,
    exist_ok=True
)

joblib.dump(
    final_model,
    FINAL_MODEL_PATH
)

print(
    "\nFinal Random Forest model saved successfully."
)

print(
    f"Saved to: {FINAL_MODEL_PATH}"
)

print("\nTraining completed successfully.")