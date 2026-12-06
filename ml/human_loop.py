"""Controlled retraining with verified technician feedback."""

import argparse
import json
import shutil
from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

from config.features import ML_FEATURES
from database.db import get_training_feedback_candidates, init_database


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "gpon_dataset_v3.csv"
MODELS_DIR = ROOT / "models"
ARCHIVE_DIR = MODELS_DIR / "archives"
METRICS_PATH = MODELS_DIR / "metrics.json"
CURRENT_MODEL_PATH = MODELS_DIR / "production_model.joblib"


def load_metrics():
    if METRICS_PATH.exists():
        return json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    return {}


def save_metrics(metrics):
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")


def independent_test_split():
    df = pd.read_csv(DATA_PATH)
    _, test = train_test_split(
        df,
        test_size=0.20,
        stratify=df["label"],
        random_state=42,
    )
    return test[ML_FEATURES], test["label"]


def evaluate(model, X_test, y_test):
    predictions = model.predict(X_test)
    return {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(precision_score(y_test, predictions, average="weighted", zero_division=0)),
        "recall": float(recall_score(y_test, predictions, average="weighted", zero_division=0)),
        "weighted_f1": float(f1_score(y_test, predictions, average="weighted", zero_division=0)),
        "macro_f1": float(f1_score(y_test, predictions, average="macro", zero_division=0)),
    }


def retrain(min_candidates=20):
    init_database()
    candidates = get_training_feedback_candidates()

    if len(candidates) < min_candidates:
        return {
            "promoted": False,
            "reason": f"Need at least {min_candidates} verified feedback records; found {len(candidates)}.",
        }

    df = pd.read_csv(DATA_PATH)
    train_df, _ = train_test_split(
        df,
        test_size=0.20,
        stratify=df["label"],
        random_state=42,
    )

    feedback_df = pd.DataFrame(candidates)
    combined = pd.concat(
        [train_df[ML_FEATURES + ["label"]], feedback_df],
        ignore_index=True,
    )

    X_test, y_test = independent_test_split()
    current_model = joblib.load(CURRENT_MODEL_PATH)

    candidate_model = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=2,
    )
    candidate_model.fit(combined[ML_FEATURES], combined["label"])

    current_metrics = evaluate(current_model, X_test, y_test)
    candidate_metrics = evaluate(candidate_model, X_test, y_test)

    current = load_metrics()
    old_version = str(current.get("version", "prototype-v2"))
    version = f"human-loop-{datetime.now().strftime('%Y%m%d%H%M%S')}"

    improved = (
        candidate_metrics["weighted_f1"] >= current_metrics["weighted_f1"]
        and candidate_metrics["macro_f1"] >= current_metrics["macro_f1"]
    )

    if not improved:
        return {
            "promoted": False,
            "reason": "Candidate did not match or improve both weighted F1 and macro F1 on the independent test.",
            "current_on_independent_test": current_metrics,
            "candidate_on_independent_test": candidate_metrics,
            "verified_feedback_count": len(candidates),
        }

    ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
    candidate_path = ARCHIVE_DIR / f"{version}.joblib"
    joblib.dump(candidate_model, candidate_path)

    old_backup = ARCHIVE_DIR / f"rollback-{old_version}.joblib"
    shutil.copy2(CURRENT_MODEL_PATH, old_backup)
    shutil.copy2(candidate_path, CURRENT_MODEL_PATH)

    candidate_metadata = {
        **current,
        "name": "Random Forest (human-loop candidate)",
        "version": version,
        "previous_version": old_version,
        "independent_test": True,
        "verified_feedback_count": len(candidates),
        "accuracy": candidate_metrics["accuracy"],
        "precision": candidate_metrics["precision"],
        "recall": candidate_metrics["recall"],
        "f1": candidate_metrics["weighted_f1"],
        "macro_f1": candidate_metrics["macro_f1"],
        "parameters": {
            "n_estimators": 100,
            "max_depth": 10,
            "min_samples_split": 5,
            "min_samples_leaf": 2,
            "random_state": 42,
        },
        "current_metrics_on_independent_test": current_metrics,
        "candidate_metrics_on_independent_test": candidate_metrics,
    }
    save_metrics(candidate_metadata)

    return {
        "promoted": True,
        "version": version,
        "previous_version": old_version,
        "verified_feedback_count": len(candidates),
        "current_on_independent_test": current_metrics,
        "candidate_on_independent_test": candidate_metrics,
    }


def rollback(version):
    ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
    backup = ARCHIVE_DIR / f"rollback-{version}.joblib"
    if not backup.exists():
        return {"rolled_back": False, "reason": f"No rollback archive found for {version}."}

    shutil.copy2(backup, CURRENT_MODEL_PATH)
    metrics = load_metrics()
    rolled_back_from = metrics.get("version")
    metrics["version"] = version
    metrics["rolled_back_from"] = rolled_back_from
    save_metrics(metrics)
    return {"rolled_back": True, "version": version}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--min-candidates", type=int, default=20)
    parser.add_argument("--rollback", type=str)
    parser.add_argument("--list-backups", action="store_true")
    args = parser.parse_args()

    if args.rollback:
        print(json.dumps(rollback(args.rollback), indent=2))
    elif args.list_backups:
        files = sorted(ARCHIVE_DIR.glob("rollback-*.joblib")) if ARCHIVE_DIR.exists() else []
        print(json.dumps([file.stem.replace("rollback-", "") for file in files], indent=2))
    else:
        print(json.dumps(retrain(args.min_candidates), indent=2))


if __name__ == "__main__":
    main()
