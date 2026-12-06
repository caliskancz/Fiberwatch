"""Central configuration for prototype input features and fault labels."""

FEATURES = {
    "extra_loss_dB": {"display_name": "Extra Optical Loss", "unit": "dB", "default": 2.5, "step": 0.1, "min": -5.0, "max": 50.0, "ml_feature": True},
    "osnr_dB": {"display_name": "OSNR", "unit": "dB", "default": 15.2, "step": 0.1, "min": -1.0, "max": 80.0, "ml_feature": True},
    "q_dB": {"display_name": "Q-factor", "unit": "dB", "default": 15.0, "step": 0.1, "min": -1.0, "max": 50.0, "ml_feature": True},
    "log10_pre_fec_ber": {"display_name": "Log10 Pre-FEC BER", "unit": "", "default": -10.0, "step": 0.1, "min": -300.0, "max": 0.0, "ml_feature": True},
    "rx_power_dBm": {"display_name": "RX Power", "unit": "dBm", "default": -13.5, "step": 0.1, "min": -50.0, "max": 10.0, "ml_feature": True},
}

ML_FEATURES = [name for name, definition in FEATURES.items() if definition["ml_feature"]]
TARGET_COLUMN = "label"
FAULT_CLASSES = {class_id: f"Fault Class {class_id}" for class_id in range(5)}
MODEL_METADATA = {
    "name": "Optimized Random Forest",
    "version": "prototype-v1",
    "accuracy": 0.9326,
    "precision": 0.9333,
    "recall": 0.9326,
    "f1": 0.9317,
    "cv_f1": 0.9265,
    "cv_std": 0.0082,
}

STATUSES = ("New", "In Progress", "Resolved", "Closed")

# Metrics belong to the rebuilt model, not a hard-coded display.
from pathlib import Path
import json
_metrics_path = Path(__file__).resolve().parents[1] / 'models' / 'metrics.json'
if _metrics_path.exists():
    MODEL_METADATA = json.loads(_metrics_path.read_text())
