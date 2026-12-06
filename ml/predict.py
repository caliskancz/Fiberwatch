"""FiberWatch prediction service."""

from pathlib import Path
import math

import joblib
import pandas as pd
from ml.validation import validate_measurements, MeasurementValidationError


BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = BASE_DIR / "models" / "production_model.joblib"


FEATURES = [
    "extra_loss_dB",
    "osnr_dB",
    "q_dB",
    "log10_pre_fec_ber",
    "rx_power_dBm",
]


def load_model():
    """Load the promoted production model."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Production model not found: {MODEL_PATH}"
        )

    return joblib.load(MODEL_PATH)


def predict_fault(
    extra_loss_dB,
    osnr_dB,
    q_dB,
    pre_fec_ber,
    rx_power_dBm,
):
    """
    Predict GPON fault class.

    The technician enters the raw Pre-FEC BER value.
    The model receives log10(Pre-FEC BER), because that
    is the representation used during model training.
    """

    # --------------------------------------------------------
    # Validate Pre-FEC BER
    # --------------------------------------------------------

    if not math.isfinite(pre_fec_ber) or not 0 < pre_fec_ber < 1:
        raise ValueError(
            "Pre-FEC BER must be finite and strictly between 0 and 1."
        )

    # --------------------------------------------------------
    # Convert raw BER to log10(BER)
    # --------------------------------------------------------

    log10_pre_fec_ber = math.log10(pre_fec_ber)

    # --------------------------------------------------------
    # Create DataFrame with EXACT training feature names
    # --------------------------------------------------------

    input_data = pd.DataFrame(
        [
            {
                "extra_loss_dB": float(extra_loss_dB),
                "osnr_dB": float(osnr_dB),
                "q_dB": float(q_dB),
                "log10_pre_fec_ber": float(log10_pre_fec_ber),
                "rx_power_dBm": float(rx_power_dBm),
            }
        ],
        columns=FEATURES,
    )

    # --------------------------------------------------------
    # Load model
    # --------------------------------------------------------

    input_data = validate_measurements(input_data.iloc[0].to_dict())
    model = load_model()

    # --------------------------------------------------------
    # Prediction
    # --------------------------------------------------------

    prediction = int(model.predict(input_data)[0])

    probabilities = model.predict_proba(input_data)[0]

    probability_map = {
        int(class_id): float(probability)
        for class_id, probability in zip(
            model.classes_,
            probabilities,
        )
    }

    confidence = probability_map[prediction]

    # --------------------------------------------------------
    # Result
    # --------------------------------------------------------

    return {
        "prediction": prediction,
        "fault_name": f"Fault Class {prediction}",
        "confidence": confidence,
        "probabilities": probability_map,
        "log10_pre_fec_ber": log10_pre_fec_ber,
    }


if __name__ == "__main__":

    print("=" * 50)
    print("FiberWatch Prediction Service")
    print("=" * 50)

    # Example measurement
    example = {
        "extra_loss_dB": -0.013499,
        "osnr_dB": 19.747973,
        "q_dB": 19.613336,
        "pre_fec_ber": 10 ** (-21.24935),
        "rx_power_dBm": -10.029713,
    }

    result = predict_fault(**example)

    print()
    print("Input Pre-FEC BER:")
    print(example["pre_fec_ber"])

    print()
    print("Converted log10(Pre-FEC BER):")
    print(result["log10_pre_fec_ber"])

    print()
    print("Predicted Fault Class:")
    print(result["prediction"])

    print()
    print("Prediction Confidence:")
    print(f"{result['confidence']:.2%}")

    print()
    print("Class Probabilities:")

    for class_id, probability in result["probabilities"].items():
        print(
            f"Class {class_id}: "
            f"{probability:.2%}"
        )

    print()
    print("=" * 50)
    print("Prediction completed successfully.")
    print("=" * 50)