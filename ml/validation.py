"""Validation boundary between external measurements and the ML model."""

from collections.abc import Mapping
import math
import pandas as pd

from config.features import FEATURES, ML_FEATURES


class MeasurementValidationError(ValueError):
    """Raised when measurements are incomplete or physically implausible."""


def validate_measurements(measurements: Mapping[str, object]) -> pd.DataFrame:
    missing = [feature for feature in ML_FEATURES if feature not in measurements]
    if missing:
        raise MeasurementValidationError(f"Missing required measurements: {', '.join(missing)}.")

    values = {}
    for feature in ML_FEATURES:
        try:
            value = float(measurements[feature])
        except (TypeError, ValueError) as error:
            raise MeasurementValidationError(f"{FEATURES[feature]['display_name']} must be numeric.") from error
        if not math.isfinite(value):
            raise MeasurementValidationError(f"{FEATURES[feature]['display_name']} must be a finite number.")
        definition = FEATURES[feature]
        if not definition["min"] <= value <= definition["max"]:
            raise MeasurementValidationError(
                f"{definition['display_name']} must be between {definition['min']} and {definition['max']} {definition['unit']}."
            )
        values[feature] = value
    return pd.DataFrame([values], columns=ML_FEATURES)
