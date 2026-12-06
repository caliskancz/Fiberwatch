# ==========================================
# FiberWatch - Model Promotion
# ==========================================

import os
import shutil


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

SOURCE_MODEL = os.path.join(
    MODEL_DIR,
    "optimized_random_forest.joblib"
)

PRODUCTION_MODEL = os.path.join(
    MODEL_DIR,
    "production_model.joblib"
)


# ==========================================
# CHECK SOURCE MODEL
# ==========================================

if not os.path.exists(SOURCE_MODEL):

    raise FileNotFoundError(
        "Optimized Random Forest model "
        "could not be found."
    )


# ==========================================
# PROMOTE MODEL
# ==========================================

shutil.copy2(
    SOURCE_MODEL,
    PRODUCTION_MODEL
)


print("=" * 42)
print("FiberWatch Model Promotion")
print("=" * 42)

print(
    "\nProduction model selected:"
)

print(
    "Optimized Random Forest"
)

print(
    f"\nProduction model saved to:"
)

print(
    PRODUCTION_MODEL
)

print(
    "\nModel promotion completed successfully."
)