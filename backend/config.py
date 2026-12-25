"""Central configuration for the Indian Sign Language Recognition System."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
LIBRARY_DIR = DATA_DIR / "library"
MANIFEST_FILE = DATA_DIR / "dataset_manifest.json"
ATTRIBUTIONS_FILE = DATA_DIR / "ATTRIBUTIONS.md"

MODELS_DIR = PROJECT_ROOT / "models"
STATIC_MODEL_PATH = MODELS_DIR / "static_isl_model.keras"
STATIC_SKLEARN_FALLBACK_PATH = MODELS_DIR / "static_isl_model.joblib"
STATIC_SCALER_PATH = MODELS_DIR / "static_scaler.joblib"
STATIC_LABELS_PATH = MODELS_DIR / "static_labels.json"

DYNAMIC_MODEL_PATH = MODELS_DIR / "dynamic_isl_model.keras"
DYNAMIC_SKLEARN_FALLBACK_PATH = MODELS_DIR / "dynamic_isl_model.joblib"
DYNAMIC_SCALER_PATH = MODELS_DIR / "dynamic_scaler.joblib"
DYNAMIC_LABELS_PATH = MODELS_DIR / "dynamic_labels.json"

METRICS_PATH = MODELS_DIR / "model_metrics.json"

FRONTEND_DIST_DIR = PROJECT_ROOT / "frontend" / "dist"

# Feature extraction configuration
# 2 hands x 21 landmarks x 3 coords (x, y, z) + 2 presence flags = 128 features
NUM_HANDS = 2
NUM_LANDMARKS = 21
COORDS_PER_LANDMARK = 3
HAND_FEATURE_DIM = NUM_HANDS * NUM_LANDMARKS * COORDS_PER_LANDMARK + NUM_HANDS  # 128

# Dynamic gesture sequence configuration
SEQUENCE_LENGTH = 30  # frames per dynamic gesture sequence

# Live recognition stability defaults (configurable from UI/API)
DEFAULT_CONFIDENCE_THRESHOLD = 0.60
DEFAULT_DYNAMIC_CONFIDENCE_THRESHOLD = 0.65
DEFAULT_SMOOTHING_WINDOW = 6
DEFAULT_STABILITY_REQUIRED = 3

# Ensure core directories exist at import time
for _d in (DATA_DIR, RAW_DIR, PROCESSED_DIR, LIBRARY_DIR, MODELS_DIR):
    _d.mkdir(parents=True, exist_ok=True)
