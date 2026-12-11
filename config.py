"""Central configuration for DrishtiAI."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
APTOS_DIR = DATA_DIR / "aptos"
BINARY_APTOS_DIR = DATA_DIR / "APTOS 2019 (Original) (Binary)"
UPLOAD_DIR = DATA_DIR / "uploads"
DB_PATH = DATA_DIR / "drishti_ai.db"

SAVED_MODELS_DIR = BASE_DIR / "saved_models"
BINARY_SAVED_MODELS_DIR = SAVED_MODELS_DIR / "binary"
BINARY_MODEL_PATH = BINARY_SAVED_MODELS_DIR / "best_model.pt"
BINARY_EVAL_REPORT_PATH = BINARY_SAVED_MODELS_DIR / "evaluation_report.json"
MODEL_PATH = SAVED_MODELS_DIR / "best_model.pt"
EVAL_REPORT_PATH = SAVED_MODELS_DIR / "evaluation_report.json"

ASSETS_DIR = BASE_DIR / "assets"
STYLES_PATH = ASSETS_DIR / "styles.css"
FONTS_DIR = ASSETS_DIR / "fonts"

DOCS_DIR = BASE_DIR / "docs"
SCHEMA_PATH = BASE_DIR / "database" / "schema.sql"

# Model and screening configuration
APP_NAME = "DrishtiAI"
APP_SUBTITLE = "Explainable Diabetic Retinopathy Screening Support"
IMG_SIZE = 224
NUM_CLASSES = 5
DR_CLASSES = {
    0: "No DR",
    1: "Mild NPDR",
    2: "Moderate NPDR",
    3: "Severe NPDR",
    4: "Proliferative DR",
}
REFERABLE_MIN_GRADE = 2
DEFAULT_REFERABLE_THRESHOLD = 0.35
REFERRAL_PRIORITIES = (
    "Routine",
    "Moderate (Within 4 weeks)",
    "Urgent (Within 1 week)",
    "Immediate (Within 48 hours)",
)
REFERRAL_STATUSES = ("Pending", "Seen", "Missed")
SCREENING_TIERS = (
    "No referable DR",
    "Possible referable DR",
    "Ungradable image",
    "Uncertain result",
    "No AI result",
)
IMAGE_QUALITY_STATUSES = ("Not assessed", "Passed", "Failed", "Mixed")
HUMAN_REVIEW_STATUSES = ("Not reviewed", "Pending", "Reviewed")
IMAGE_RETENTION_POLICY = "Screening uploads remain session-only and are never saved."

# White / Navy / Teal theme palette
COLORS = {
    "bg_white": "#FFFFFF",
    "bg_subtle": "#F8FAFC",
    "navy": "#0B2545",
    "navy_mid": "#133B6B",
    "teal": "#0D9488",
    "teal_dark": "#0F766E",
    "teal_light": "#CCFBF1",
    "text_dark": "#0F172A",
    "text_muted": "#475569",
    "border": "#E2E8F0",
    "warning_bg": "#FEF3C7",
    "warning_border": "#D97706",
    "danger_bg": "#FEE2E2",
    "danger_border": "#DC2626",
}

CLINICAL_DISCLAIMER = (
    "Screening decision support only — NOT a medical diagnosis. "
    "All referable, unsure, or symptomatic cases must be evaluated by a qualified ophthalmologist."
)

APTOS_DOMAIN_DISCLAIMER = (
    "Model training data (APTOS 2019) comes from hospital desktop fundus cameras. "
    "Performance on smartphone or portable-camera images from rural camps is not validated "
    "and requires prospective local validation before any clinical deployment."
)


def is_demo_mode() -> bool:
    """Return True when the five-grade screening model is not present locally."""
    return not MODEL_PATH.is_file()


def has_binary_model() -> bool:
    """Return True when the separate binary evaluation model is present locally."""
    return BINARY_MODEL_PATH.is_file()


def ensure_directories() -> None:
    """Create required runtime directories if they do not exist."""
    for directory in (DATA_DIR, UPLOAD_DIR, SAVED_MODELS_DIR, ASSETS_DIR, FONTS_DIR, DOCS_DIR):
        directory.mkdir(parents=True, exist_ok=True)
