import os
from datetime import timedelta
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


def _env_bool(env_key: str, default: bool = False) -> bool:
    raw = os.environ.get(env_key)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _resolve_path(env_key: str, default_relative: str) -> Path:
    raw = os.environ.get(env_key, default_relative)
    path = Path(raw)
    if not path.is_absolute():
        path = (BASE_DIR / path).resolve()
    return path


class BaseConfig:
    """Base Flask & SQLAlchemy configuration portable between SQLite and MySQL."""

    SECRET_KEY = os.environ.get("SECRET_KEY")
    JWT_SECRET_KEY = os.environ.get("JWT_SECRET_KEY")
    JWT_ALGORITHM = "HS256"
    JWT_ACCESS_EXPIRES = timedelta(hours=12)
    JWT_REMEMBER_EXPIRES = timedelta(days=7)
    RESET_TOKEN_EXPIRES_MINUTES = 30

    SQLALCHEMY_DATABASE_URI = os.environ.get(
        "DATABASE_URL",
        f"sqlite:///{(BASE_DIR / 'instance' / 'safe_sort.db').as_posix()}",
    )
    SQLALCHEMY_TRACK_MODIFICATIONS = False
    SQLALCHEMY_ENGINE_OPTIONS = {"pool_pre_ping": True}

    CORS_ORIGINS = [
        origin.strip()
        for origin in os.environ.get("CORS_ORIGINS", "http://localhost:5173").split(",")
        if origin.strip()
    ]

    MAX_CONTENT_LENGTH = int(os.environ.get("MAX_CONTENT_LENGTH", 10 * 1024 * 1024))
    ALLOWED_IMAGE_EXTENSIONS = {"jpg", "jpeg", "png", "webp"}

    UPLOAD_FOLDER = _resolve_path("UPLOAD_FOLDER", "uploads")
    GRADCAM_FOLDER = _resolve_path("GRADCAM_FOLDER", "gradcam")
    MODEL_DIR = _resolve_path("MODEL_DIR", "models")
    MEDBIN_DATASET_PATH = _resolve_path(
        "MEDBIN_DATASET_PATH", "../ml_training/dataset"
    )
    CALIBRATED_THRESHOLDS_PATH = _resolve_path(
        "CALIBRATED_THRESHOLDS_PATH", "models/v2/calibrated_thresholds_v2.json"
    )

    # Reversible feature flags (when False, preserves original baseline behaviour verbatim)
    USE_ROBUST_FOREGROUND_PREPROCESSING = _env_bool(
        "USE_ROBUST_FOREGROUND_PREPROCESSING", False
    )
    USE_FOREGROUND_AWARE_QUALITY = _env_bool(
        "USE_FOREGROUND_AWARE_QUALITY", False
    )
    USE_CALIBRATED_THRESHOLDS = _env_bool(
        "USE_CALIBRATED_THRESHOLDS", False
    )
    USE_GPU_KNN_AND_BATCHED_MC = _env_bool(
        "USE_GPU_KNN_AND_BATCHED_MC", True
    )


class DevelopmentConfig(BaseConfig):
    DEBUG = True


class TestingConfig(BaseConfig):
    TESTING = True
    DEBUG = False
    SQLALCHEMY_DATABASE_URI = "sqlite:///:memory:"
    SQLALCHEMY_ENGINE_OPTIONS = {}
    # Isolate unit & regression tests from host .env flags unless explicitly overridden
    USE_ROBUST_FOREGROUND_PREPROCESSING = False
    USE_FOREGROUND_AWARE_QUALITY = False
    USE_CALIBRATED_THRESHOLDS = False


class ProductionConfig(BaseConfig):
    DEBUG = False


CONFIG_MAP = {
    "development": DevelopmentConfig,
    "testing": TestingConfig,
    "production": ProductionConfig,
}
