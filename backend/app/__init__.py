import os
import secrets
from pathlib import Path

from dotenv import load_dotenv
from flask import Flask
from flask_cors import CORS

from app.cli import register_cli_commands
from app.extensions import db
from app.routes import register_routes
from app.services.bootstrap_service import ensure_default_metadata
from app.utils.errors import register_error_handlers
from config.settings import CONFIG_MAP


def _ensure_directories(app: Flask) -> None:
    for key in ("UPLOAD_FOLDER", "GRADCAM_FOLDER", "MODEL_DIR"):
        Path(app.config[key]).mkdir(parents=True, exist_ok=True)
    db_uri = app.config.get("SQLALCHEMY_DATABASE_URI", "")
    if db_uri.startswith("sqlite:///") and not db_uri.endswith(":memory:"):
        sqlite_path = Path(db_uri.replace("sqlite:///", "", 1))
        sqlite_path.parent.mkdir(parents=True, exist_ok=True)


def create_app(config_name: str | None = None, test_config: dict | None = None) -> Flask:
    backend_root = Path(__file__).resolve().parent.parent
    load_dotenv(backend_root / ".env")

    env_name = config_name or os.environ.get("FLASK_ENV", "development")
    config_cls = CONFIG_MAP.get(env_name, CONFIG_MAP["development"])

    app = Flask(__name__)
    app.config.from_object(config_cls)

    if test_config:
        app.config.update(test_config)

    if app.config.get("TESTING"):
        # Ephemeral random keys per test process so no secret is hardcoded
        app.config.setdefault("SECRET_KEY", secrets.token_hex(32))
        app.config.setdefault("JWT_SECRET_KEY", secrets.token_hex(32))
        if not app.config.get("SECRET_KEY"):
            app.config["SECRET_KEY"] = secrets.token_hex(32)
        if not app.config.get("JWT_SECRET_KEY"):
            app.config["JWT_SECRET_KEY"] = secrets.token_hex(32)
    else:
        if not app.config.get("SECRET_KEY") or not app.config.get("JWT_SECRET_KEY"):
            raise RuntimeError(
                "Missing SECRET_KEY or JWT_SECRET_KEY. Copy backend/.env.example to backend/.env "
                "and configure strong random secret values."
            )

    _ensure_directories(app)

    db.init_app(app)
    CORS(
        app,
        resources={r"/api/*": {"origins": app.config["CORS_ORIGINS"]}},
        supports_credentials=False,
    )

    register_routes(app)
    register_error_handlers(app)
    register_cli_commands(app)

    with app.app_context():
        db.create_all()
        ensure_default_metadata()

    return app
