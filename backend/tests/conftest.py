import secrets
import tempfile
from pathlib import Path

import pytest

from app import create_app
from app.cli import provision_admin_account
from app.extensions import db


@pytest.fixture
def app():
    temp_dir = tempfile.TemporaryDirectory()
    base_tmp = Path(temp_dir.name)

    application = create_app(
        "testing",
        test_config={
            "SECRET_KEY": secrets.token_hex(32),
            "JWT_SECRET_KEY": secrets.token_hex(32),
            "SQLALCHEMY_DATABASE_URI": f"sqlite:///{(base_tmp / 'test.db').as_posix()}",
            "UPLOAD_FOLDER": base_tmp / "uploads",
            "GRADCAM_FOLDER": base_tmp / "gradcam",
            "MODEL_DIR": base_tmp / "models",
            "MEDBIN_DATASET_PATH": base_tmp / "missing_medbin",
        },
    )

    with application.app_context():
        yield application
        db.session.remove()
        db.drop_all()
        db.engine.dispose()

    temp_dir.cleanup()


@pytest.fixture
def client(app):
    return app.test_client()


@pytest.fixture
def admin_user(app):
    with app.app_context():
        return provision_admin_account(
            "System Admin", "admin@safesort.test", "AdminPass123"
        )


def auth_headers(token: str) -> dict:
    return {"Authorization": f"Bearer {token}"}
