from flask import Blueprint

from app.routes.admin_routes import admin_bp
from app.routes.auth_routes import auth_bp
from app.routes.operator_routes import operator_bp
from app.routes.reviewer_routes import reviewer_bp
from app.routes.system_routes import system_bp

api_bp = Blueprint("api", __name__, url_prefix="/api")

api_bp.register_blueprint(system_bp)
api_bp.register_blueprint(auth_bp)
api_bp.register_blueprint(admin_bp)
api_bp.register_blueprint(operator_bp)
api_bp.register_blueprint(reviewer_bp)


def register_routes(app) -> None:
    app.register_blueprint(api_bp)
