from flask import jsonify
from werkzeug.exceptions import HTTPException
from app.extensions import db


def register_error_handlers(app) -> None:
    @app.errorhandler(400)
    def handle_bad_request(err):
        return jsonify({"error": getattr(err, "description", "Bad request.")}), 400

    @app.errorhandler(401)
    def handle_unauthorized(err):
        return jsonify({"error": "Authentication required."}), 401

    @app.errorhandler(403)
    def handle_forbidden(err):
        return jsonify({"error": "You do not have permission to access this resource."}), 403

    @app.errorhandler(404)
    def handle_not_found(err):
        return jsonify({"error": "Requested endpoint or record was not found."}), 404

    @app.errorhandler(405)
    def handle_method_not_allowed(err):
        return jsonify({"error": "HTTP method is not allowed for this endpoint."}), 405

    @app.errorhandler(413)
    def handle_file_too_large(err):
        return jsonify({"error": "Uploaded file exceeds the maximum allowed size (10 MB)."}), 413

    @app.errorhandler(Exception)
    def handle_unexpected_error(err):
        if isinstance(err, HTTPException):
            return jsonify({"error": err.description}), err.code
        db.session.rollback()
        app.logger.exception("Unhandled server exception")
        return jsonify({"error": "An internal server error occurred."}), 500
