"""Flask application factory for Explainable Semantic Plagiarism Detection."""

from __future__ import annotations

import logging
from pathlib import Path

from flask import Flask, jsonify
from flask_cors import CORS

from backend.config import Settings
from backend.database.database import initialize_database
from backend.routes.analysis_routes import analysis_bp
from backend.routes.health_routes import health_bp
from backend.routes.history_routes import history_bp
from backend.services.plagiarism_pipeline import (
    analyze_document_pair_detailed,
    analyze_web_document,
)


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
UPLOAD_FOLDER = Path(__file__).resolve().parent.parent / "data" / "uploads"


def create_app() -> Flask:
    app = Flask(__name__)
    CORS(app)
    settings = Settings.from_environment()
    app.config["MAX_CONTENT_LENGTH"] = settings.max_file_size_bytes
    app.config["UPLOAD_FOLDER"] = str(UPLOAD_FOLDER)
    initialize_database()

    @app.errorhandler(400)
    def bad_request(error):
        return jsonify({"status": "error", "message": str(getattr(error, "description", "Bad request."))}), 400

    @app.errorhandler(404)
    def not_found(_error):
        return jsonify({"status": "error", "message": "Resource not found."}), 404

    @app.errorhandler(413)
    def request_too_large(_error):
        return jsonify({"status": "error", "message": "File exceeds the configured upload size limit."}), 413

    @app.errorhandler(500)
    def server_error(_error):
        return jsonify({"status": "error", "message": "Internal server error occurred."}), 500

    app.register_blueprint(health_bp)
    app.register_blueprint(analysis_bp)
    app.register_blueprint(history_bp)
    return app


app = create_app()


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
