"""CVInsight Application Factory."""
from __future__ import annotations

import os
from flask import Flask, jsonify

from app.config import settings
from app.repository import check_db_health, init_db


def create_app() -> Flask:
    """Create and configure the Flask application instance."""
    root_dir = os.path.dirname(os.path.dirname(__file__))
    app = Flask(
        __name__,
        template_folder=os.path.join(root_dir, "templates"),
    )
    app.secret_key = settings.secret_key
    app.config["UPLOAD_FOLDER"] = settings.upload_folder
    app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB max upload
    app.config["SESSION_COOKIE_HTTPONLY"] = True
    app.config["SESSION_COOKIE_SAMESITE"] = "Lax"

    os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)
    init_db()

    from app.routes.auth import auth_bp, get_current_recruiter
    from app.routes.chat import chat_bp
    from app.routes.matcher import matcher_bp

    app.register_blueprint(auth_bp)
    app.register_blueprint(matcher_bp)
    app.register_blueprint(chat_bp)

    @app.context_processor
    def inject_recruiter():
        return {"current_recruiter": get_current_recruiter()}

    @app.route("/health", methods=["GET"])
    def health():
        db_status = check_db_health()
        status_code = 200 if db_status["healthy"] else 503
        return (
            jsonify(
                {
                    "status": "ok" if db_status["healthy"] else "degraded",
                    "database": "ok" if db_status["healthy"] else "error",
                    "candidates_count": db_status["candidates_count"],
                    "recruiters_count": db_status["recruiters_count"],
                }
            ),
            status_code,
        )

    return app
