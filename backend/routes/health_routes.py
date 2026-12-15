"""Health and service-status routes."""

from __future__ import annotations

from flask import Blueprint, jsonify
from sqlalchemy import text

from backend.config import DETECTION_METHODS, Settings
from backend.database.database import SessionLocal
from backend.services.sbert_model import sbert_available


health_bp = Blueprint("health", __name__)


@health_bp.route("/", methods=["GET"])
def home():
    return jsonify({
        "status": "success",
        "message": "Explainable Semantic Plagiarism Detection API",
        "workflow": "one document -> public web sources -> evidence report",
        "version": "2.1",
    })


@health_bp.route("/api/health", methods=["GET"])
def health_check():
    database = "ok"
    session = SessionLocal()
    try:
        session.execute(text("SELECT 1"))
    except Exception:
        database = "unavailable"
    finally:
        session.close()

    current_settings = Settings.from_environment()
    minilm_ready = sbert_available(current_settings.sbert_model_name)
    mpnet_ready = sbert_available(current_settings.mpnet_model_name)

    return jsonify({
        "status": "healthy" if database == "ok" else "degraded",
        "database": database,
        "tavily_configured": bool(current_settings.tavily_api_key),
        "firecrawl_configured": bool(current_settings.firecrawl_api_key),
        "sbert_available": minilm_ready,
        "models": {
            "all-MiniLM-L6-v2": minilm_ready,
            "all-mpnet-base-v2": mpnet_ready,
        },
        "defaults": {
            "detection_method": current_settings.detection_method,
            "alpha": round(current_settings.alpha, 4),
            "threshold": round(current_settings.detection_threshold, 4),
            "max_source_pages": current_settings.max_source_pages,
            "supported_methods": list(DETECTION_METHODS),
        },
    })
