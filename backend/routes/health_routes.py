"""Health and service-status routes."""

from __future__ import annotations

from flask import Blueprint, jsonify

from backend.config import DETECTION_METHODS, Settings
from backend.database.database import cloud_history_configured, get_history_backend
from backend.services.sbert_model import sbert_available


health_bp = Blueprint("health", __name__)


@health_bp.route("/", methods=["GET"])
def home():
    _store, storage_mode, is_persistent = get_history_backend()
    return jsonify({
        "status": "success",
        "message": "Explainable Semantic Plagiarism Detection API",
        "workflow": "one document -> public web sources -> evidence report",
        "storage": storage_mode,
        "persistent_history": is_persistent,
        "local_database": "disabled",
        "version": "2.3",
    })


@health_bp.route("/api/health", methods=["GET"])
def health_check():
    current_settings = Settings.from_environment()
    minilm_ready = sbert_available(current_settings.sbert_model_name)
    mpnet_ready = sbert_available(current_settings.mpnet_model_name)
    _store, storage_mode, is_persistent = get_history_backend()

    return jsonify({
        "status": "healthy",
        "storage": storage_mode,
        "persistent_history": is_persistent,
        "cloud_history_configured": cloud_history_configured(),
        "database": "cloud_supabase" if is_persistent else "disabled",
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
