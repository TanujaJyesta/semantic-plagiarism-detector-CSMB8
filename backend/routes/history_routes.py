"""History listing, inspection, and deletion API routes."""

from __future__ import annotations

import logging

from flask import Blueprint, jsonify

from backend.services.history_service import (
    clear_all_analyses,
    delete_analysis_by_id,
    get_all_analyses,
    get_analysis_by_id,
)


LOGGER = logging.getLogger(__name__)
history_bp = Blueprint("history", __name__)


@history_bp.route("/api/history", methods=["GET"])
def history():
    try:
        analyses = get_all_analyses()
        return jsonify({"status": "success", "total": len(analyses), "analyses": analyses})
    except Exception:
        LOGGER.exception("History list failed")
        return jsonify({"status": "error", "message": "Analysis history is unavailable."}), 500


@history_bp.route("/api/history/<int:analysis_id>", methods=["GET"])
def analysis_details(analysis_id: int):
    try:
        analysis = get_analysis_by_id(analysis_id)
        if analysis is None:
            return jsonify({"status": "error", "message": "Analysis not found."}), 404
        return jsonify({"status": "success", "analysis": analysis})
    except Exception:
        LOGGER.exception("History details failed")
        return jsonify({"status": "error", "message": "Analysis history is unavailable."}), 500


@history_bp.route("/api/history", methods=["DELETE"])
def clear_history():
    try:
        clear_all_analyses()
        return jsonify({"status": "success", "message": "All analysis history cleared."}), 200
    except Exception:
        LOGGER.exception("Clear history failed")
        return jsonify({"status": "error", "message": "Failed to clear analysis history."}), 500


@history_bp.route("/api/history/<int:analysis_id>", methods=["DELETE"])
def delete_single_history(analysis_id: int):
    try:
        deleted = delete_analysis_by_id(analysis_id)
        if not deleted:
            return jsonify({"status": "error", "message": "Analysis not found."}), 404
        return jsonify({"status": "success", "message": f"Analysis #{analysis_id} deleted."}), 200
    except Exception:
        LOGGER.exception("Delete history failed")
        return jsonify({"status": "error", "message": "Failed to delete analysis."}), 500
