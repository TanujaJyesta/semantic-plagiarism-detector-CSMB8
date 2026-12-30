"""History listing, inspection, and deletion API routes (owner-scoped)."""

from __future__ import annotations

import logging

from flask import Blueprint, jsonify, request

from backend.services.database_service import derive_owner_id
from backend.services.exceptions import ExternalServiceError
from backend.services.history_service import (
    clear_all_analyses,
    delete_analysis_by_id,
    get_all_analyses,
    get_analysis_by_id,
    get_history_storage_info,
)


LOGGER = logging.getLogger(__name__)
history_bp = Blueprint("history", __name__)


def _owner_from_request() -> str | None:
    raw = (request.headers.get("X-History-Token") or "").strip()
    return derive_owner_id(raw) if raw else None


@history_bp.route("/api/history", methods=["GET"])
def history():
    try:
        owner_id = _owner_from_request()
        info = get_history_storage_info()
        if owner_id is None:
            return jsonify({
                "status": "success",
                "total": 0,
                "storage": info["storage"],
                "persistent": info["persistent"],
                "analyses": [],
            })
        analyses = get_all_analyses(owner_id=owner_id)
        return jsonify({
            "status": "success",
            "total": len(analyses),
            "storage": info["storage"],
            "persistent": info["persistent"],
            "analyses": analyses,
        })
    except ExternalServiceError as exc:
        LOGGER.warning("Cloud history read failed: %s", exc)
        return jsonify({"status": "error", "message": str(exc)}), 502
    except Exception:
        LOGGER.exception("History list failed")
        return jsonify({"status": "error", "message": "Analysis history is unavailable."}), 500


@history_bp.route("/api/history/<int:analysis_id>", methods=["GET"])
def analysis_details(analysis_id: int):
    try:
        owner_id = _owner_from_request()
        if owner_id is None:
            return jsonify({"status": "error", "message": "Analysis not found."}), 404
        analysis = get_analysis_by_id(analysis_id, owner_id=owner_id)
        if analysis is None:
            return jsonify({"status": "error", "message": "Analysis not found."}), 404
        return jsonify({"status": "success", "analysis": analysis})
    except ExternalServiceError as exc:
        LOGGER.warning("Cloud history lookup failed: %s", exc)
        return jsonify({"status": "error", "message": str(exc)}), 502
    except Exception:
        LOGGER.exception("History details failed")
        return jsonify({"status": "error", "message": "Analysis history is unavailable."}), 500


@history_bp.route("/api/history", methods=["DELETE"])
def clear_history():
    try:
        owner_id = _owner_from_request()
        if owner_id is None:
            return jsonify({"status": "success", "message": "All analysis history cleared."}), 200
        clear_all_analyses(owner_id=owner_id)
        return jsonify({"status": "success", "message": "All analysis history cleared."}), 200
    except ExternalServiceError as exc:
        LOGGER.warning("Cloud history clear failed: %s", exc)
        return jsonify({"status": "error", "message": str(exc)}), 502
    except Exception:
        LOGGER.exception("Clear history failed")
        return jsonify({"status": "error", "message": "Failed to clear analysis history."}), 500


@history_bp.route("/api/history/<int:analysis_id>", methods=["DELETE"])
def delete_single_history(analysis_id: int):
    try:
        owner_id = _owner_from_request()
        if owner_id is None:
            return jsonify({"status": "error", "message": "Analysis not found."}), 404
        deleted = delete_analysis_by_id(analysis_id, owner_id=owner_id)
        if not deleted:
            return jsonify({"status": "error", "message": "Analysis not found."}), 404
        return jsonify({"status": "success", "message": f"Analysis #{analysis_id} deleted."}), 200
    except ExternalServiceError as exc:
        LOGGER.warning("Cloud history delete failed: %s", exc)
        return jsonify({"status": "error", "message": str(exc)}), 502
    except Exception:
        LOGGER.exception("Delete history failed")
        return jsonify({"status": "error", "message": "Failed to delete analysis."}), 500
