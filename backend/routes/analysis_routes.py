"""Document analysis API routes."""

from __future__ import annotations

import logging
from pathlib import Path

from flask import Blueprint, current_app, jsonify, request

from backend.config import Settings
from backend.services.database_service import derive_owner_id, save_web_analysis_with_meta
from backend.services.exceptions import (
    ConfigurationError,
    DocumentProcessingError,
    ExternalServiceError,
    ModelUnavailableError,
)
from backend.utils.file_validation import (
    UploadValidationError,
    parse_optional_float,
    validate_and_stage_upload,
)


LOGGER = logging.getLogger(__name__)
analysis_bp = Blueprint("analysis", __name__)


@analysis_bp.route("/api/analyze", methods=["POST"])
def analyze():
    if "document" not in request.files:
        return jsonify({"status": "error", "message": "A document upload is required."}), 400

    base_settings = Settings.from_environment()
    try:
        detection_method = request.form.get("detection_method")
        alpha = parse_optional_float(request.form.get("alpha"), "alpha")
        threshold = parse_optional_float(request.form.get("threshold"), "threshold")
        effective_settings = base_settings.with_overrides(
            detection_method=detection_method,
            alpha=alpha,
            threshold=threshold,
        )
    except UploadValidationError as exc:
        return jsonify({"status": "error", "message": str(exc)}), exc.status_code
    except ValueError as exc:
        return jsonify({"status": "error", "message": str(exc)}), 400

    owner_id = derive_owner_id(request.headers.get("X-History-Token"))
    upload_folder = Path(current_app.config["UPLOAD_FOLDER"])
    temporary_path: Path | None = None
    reference_path: Path | None = None

    try:
        temporary_path, original_name = validate_and_stage_upload(
            request.files["document"], effective_settings, upload_folder
        )
        reference_file = request.files.get("reference_document")
        has_reference = bool(reference_file and reference_file.filename)

        # Look up through backend.app so tests patching backend.app.analyze_web_document work directly.
        import backend.app as app_module

        if has_reference:
            reference_path, ref_name = validate_and_stage_upload(
                reference_file, effective_settings, upload_folder
            )
            LOGGER.info("Starting two-document comparison for %s vs %s", original_name, ref_name)
            report = app_module.analyze_document_pair_detailed(
                reference_path, temporary_path, ref_name, original_name, effective_settings
            )
        else:
            LOGGER.info("Starting web-source analysis for a %s upload", temporary_path.suffix)
            report = app_module.analyze_web_document(
                temporary_path, original_name, effective_settings
            )

        try:
            analysis_id, storage_mode, is_persistent = save_web_analysis_with_meta(
                report, owner_id=owner_id
            )
            report["analysis_id"] = analysis_id
            report["history_saved"] = True
            report["history_storage"] = storage_mode
            report["history_persistent"] = is_persistent
            if not is_persistent:
                report.setdefault("warnings", []).append(
                    "Cloud history is not configured (set SUPABASE_URL and SUPABASE_KEY). "
                    "This result is stored in temporary in-memory history and will clear on restart."
                )
        except ExternalServiceError as exc:
            LOGGER.warning("Cloud history save failed: %s", exc)
            report["analysis_id"] = None
            report["history_saved"] = False
            report["history_storage"] = "supabase_cloud"
            report["history_persistent"] = False
            report.setdefault("warnings", []).append(
                f"Analysis completed, but saving to cloud history failed: {exc}"
            )

        return jsonify(report), 200
    except UploadValidationError as exc:
        return jsonify({"status": "error", "message": str(exc)}), exc.status_code
    except ConfigurationError as exc:
        return jsonify({"status": "error", "message": str(exc)}), 503
    except (DocumentProcessingError, ValueError) as exc:
        return jsonify({"status": "error", "message": str(exc)}), 422
    except ExternalServiceError as exc:
        LOGGER.warning("%s failed: %s", exc.provider, exc)
        return jsonify({"status": "error", "message": f"{exc.provider} source discovery failed."}), 502
    except ModelUnavailableError:
        LOGGER.exception("SBERT model unavailable")
        return jsonify({"status": "error", "message": "Semantic similarity model is unavailable."}), 503
    except Exception:
        LOGGER.exception("Unexpected analysis failure")
        return jsonify({"status": "error", "message": "An unexpected analysis error occurred."}), 500
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        if reference_path is not None:
            reference_path.unlink(missing_ok=True)
