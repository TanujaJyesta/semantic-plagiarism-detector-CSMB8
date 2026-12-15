"""Shared upload validation and temporary-file handling utilities."""

from __future__ import annotations

import hashlib
import mimetypes
import os
import tempfile
import uuid
from pathlib import Path

from backend.config import Settings


def compute_sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


def compute_file_sha256(file_path: str | Path) -> str:
    hasher = hashlib.sha256()
    with open(file_path, "rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt"}
ALLOWED_MIME_TYPES = {
    ".pdf": {
        "application/pdf", "application/x-pdf", "application/acrobat",
        "applications/vnd.pdf", "text/pdf", "text/x-pdf", "application/octet-stream",
    },
    ".docx": {
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "application/docx", "application/msword", "application/octet-stream", "application/zip",
    },
    ".txt": {
        "text/plain", "text/x-python", "text/markdown", "text/csv",
        "application/octet-stream", "", None,
    },
}


class UploadValidationError(ValueError):
    """Upload validation error carrying an explicit HTTP status code."""

    def __init__(self, message: str, status_code: int = 400):
        super().__init__(message)
        self.status_code = status_code


def resolve_upload_folder(configured_folder: Path | str | None) -> Path:
    """Return a writable temporary upload folder without crashing in restricted environments."""
    candidates = []
    if configured_folder is not None:
        candidates.append(Path(configured_folder))
    candidates.append(Path(tempfile.gettempdir()) / "plagiarism_uploads")

    for folder in candidates:
        try:
            folder.mkdir(parents=True, exist_ok=True)
            if os.access(folder, os.W_OK):
                return folder
        except OSError:
            continue
    return Path(tempfile.gettempdir())


def validate_and_stage_upload(uploaded, settings: Settings, upload_folder: Path) -> tuple[Path, str]:
    """Validate an uploaded FileStorage object and save a transient copy for extraction."""
    if uploaded is None or not uploaded.filename:
        raise UploadValidationError("The uploaded file has no filename.", 400)

    original_name = Path(uploaded.filename).name
    suffix = Path(original_name).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise UploadValidationError("Only PDF, DOCX, and TXT files are supported.", 400)

    raw_mime = uploaded.mimetype or mimetypes.guess_type(original_name)[0]
    mimetype = raw_mime.split(";")[0].strip().lower() if raw_mime else None
    if mimetype and mimetype not in ALLOWED_MIME_TYPES[suffix]:
        raise UploadValidationError("The file MIME type does not match its extension.", 400)

    uploaded.stream.seek(0, 2)
    size = uploaded.stream.tell()
    uploaded.stream.seek(0)
    if size <= 0:
        raise UploadValidationError("The uploaded file is empty.", 400)
    if size > settings.max_file_size_bytes:
        raise UploadValidationError("File exceeds the configured upload size limit.", 413)

    target_dir = resolve_upload_folder(upload_folder)
    temporary_path = target_dir / f"{uuid.uuid4().hex}{suffix}"
    uploaded.save(temporary_path)
    return temporary_path, original_name


def parse_optional_float(raw_value: str | None, name: str) -> float | None:
    """Parse an optional [0.0, 1.0] floating-point parameter from form data."""
    if raw_value is None or str(raw_value).strip() == "":
        return None
    try:
        value = float(raw_value)
    except ValueError as exc:
        raise UploadValidationError(f"Parameter '{name}' must be a valid number.", 400) from exc
    if not (0.0 <= value <= 1.0):
        raise UploadValidationError(f"Parameter '{name}' must be between 0.0 and 1.0.", 400)
    return value
