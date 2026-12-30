"""Cloud-hosted Analysis History store backed by Supabase PostgREST over HTTPS.

Stores compact analysis metadata, matched passage pairs, source URLs, and explanations.
Never creates a local SQLite database or stores full uploaded/extracted webpage contents.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone

import requests

from backend.services.exceptions import ExternalServiceError


LOGGER = logging.getLogger(__name__)
REQUEST_TIMEOUT = 15
TABLE_NAME = "analysis_history"


class SupabaseHistoryStore:
    """Owner-scoped cloud history client using Supabase REST API (no C DB drivers needed)."""

    def __init__(self, supabase_url: str, supabase_key: str, timeout: int = REQUEST_TIMEOUT) -> None:
        url = supabase_url.strip().rstrip("/")
        if not url.startswith("https://"):
            raise ValueError("SUPABASE_URL must be an https:// cloud URL (local databases are disabled).")
        self._rest_url = f"{url}/rest/v1/{TABLE_NAME}"
        self._key = supabase_key.strip()
        self._timeout = timeout

    def _headers(self, prefer: str | None = None) -> dict[str, str]:
        headers = {
            "apikey": self._key,
            "Authorization": f"Bearer {self._key}",
            "Content-Type": "application/json",
        }
        if prefer:
            headers["Prefer"] = prefer
        return headers

    def save(self, record: dict, owner_id: str) -> int:
        summary = record.get("summary", {})
        payload = {
            "owner_id": owner_id,
            "analysis_uuid": record.get("analysis_uuid"),
            "document_sha256": record.get("document_sha256"),
            "filename": record.get("filename") or record.get("submitted_document") or "unknown",
            "reference_filename": record.get("reference_filename"),
            "status": record.get("status", "completed"),
            "overall_similarity": float(summary.get("highest_similarity", 0.0) or 0.0),
            "detection_method": summary.get("detection_method", "hybrid_minilm"),
            "overall_risk": summary.get("overall_risk", "no_strong_evidence"),
            "matched_source_count": int(summary.get("unique_source_documents", summary.get("sources_found", 0)) or 0),
            "record_json": record,
            "created_at": record.get("created_at") or datetime.now(timezone.utc).isoformat(),
        }
        try:
            resp = requests.post(
                self._rest_url,
                headers=self._headers(prefer="return=representation"),
                json=payload,
                timeout=self._timeout,
            )
            if not resp.ok:
                LOGGER.warning("Supabase history save failed: HTTP %s", resp.status_code)
                raise ExternalServiceError("CloudHistory", f"Cloud history save failed (HTTP {resp.status_code}).", resp.status_code)
            rows = resp.json()
            if not rows or "id" not in rows[0]:
                raise ExternalServiceError("CloudHistory", "Cloud history returned an invalid save response.")
            return int(rows[0]["id"])
        except ExternalServiceError:
            raise
        except requests.RequestException as exc:
            raise ExternalServiceError("CloudHistory", "Cloud history service could not be reached.") from exc
        except ValueError as exc:
            raise ExternalServiceError("CloudHistory", "Cloud history returned invalid JSON.") from exc

    def list_all(self, owner_id: str) -> list[dict]:
        try:
            resp = requests.get(
                self._rest_url,
                headers=self._headers(),
                params={
                    "owner_id": f"eq.{owner_id}",
                    "order": "created_at.desc",
                    "limit": "100",
                },
                timeout=self._timeout,
            )
            if not resp.ok:
                raise ExternalServiceError("CloudHistory", f"Cloud history read failed (HTTP {resp.status_code}).", resp.status_code)
            rows = resp.json()
        except ExternalServiceError:
            raise
        except requests.RequestException as exc:
            raise ExternalServiceError("CloudHistory", "Cloud history service could not be reached.") from exc
        except ValueError as exc:
            raise ExternalServiceError("CloudHistory", "Cloud history returned invalid JSON.") from exc

        out: list[dict] = []
        for row in rows if isinstance(rows, list) else []:
            rec = dict(row.get("record_json") or {})
            rec["id"] = row.get("id")
            rec.setdefault("filename", row.get("filename"))
            rec.setdefault("created_at", row.get("created_at"))
            rec.setdefault("status", row.get("status", "completed"))
            out.append(rec)
        return out

    def get(self, analysis_id: int, owner_id: str) -> dict | None:
        try:
            resp = requests.get(
                self._rest_url,
                headers=self._headers(),
                params={
                    "id": f"eq.{int(analysis_id)}",
                    "owner_id": f"eq.{owner_id}",
                    "limit": "1",
                },
                timeout=self._timeout,
            )
            if not resp.ok:
                raise ExternalServiceError("CloudHistory", f"Cloud history lookup failed (HTTP {resp.status_code}).", resp.status_code)
            rows = resp.json()
        except ExternalServiceError:
            raise
        except requests.RequestException as exc:
            raise ExternalServiceError("CloudHistory", "Cloud history service could not be reached.") from exc
        except ValueError as exc:
            raise ExternalServiceError("CloudHistory", "Cloud history returned invalid JSON.") from exc

        if not rows:
            return None
        row = rows[0]
        rec = dict(row.get("record_json") or {})
        rec["id"] = row.get("id")
        rec.setdefault("filename", row.get("filename"))
        rec.setdefault("created_at", row.get("created_at"))
        rec.setdefault("status", row.get("status", "completed"))
        return rec

    def delete(self, analysis_id: int, owner_id: str) -> bool:
        try:
            resp = requests.delete(
                self._rest_url,
                headers=self._headers(prefer="return=representation"),
                params={
                    "id": f"eq.{int(analysis_id)}",
                    "owner_id": f"eq.{owner_id}",
                },
                timeout=self._timeout,
            )
            if not resp.ok:
                raise ExternalServiceError("CloudHistory", f"Cloud history delete failed (HTTP {resp.status_code}).", resp.status_code)
            rows = resp.json()
            return bool(rows)
        except ExternalServiceError:
            raise
        except requests.RequestException as exc:
            raise ExternalServiceError("CloudHistory", "Cloud history service could not be reached.") from exc
        except ValueError:
            return True

    def clear(self, owner_id: str) -> None:
        try:
            resp = requests.delete(
                self._rest_url,
                headers=self._headers(),
                params={"owner_id": f"eq.{owner_id}"},
                timeout=self._timeout,
            )
            if not resp.ok:
                raise ExternalServiceError("CloudHistory", f"Cloud history clear failed (HTTP {resp.status_code}).", resp.status_code)
        except ExternalServiceError:
            raise
        except requests.RequestException as exc:
            raise ExternalServiceError("CloudHistory", "Cloud history service could not be reached.") from exc
