"""History storage selector: cloud Supabase Postgres when configured, else in-memory fallback.

Local persistent databases (SQLite, etc.) are intentionally disabled.
"""

from __future__ import annotations

import copy
import os
import threading
import uuid
from collections import OrderedDict
from datetime import datetime, timezone

from backend.database.cloud_store import SupabaseHistoryStore


MAX_HISTORY_ITEMS = 50
# Unique per-process fallback used only by direct Python callers without an explicit owner_id.
# HTTP API requests must provide X-History-Token or receive an isolated ephemeral ID.
DEFAULT_OWNER_ID = f"proc-{uuid.uuid4().hex[:16]}"
DATABASE_URL = "in-memory"


class InMemoryHistoryStore:
    """Thread-safe, owner-scoped in-memory fallback store (not persistent across restarts)."""

    def __init__(self, max_items: int = MAX_HISTORY_ITEMS) -> None:
        self._max_items = max(1, int(max_items))
        self._lock = threading.RLock()
        self._next_id = 1
        self._records: OrderedDict[int, dict] = OrderedDict()

    def save(self, record: dict, owner_id: str = DEFAULT_OWNER_ID) -> int:
        with self._lock:
            analysis_id = self._next_id
            self._next_id += 1
            stored = copy.deepcopy(record)
            stored["id"] = analysis_id
            stored["owner_id"] = owner_id
            stored.setdefault("created_at", datetime.now(timezone.utc).isoformat())
            self._records[analysis_id] = stored
            self._records.move_to_end(analysis_id)
            while len(self._records) > self._max_items:
                self._records.popitem(last=False)
            return analysis_id

    def list_all(self, owner_id: str = DEFAULT_OWNER_ID) -> list[dict]:
        with self._lock:
            return [
                copy.deepcopy(record)
                for record in reversed(self._records.values())
                if record.get("owner_id", DEFAULT_OWNER_ID) == owner_id
            ]

    def get(self, analysis_id: int, owner_id: str = DEFAULT_OWNER_ID) -> dict | None:
        with self._lock:
            record = self._records.get(int(analysis_id))
            if record is None or record.get("owner_id", DEFAULT_OWNER_ID) != owner_id:
                return None
            return copy.deepcopy(record)

    def delete(self, analysis_id: int, owner_id: str = DEFAULT_OWNER_ID) -> bool:
        with self._lock:
            record = self._records.get(int(analysis_id))
            if record is None or record.get("owner_id", DEFAULT_OWNER_ID) != owner_id:
                return False
            self._records.pop(int(analysis_id), None)
            return True

    def clear(self, owner_id: str = DEFAULT_OWNER_ID) -> None:
        with self._lock:
            to_remove = [
                key
                for key, rec in self._records.items()
                if rec.get("owner_id", DEFAULT_OWNER_ID) == owner_id
            ]
            for key in to_remove:
                self._records.pop(key, None)


history_store = InMemoryHistoryStore()


def cloud_history_configured() -> bool:
    """Return True when cloud Supabase history credentials are set."""
    url = (os.getenv("SUPABASE_URL") or "").strip()
    key = (os.getenv("SUPABASE_KEY") or os.getenv("SUPABASE_SERVICE_ROLE_KEY") or "").strip()
    return bool(url.startswith("https://") and key)


def get_history_backend():
    """Return `(store, storage_mode, is_persistent)` with zero local DB fallback files."""
    url = (os.getenv("SUPABASE_URL") or "").strip()
    key = (os.getenv("SUPABASE_KEY") or os.getenv("SUPABASE_SERVICE_ROLE_KEY") or "").strip()
    if url.startswith("https://") and key:
        return SupabaseHistoryStore(url, key), "supabase_cloud", True
    return history_store, "in_memory_fallback", False


def configure_database(_database_url: str | None = None) -> None:
    """No-op compatibility hook: local persistent databases are intentionally disabled."""
    global DATABASE_URL
    DATABASE_URL = "in-memory"


def initialize_database() -> None:
    """No-op compatibility hook: no files or tables are created on disk."""
    return None
