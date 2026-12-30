"""Tests for owner-scoped Supabase cloud history, fallback behavior, and error handling."""

from __future__ import annotations

import io
import os
import unittest
from unittest.mock import patch

from backend.app import app
from backend.database.cloud_store import SupabaseHistoryStore
from backend.database.database import DEFAULT_OWNER_ID, history_store
from backend.services.exceptions import ExternalServiceError


class _MockResponse:
    def __init__(self, payload=None, status_code=200):
        self._payload = payload
        self.status_code = status_code
        self.ok = status_code < 400

    def json(self):
        return self._payload


class CloudHistoryTests(unittest.TestCase):
    def setUp(self):
        history_store.clear(owner_id=DEFAULT_OWNER_ID)
        os.environ.pop("SUPABASE_URL", None)
        os.environ.pop("SUPABASE_KEY", None)
        os.environ.pop("SUPABASE_SERVICE_ROLE_KEY", None)

    def test_supabase_store_requires_https_url(self):
        with self.assertRaises(ValueError):
            SupabaseHistoryStore("http://localhost:54321", "key")

    def test_supabase_store_crud_and_owner_scoping(self):
        store = SupabaseHistoryStore("https://demo.supabase.co", "service-key")
        sample_record = {
            "filename": "paper.pdf",
            "status": "completed",
            "summary": {
                "highest_similarity": 0.82,
                "detection_method": "hybrid_minilm",
                "overall_risk": "likely_plagiarism",
                "unique_source_documents": 2,
            },
            "matches": [],
            "sources": [],
        }

        with patch("backend.database.cloud_store.requests.post", return_value=_MockResponse([{"id": 101}])) as m_post:
            new_id = store.save(sample_record, owner_id="owner-a")
            self.assertEqual(new_id, 101)
            self.assertEqual(m_post.call_args.kwargs["json"]["owner_id"], "owner-a")
            self.assertEqual(m_post.call_args.kwargs["json"]["matched_source_count"], 2)

        with patch(
            "backend.database.cloud_store.requests.get",
            return_value=_MockResponse([{"id": 101, "filename": "paper.pdf", "record_json": sample_record}]),
        ) as m_get:
            items = store.list_all(owner_id="owner-a")
            self.assertEqual(len(items), 1)
            self.assertEqual(items[0]["id"], 101)
            self.assertEqual(m_get.call_args.kwargs["params"]["owner_id"], "eq.owner-a")

        with patch("backend.database.cloud_store.requests.get", return_value=_MockResponse([])):
            self.assertIsNone(store.get(101, owner_id="owner-b"))

        with patch("backend.database.cloud_store.requests.delete", return_value=_MockResponse([{"id": 101}])) as m_del:
            self.assertTrue(store.delete(101, owner_id="owner-a"))
            self.assertEqual(m_del.call_args.kwargs["params"]["owner_id"], "eq.owner-a")

        with patch("backend.database.cloud_store.requests.delete", return_value=_MockResponse([])) as m_clr:
            store.clear(owner_id="owner-a")
            self.assertEqual(m_clr.call_args.kwargs["params"]["owner_id"], "eq.owner-a")

    def test_cloud_failure_surfaces_error_never_silently_lost(self):
        store = SupabaseHistoryStore("https://demo.supabase.co", "service-key")
        with patch("backend.database.cloud_store.requests.post", return_value=_MockResponse({"error": "down"}, 503)):
            with self.assertRaises(ExternalServiceError):
                store.save({"filename": "x.txt", "summary": {}}, owner_id="owner-a")

    def test_api_owner_isolation_and_fallback_warning(self):
        client = app.test_client()
        mock_report = {
            "filename": "user_a_doc.txt",
            "status": "completed",
            "summary": {
                "total_passages": 1,
                "searched_passages": 1,
                "sources_found": 0,
                "sources_retrieved": 0,
                "suspicious_matches": 0,
                "overall_risk": "no_strong_evidence",
                "highest_similarity": 0.0,
            },
            "matches": [],
            "sources": [],
            "warnings": [],
        }
        with patch("backend.app.analyze_web_document", return_value=mock_report):
            res_a = client.post(
                "/api/analyze",
                headers={"X-History-Token": "alice-secret-key"},
                data={"document": (io.BytesIO(b"Alice document content for testing."), "user_a_doc.txt")},
                content_type="multipart/form-data",
            )
        self.assertEqual(res_a.status_code, 200)
        self.assertTrue(res_a.json["history_saved"])
        self.assertFalse(res_a.json["history_persistent"])
        self.assertEqual(res_a.json["history_storage"], "in_memory_fallback")
        self.assertTrue(any("SUPABASE_URL" in w for w in res_a.json["warnings"]))

        aid = res_a.json["analysis_id"]
        # Alice can view her history; Bob cannot.
        alice_list = client.get("/api/history", headers={"X-History-Token": "alice-secret-key"})
        bob_list = client.get("/api/history", headers={"X-History-Token": "bob-secret-key"})
        self.assertEqual(alice_list.json["total"], 1)
        self.assertEqual(bob_list.json["total"], 0)
        self.assertEqual(
            client.get(f"/api/history/{aid}", headers={"X-History-Token": "bob-secret-key"}).status_code,
            404,
        )

    def test_api_reports_cloud_save_failure_explicitly(self):
        os.environ["SUPABASE_URL"] = "https://demo.supabase.co"
        os.environ["SUPABASE_KEY"] = "service-key"
        client = app.test_client()
        mock_report = {
            "filename": "doc.txt",
            "status": "completed",
            "summary": {
                "total_passages": 1,
                "searched_passages": 1,
                "sources_found": 0,
                "sources_retrieved": 0,
                "suspicious_matches": 0,
                "overall_risk": "no_strong_evidence",
                "highest_similarity": 0.0,
            },
            "matches": [],
            "sources": [],
            "warnings": [],
        }
        with patch("backend.app.analyze_web_document", return_value=mock_report), \
             patch("backend.database.cloud_store.requests.post", return_value=_MockResponse({"err": "down"}, 500)):
            res = client.post(
                "/api/analyze",
                headers={"X-History-Token": "alice-secret-key"},
                data={"document": (io.BytesIO(b"Document content for cloud fail test."), "doc.txt")},
                content_type="multipart/form-data",
            )
        self.assertEqual(res.status_code, 200)
        self.assertFalse(res.json["history_saved"])
        self.assertIsNone(res.json["analysis_id"])
        self.assertTrue(any("saving to cloud history failed" in w.lower() for w in res.json["warnings"]))


if __name__ == "__main__":
    unittest.main()
