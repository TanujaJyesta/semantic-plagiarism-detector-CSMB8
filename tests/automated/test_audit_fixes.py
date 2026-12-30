"""Regression tests for Phase 2 audit fixes (concurrency, Case C, offsets, query/retrieval)."""

from __future__ import annotations

import concurrent.futures
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from backend.app import app
from backend.config import Settings
from backend.database.database import DEFAULT_OWNER_ID
from backend.services import nlp_utils, sbert_model
from backend.services.document_processor import process_document
from backend.services.plagiarism_pipeline import analyze_document_pair_detailed
from backend.services.query_generator import generate_diverse_document_queries
from backend.services.web_content import WebSource
from backend.services.web_search import SearchResult, discover_sources


class _MockResponse:
    def __init__(self, payload=None, status_code=200):
        self._payload = payload
        self.status_code = status_code
        self.ok = status_code < 400

    def json(self):
        return self._payload


class AuditFixRegressionTests(unittest.TestCase):
    def setUp(self):
        self.settings = Settings.from_environment().with_overrides(
            detection_method="hybrid_minilm", alpha=0.60, threshold=0.50
        )

    def test_concurrent_model_initialization_runs_once(self):
        calls = 0

        def _fake_ctor(name, device="cpu", **kwargs):
            nonlocal calls
            calls += 1
            return object()

        saved_models = dict(sbert_model._MODELS)
        saved_errors = dict(sbert_model._MODEL_ERRORS)
        try:
            sbert_model._MODELS.clear()
            sbert_model._MODEL_ERRORS.clear()
            with patch("backend.services.sbert_model.SentenceTransformer", side_effect=_fake_ctor):
                with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
                    res = list(ex.map(lambda _: sbert_model.get_model("test-thread-model"), range(6)))
            self.assertEqual(calls, 1)
            self.assertEqual(len({id(x) for x in res}), 1)
        finally:
            sbert_model._MODELS.clear()
            sbert_model._MODELS.update(saved_models)
            sbert_model._MODEL_ERRORS.clear()
            sbert_model._MODEL_ERRORS.update(saved_errors)

    def test_no_shared_local_session_default_owner_id(self):
        self.assertNotEqual(DEFAULT_OWNER_ID, "local-session")
        client = app.test_client()
        mock_report = {
            "filename": "anon.txt",
            "status": "completed",
            "summary": {
                "total_passages": 1, "searched_passages": 1, "sources_found": 0,
                "sources_retrieved": 0, "suspicious_matches": 0,
                "overall_risk": "no_strong_evidence", "highest_similarity": 0.0,
            },
            "matches": [], "sources": [], "warnings": [],
        }
        with patch("backend.app.analyze_web_document", return_value=mock_report):
            r = client.post(
                "/api/analyze",
                data={"document": (io.BytesIO(b"Anonymous doc content."), "anon.txt")},
                content_type="multipart/form-data",
            )
        self.assertEqual(r.status_code, 200)
        aid = r.json["analysis_id"]
        # Headerless callers cannot browse or read another headerless caller's history.
        self.assertEqual(client.get("/api/history").json["total"], 0)
        self.assertEqual(client.get(f"/api/history/{aid}").status_code, 404)

    def test_concurrent_analysis_isolation(self):
        def _fake_search(query, settings, telemetry=None):
            if "quantum" in query.lower():
                return [SearchResult("Q", "https://q.example/1", "quantum qubits surface codes", 0.9, query)]
            return [SearchResult("B", "https://b.example/1", "sourdough fermentation lactic acid", 0.9, query)]

        def _fake_scrape(cand, settings, telemetry=None):
            txt = (
                "Quantum surface codes protect superconducting qubits from bit-flip decoherence."
                if "q.example" in cand.url
                else "Sourdough fermentation synthesizes lactic acid and volatile aromatic esters."
            )
            return WebSource(cand.url, cand.title, txt, "2026-01-01", True, search_score=0.9)

        def _run(i):
            c = app.test_client()
            if i % 2 == 0:
                payload = b"Quantum surface codes protect superconducting qubits from bit-flip decoherence."
                name, tok = f"q_{i}.txt", f"iso-q-{i}"
            else:
                payload = b"Sourdough fermentation synthesizes lactic acid and volatile aromatic esters."
                name, tok = f"b_{i}.txt", f"iso-b-{i}"
            res = c.post(
                "/api/analyze",
                headers={"X-History-Token": tok},
                data={"document": (io.BytesIO(payload), name)},
                content_type="multipart/form-data",
            )
            hist = c.get("/api/history", headers={"X-History-Token": tok}).json
            return res.status_code, res.json["filename"], hist["total"], hist["analyses"][0]["filename"]

        with patch("backend.services.web_search.search_tavily", side_effect=_fake_search), \
             patch("backend.services.web_content.scrape_source", side_effect=_fake_scrape):
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
                outcomes = list(ex.map(_run, range(4)))

        for status, fname, total, hname in outcomes:
            self.assertEqual(status, 200)
            self.assertEqual(total, 1)
            self.assertEqual(fname, hname)

    def test_short_submitted_inside_single_long_source_sentence_case_c(self):
        with tempfile.TemporaryDirectory() as td:
            p_src = Path(td) / "src.txt"
            p_sub = Path(td) / "sub.txt"
            p_src.write_text(
                "In modern cryogenic architectures, researchers observe that topological stabilizer "
                "measurements detect syndrome defects in superconducting qubit lattices while optimizing "
                "microwave readout resonators for dispersive state discrimination across dilution refrigerators.",
                encoding="utf-8",
            )
            p_sub.write_text(
                "Topological stabilizer measurements detect syndrome defects in superconducting qubit lattices.",
                encoding="utf-8",
            )
            report = analyze_document_pair_detailed(p_src, p_sub, "src.txt", "sub.txt", self.settings)
        self.assertGreaterEqual(report["summary"]["confirmed_aligned_passages"], 1)
        top = report["matches"][0]
        self.assertGreaterEqual(top["similarity"]["combined"], 0.85)
        self.assertGreaterEqual(top["similarity"]["containment"], 0.90)

    def test_original_character_offsets_with_whitespace_and_hyphenation(self):
        raw = "First   sentence\nwith extra   spaces.\n\nSecond sentence uses deep learn-\ning models.\n"
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "raw.txt"
            p.write_text(raw, encoding="utf-8")
            sents = process_document(p)
        self.assertEqual(len(sents), 2)
        s1_raw = raw[sents[0]["char_start"] : sents[0]["char_end"]]
        s2_raw = raw[sents[1]["char_start"] : sents[1]["char_end"]]
        self.assertTrue(s1_raw.startswith("First"))
        self.assertTrue(s1_raw.endswith("spaces."))
        self.assertIn("extra   spaces", s1_raw)
        self.assertTrue(s2_raw.startswith("Second"))
        self.assertIn("learn-\ning", s2_raw)
        self.assertTrue(s2_raw.endswith("models."))

    def test_query_generator_blocks_reference_titles_and_generic_filler(self):
        passages = [
            {"passage_id": 1, "text": '“Population-Based Algorithm for Pretraining Weights,” Expert Systems with Applications, 2021.'},
            {"passage_id": 2, "text": "Plagiarism detection plays a vital role in educational institutions by assisting students, educators, researchers."},
            {"passage_id": 3, "text": "Topological stabilizer measurements detect syndrome defects in superconducting qubit lattices across cryogenic refrigerators."},
        ]
        queries = generate_diverse_document_queries(passages, maximum_queries=6)
        self.assertGreaterEqual(len(queries), 1)
        for q in queries:
            low = q["query"].lower()
            self.assertNotIn("expert systems", low)
            self.assertNotIn("vital role", low)
            self.assertNotIn("population-based algorithm", low)
        self.assertTrue(any("topological" in q["query"].lower() for q in queries))

    def test_retrieval_does_not_stop_early_on_irrelevant_urls(self):
        passages = [
            {"passage_id": 1, "text": "Topological stabilizer measurements detect syndrome defects in superconducting qubit lattices."},
            {"passage_id": 2, "text": "Cryogenic dilution refrigerators stabilize microwave readout resonators for dispersive state discrimination."},
            {"passage_id": 3, "text": "Surface code decoders suppress logical bit-flip error propagation during quantum memory cycles."},
            {"passage_id": 4, "text": "Transmon anharmonicity prevents leakage into higher non-computational energy eigenstates."},
            {"passage_id": 5, "text": "Cross-resonance microwave pulses implement entangling controlled-NOT gates between superconducting qubits."},
        ]
        irrelevant_payload = {
            "results": [
                {"title": f"Cooking Pasta {j}", "url": f"https://cooking.example/r{j}", "content": "Boil salted water with tomatoes.", "score": 0.40}
                for j in range(1, 7)
            ]
        }
        cfg = Settings(**{**self.settings.__dict__, "tavily_api_key": "mock", "enable_openalex": False, "enable_crossref": False})
        tel: dict = {}
        with patch("backend.services.web_search.requests.post", return_value=_MockResponse(irrelevant_payload)) as m_post:
            discover_sources(passages, cfg, telemetry_out=tel)
        self.assertTrue(tel["adaptive_expanded"])
        self.assertGreater(m_post.call_count, 3)


if __name__ == "__main__":
    unittest.main()
