"""Stage 5 regression suite: partial passage alignment, adaptive retrieval, and isolation."""

from __future__ import annotations

import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

TEST_DIR = tempfile.TemporaryDirectory()

from backend.app import app  # noqa: E402
from backend.config import Settings  # noqa: E402
from backend.database.database import history_store  # noqa: E402
from backend.services.exceptions import ExternalServiceError  # noqa: E402
from backend.services.history_service import get_analysis_by_id  # noqa: E402
from backend.services.plagiarism_pipeline import (  # noqa: E402
    analyze_document_pair_detailed,
    analyze_web_document,
)
from backend.services.query_generator import generate_diverse_document_queries  # noqa: E402
from backend.services.web_content import WebSource, retrieve_sources, scrape_source  # noqa: E402
from backend.services.web_search import SourceCandidate, discover_sources, search_tavily  # noqa: E402


class _MockResponse:
    def __init__(self, payload=None, status_code=200, text="", headers=None):
        self._payload = payload
        self.status_code = status_code
        self.ok = status_code < 400
        self.text = text
        self.headers = headers or {}

    def json(self):
        return self._payload


class Stage5RegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        history_store.clear()

    def setUp(self):
        os.environ["TAVILY_API_KEY"] = "mock-tavily-key"
        os.environ["FIRECRAWL_API_KEY"] = "mock-firecrawl-key"
        os.environ["ENABLE_OPENALEX"] = "false"
        os.environ["ENABLE_CROSSREF"] = "false"
        os.environ["ENABLE_JINA_FALLBACK"] = "false"
        self.settings = Settings.from_environment()

    def test_no_persistent_database_or_cache_files_created(self):
        repo_root = Path(__file__).resolve().parent.parent.parent
        db_files = list(repo_root.glob("*.db")) + list(repo_root.glob("*.sqlite*"))
        self.assertEqual(db_files, [])
        res = app.test_client().get("/api/health")
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json["database"], "disabled")
        self.assertEqual(res.json["storage"], "in_memory_fallback")
        self.assertFalse(res.json["persistent_history"])

    # 1. Short copied passage inside a long original paragraph
    def test_01_short_copied_passage_inside_long_paragraph(self):
        src_path = Path(TEST_DIR.name) / "short_src.txt"
        sub_path = Path(TEST_DIR.name) / "long_sub.txt"
        src_path.write_text(
            "A comprehensive detection method is proposed using transformer-based models and cosine similarity.",
            encoding="utf-8",
        )
        sub_path.write_text(
            "In modern computational linguistics, many architectures are evaluated across diverse datasets. "
            "A comprehensive detection method is proposed using transformer-based models, cosine similarity, "
            "preprocessing, classification and several additional techniques for large-scale document verification "
            "across institutional repositories and multilingual archives.",
            encoding="utf-8",
        )
        report = analyze_document_pair_detailed(src_path, sub_path, "short_src.txt", "long_sub.txt", self.settings)
        self.assertGreaterEqual(report["summary"]["confirmed_aligned_passages"], 1)
        top_match = report["matches"][0]
        self.assertGreaterEqual(top_match["similarity"]["containment"], 0.65)
        self.assertIsNotNone(top_match["char_start"])
        self.assertIsNotNone(top_match["char_end"])
        self.assertIn("transformer-based models", top_match["matched_span_text"])

    # 2. Long copied passage inside a longer submitted document
    def test_02_long_copied_passage_inside_longer_document(self):
        copied_block = (
            "Convolutional neural networks automatically extract hierarchical spatial features from medical radiographs. "
            "Batch normalization stabilizes gradient propagation across deep residual blocks during optimization."
        )
        src_path = Path(TEST_DIR.name) / "long_src.txt"
        sub_path = Path(TEST_DIR.name) / "longer_sub.txt"
        src_path.write_text(copied_block, encoding="utf-8")
        sub_path.write_text(
            "Unrelated introductory paragraph about agricultural soil moisture telemetry. "
            + copied_block
            + " Concluding remarks regarding autonomous irrigation scheduling.",
            encoding="utf-8",
        )
        report = analyze_document_pair_detailed(src_path, sub_path, "long_src.txt", "longer_sub.txt", self.settings)
        self.assertGreaterEqual(report["summary"]["confirmed_aligned_passages"], 1)
        self.assertGreaterEqual(report["summary"]["highest_similarity"], 0.80)

    # 3. Heavy paraphrasing with limited lexical overlap
    def test_03_heavy_paraphrasing_with_limited_lexical_overlap(self):
        src_path = Path(TEST_DIR.name) / "para_src.txt"
        sub_path = Path(TEST_DIR.name) / "para_sub.txt"
        src_path.write_text(
            "Consistent physical exercise strengthens cardiac muscle and improves vascular circulation.",
            encoding="utf-8",
        )
        sub_path.write_text(
            "Regular aerobic workouts boost heart performance and enhance blood flow throughout arteries.",
            encoding="utf-8",
        )
        cfg = self.settings.with_overrides(detection_method="hybrid_mpnet", alpha=0.60, threshold=0.45)
        report = analyze_document_pair_detailed(src_path, sub_path, "para_src.txt", "para_sub.txt", cfg)
        self.assertGreaterEqual(report["summary"]["confirmed_aligned_passages"], 1)
        self.assertGreaterEqual(report["matches"][0]["similarity"]["sbert"], 0.70)

    # 4 & 11. Two unrelated research papers uploaded consecutively produce isolated, distinct results
    def test_04_and_11_two_unrelated_papers_isolated_different_matches(self):
        client = app.test_client()
        paper_a = (
            b"Quantum error correction using surface codes protects logical qubits against bit-flip decoherence. "
            b"Topological stabilizer measurements detect syndrome defects in superconducting lattices."
        )
        paper_b = (
            b"Microbial fermentation in sourdough starters produces lactic acid and volatile aromatic esters. "
            b"Glutenin protein cross-linking governs dough elasticity during artisanal baking."
        )

        def _fake_tavily(query, settings, telemetry=None):
            q = query.lower()
            if any(k in q for k in ("quantum", "qubit", "surface", "stabilizer", "topological", "lattices")):
                from backend.services.web_search import SearchResult
                return [SearchResult("Quantum Surface Codes", "https://quantum.example/surface", "snippet", 0.92, query)]
            from backend.services.web_search import SearchResult
            return [SearchResult("Sourdough Fermentation", "https://baking.example/sourdough", "snippet", 0.91, query)]

        def _fake_scrape(candidate, settings, telemetry=None):
            if "quantum" in candidate.url:
                text = "Quantum error correction using surface codes protects logical qubits against bit-flip decoherence."
            else:
                text = "Microbial fermentation in sourdough starters produces lactic acid and volatile aromatic esters."
            return WebSource(candidate.url, candidate.title, text, "2026-01-01T00:00:00Z", True, search_score=0.9)

        with patch("backend.services.web_search.search_tavily", side_effect=_fake_tavily), \
             patch("backend.services.web_content.scrape_source", side_effect=_fake_scrape):
            res_a = client.post(
                "/api/analyze",
                data={"document": (io.BytesIO(paper_a), "quantum_paper.txt")},
                content_type="multipart/form-data",
            )
            res_b = client.post(
                "/api/analyze",
                data={"document": (io.BytesIO(paper_b), "sourdough_paper.txt")},
                content_type="multipart/form-data",
            )

        self.assertEqual(res_a.status_code, 200)
        self.assertEqual(res_b.status_code, 200)
        body_a, body_b = res_a.json, res_b.json
        self.assertNotEqual(body_a["analysis_id"], body_b["analysis_id"])
        self.assertNotEqual(body_a["document_sha256"], body_b["document_sha256"])
        urls_a = {s["url"] for s in body_a["sources"]}
        urls_b = {s["url"] for s in body_b["sources"]}
        self.assertTrue(urls_a.isdisjoint(urls_b))

    # 5. Same research paper uploaded twice runs fresh isolated analysis without persistent webpage cache
    def test_05_same_paper_uploaded_twice_runs_isolated_fresh_analyses(self):
        doc_path = Path(TEST_DIR.name) / "repeat_paper.txt"
        doc_path.write_text(
            "Federated learning enables decentralized model training across edge devices without sharing raw data. "
            "Differential privacy noise bounds gradient leakage during secure aggregation.",
            encoding="utf-8",
        )
        tavily_payload = {
            "results": [
                {
                    "title": "Federated Learning Overview",
                    "url": "https://ml.example/federated",
                    "content": "Federated learning trains models on edge devices.",
                    "score": 0.93,
                }
            ]
        }
        firecrawl_payload = {
            "success": True,
            "data": {
                "markdown": "Federated learning enables decentralized model training across edge devices without sharing raw data.",
                "metadata": {"title": "Federated Learning Overview", "sourceURL": "https://ml.example/federated"},
            },
        }
        search_calls = 0
        scrape_calls = 0

        def _router(url, *args, **kwargs):
            nonlocal search_calls, scrape_calls
            if "tavily.com" in url:
                search_calls += 1
                return _MockResponse(tavily_payload)
            scrape_calls += 1
            return _MockResponse(firecrawl_payload)

        with patch("requests.post", side_effect=_router):
            r1 = analyze_web_document(doc_path, "repeat_paper.txt", self.settings)
            first_search_calls = search_calls
            first_scrape_calls = scrape_calls
            r2 = analyze_web_document(doc_path, "repeat_paper.txt", self.settings)

        self.assertEqual(r1["document_sha256"], r2["document_sha256"])
        self.assertNotEqual(r1["analysis_uuid"], r2["analysis_uuid"])
        # No shared persistent webpage cache: second analysis fetches freshly as well.
        self.assertGreater(search_calls, first_search_calls)
        self.assertGreater(scrape_calls, first_scrape_calls)

    # 6 & 9. In-memory query & URL deduplication + adaptive expansion + secondary provider fallback
    def test_06_and_09_in_memory_dedup_adaptive_queries_and_secondary_fallback(self):
        passages = [
            {"passage_id": 1, "text": "Quantum surface codes protect logical qubits against superconducting bit-flip decoherence errors."},
            {"passage_id": 2, "text": "Microbial sourdough fermentation synthesizes lactic acid and volatile aromatic ester compounds."},
            {"passage_id": 3, "text": "Convolutional neural networks extract hierarchical spatial features from thoracic chest radiographs."},
            {"passage_id": 4, "text": "Byzantine fault tolerant consensus coordinates distributed blockchain ledger state replication."},
            {"passage_id": 5, "text": "Urban canopy transpiration lowers summer pavement temperatures across dense metropolitan corridors."},
        ]

        # A. When Tavily already returns >= 5 RELEVANT unique candidates in initial batch, stop early & skip OpenAlex.
        sufficient_results = {
            "results": [
                {
                    "title": f"Quantum Surface Codes and Superconducting Qubits {j}",
                    "url": f"https://journal.org/p{j}",
                    "content": "Quantum surface codes protect logical qubits against decoherence errors.",
                    "score": 0.9,
                }
                for j in range(1, 7)
            ]
        }
        cfg_with_oa = Settings(**{**self.settings.__dict__, "enable_openalex": True})
        telemetry_fast: dict = {}
        with patch("backend.services.web_search.requests.post", return_value=_MockResponse(sufficient_results)) as mock_tavily, \
             patch("backend.services.web_search.search_openalex") as mock_oa:
            cands = discover_sources(passages, cfg_with_oa, telemetry_out=telemetry_fast)
        self.assertGreaterEqual(len(cands), 5)
        self.assertFalse(telemetry_fast["adaptive_expanded"])
        self.assertLessEqual(mock_tavily.call_count, 3)
        mock_oa.assert_not_called()

        # B. When Tavily returns only 1 duplicate URL, adaptive expansion & OpenAlex fallback activate.
        sparse_dup = {
            "results": [
                {"title": "Paper 1", "url": "https://journal.org/dup?utm_source=a", "content": "x", "score": 0.9},
                {"title": "Paper 1 Dup", "url": "https://journal.org/dup/?utm_medium=b", "content": "x", "score": 0.8},
            ]
        }
        telemetry_exp: dict = {}
        with patch("backend.services.web_search.requests.post", return_value=_MockResponse(sparse_dup)) as mock_tavily2, \
             patch("backend.services.web_search.search_openalex", return_value=[]) as mock_oa2:
            cands2 = discover_sources(passages, cfg_with_oa, telemetry_out=telemetry_exp)
        self.assertEqual(len(cands2), 1)
        self.assertTrue(telemetry_exp["adaptive_expanded"])
        self.assertGreater(mock_tavily2.call_count, 3)
        self.assertGreater(telemetry_exp["in_memory_dedup_urls"], 0)
        self.assertGreater(mock_oa2.call_count, 0)

    # 7. Unavailable search provider
    def test_07_unavailable_search_provider_handled_cleanly(self):
        import requests as req
        with patch("backend.services.web_search.requests.post", side_effect=req.Timeout("timeout")):
            with self.assertRaises(ExternalServiceError):
                search_tavily("transformer attention embeddings", self.settings)

    # 8. Firecrawl returning empty content (with optional Jina fallback)
    def test_08_firecrawl_empty_content_and_jina_fallback(self):
        cand = SourceCandidate(url="https://js-site.example/article", title="JS Article", search_score=0.9)
        empty_fc = _MockResponse({"success": True, "data": {"markdown": "   ", "metadata": {}}})

        with patch("backend.services.web_content.requests.post", return_value=empty_fc):
            failed = scrape_source(cand, self.settings)
        self.assertFalse(failed.success)
        self.assertIn("no readable text", failed.error.lower())

        jina_ok = _MockResponse(
            text="This article retrieved via Jina Reader explains transformer attention mechanisms and dense embeddings clearly."
        )
        cfg_jina = Settings(**{**self.settings.__dict__, "enable_jina_fallback": True})
        with patch("backend.services.web_content.requests.post", return_value=empty_fc), \
             patch("backend.services.web_content.requests.get", return_value=jina_ok):
            recovered = scrape_source(cand, cfg_jina)
        self.assertTrue(recovered.success)
        self.assertEqual(recovered.extractor, "jina_reader")

    # 10. Multiple overlapping matching windows from the same source merge cleanly
    def test_10_overlapping_windows_from_same_source_merge(self):
        src_text = (
            "Graph neural networks propagate node representations through neighborhood message passing. "
            "Attention coefficients weight adjacent edges dynamically during representation learning. "
            "Spectral Chebyshev filters approximate localized graph convolutions efficiently."
        )
        src_path = Path(TEST_DIR.name) / "gnn_src.txt"
        sub_path = Path(TEST_DIR.name) / "gnn_sub.txt"
        src_path.write_text(src_text, encoding="utf-8")
        sub_path.write_text(src_text, encoding="utf-8")

        report = analyze_document_pair_detailed(src_path, sub_path, "gnn_src.txt", "gnn_sub.txt", self.settings)
        self.assertEqual(report["summary"]["unique_source_documents"], 1)
        self.assertGreaterEqual(report["summary"]["candidate_matches"], 1)
        self.assertLessEqual(
            report["summary"]["confirmed_aligned_passages"],
            report["summary"]["candidate_matches"],
        )

    # 12. Historical results remain correctly associated with their original documents
    def test_12_historical_results_stay_associated_with_original_documents(self):
        from backend.services.database_service import derive_owner_id

        client = app.test_client()
        hdrs = {"X-History-Token": "stage5-owner-key"}
        owner = derive_owner_id("stage5-owner-key")
        doc1 = io.BytesIO(b"Reinforcement learning optimizes cumulative discounted rewards via policy gradients.")
        doc2 = io.BytesIO(b"Blockchain consensus protocols coordinate distributed ledgers using Byzantine fault tolerance.")

        r1 = client.post(
            "/api/analyze",
            headers=hdrs,
            data={"document": (doc1, "rl.txt"), "reference_document": (io.BytesIO(b"Reinforcement learning optimizes cumulative discounted rewards via policy gradients."), "rl_ref.txt")},
            content_type="multipart/form-data",
        ).json
        r2 = client.post(
            "/api/analyze",
            headers=hdrs,
            data={"document": (doc2, "bc.txt"), "reference_document": (io.BytesIO(b"Unrelated topic about ocean salinity gradients."), "ocean_ref.txt")},
            content_type="multipart/form-data",
        ).json

        h1 = get_analysis_by_id(r1["analysis_id"], owner_id=owner)
        h2 = get_analysis_by_id(r2["analysis_id"], owner_id=owner)
        self.assertEqual(h1["filename"], "rl.txt")
        self.assertEqual(h2["filename"], "bc.txt")
        self.assertEqual(h1["document_sha256"], r1["document_sha256"])
        self.assertEqual(h2["document_sha256"], r2["document_sha256"])
        self.assertGreaterEqual(h1["summary"]["confirmed_aligned_passages"], 1)
        self.assertEqual(h2["summary"]["confirmed_aligned_passages"], 0)

    def test_diverse_query_generation_filters_boilerplate(self):
        passages = [
            {"passage_id": 1, "text": "In this paper we propose a method and results are shown in Table 1."},
            {"passage_id": 2, "text": "Bidirectional encoder representations use masked language modeling and self-attention matrices."},
            {"passage_id": 3, "text": "Bidirectional encoder representations use masked language modeling and self-attention matrices."},
        ]
        queries = generate_diverse_document_queries(passages, maximum_queries=6)
        self.assertGreaterEqual(len(queries), 1)
        self.assertTrue(all("Table 1" not in q["query"] for q in queries))


if __name__ == "__main__":
    unittest.main()
