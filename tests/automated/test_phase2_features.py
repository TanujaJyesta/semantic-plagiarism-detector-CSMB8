"""Phase 2 & 3 automated tests: extraction edge cases, 5 models, hard-negatives, and API."""

from __future__ import annotations

import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pymupdf
from docx import Document
from docx.enum.text import WD_BREAK

TEST_DIR = tempfile.TemporaryDirectory()

from backend.app import app  # noqa: E402
from backend.config import DETECTION_METHODS, Settings  # noqa: E402
from backend.database.database import configure_database, initialize_database  # noqa: E402
from backend.services.document_processor import (  # noqa: E402
    build_overlapping_passages,
    extract_docx_text,
    extract_pdf_text,
    extract_txt_text,
    split_sentences,
)
from backend.services.evidence_analyzer import analyze_evidence  # noqa: E402
from backend.services.exceptions import DocumentProcessingError  # noqa: E402
from backend.services.history_service import get_analysis_by_id  # noqa: E402
from backend.services.plagiarism_detector import classify_paraphrase_level  # noqa: E402
from backend.services.plagiarism_pipeline import (  # noqa: E402
    analyze_document_pair_detailed,
    analyze_web_document,
)
from backend.services.sbert_model import calculate_sbert_similarity  # noqa: E402
from backend.services.tfidf_model import calculate_tfidf_similarity  # noqa: E402
from backend.services.web_content import WebSource, retrieve_sources  # noqa: E402
from backend.services.web_search import SourceCandidate  # noqa: E402


class Phase2FeatureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        configure_database("in-memory")
        initialize_database()

    def setUp(self):
        os.environ["TAVILY_API_KEY"] = "mock-tavily"
        os.environ["FIRECRAWL_API_KEY"] = "mock-firecrawl"
        self.settings = Settings.from_environment()

    def test_corrupted_pdf_docx_and_binary_txt_raise_processing_error(self):
        bad_pdf = Path(TEST_DIR.name) / "corrupted.pdf"
        bad_pdf.write_bytes(b"%PDF-1.4-corrupted-bytes-only")
        with self.assertRaises(DocumentProcessingError):
            extract_pdf_text(bad_pdf)

        bad_docx = Path(TEST_DIR.name) / "corrupted.docx"
        bad_docx.write_bytes(b"not a zip archive")
        with self.assertRaises(DocumentProcessingError):
            extract_docx_text(bad_docx)

        bin_txt = Path(TEST_DIR.name) / "binary.txt"
        bin_txt.write_bytes(b"abc\x00\x00\x00def")
        with self.assertRaises(DocumentProcessingError):
            extract_txt_text(bin_txt)

    def test_docx_tables_and_page_breaks_plus_pdf_extraction(self):
        docx_path = Path(TEST_DIR.name) / "rich.docx"
        doc = Document()
        doc.add_paragraph("First page introduction about neural networks.")
        p_break = doc.add_paragraph()
        p_break.add_run().add_break(WD_BREAK.PAGE)
        doc.add_paragraph("Second page discusses evaluation metrics.")
        table = doc.add_table(rows=1, cols=2)
        table.cell(0, 0).text = "Metric"
        table.cell(0, 1).text = "F1 Score"
        doc.save(docx_path)

        pages = extract_docx_text(docx_path)
        self.assertEqual(len(pages), 2)
        self.assertEqual(pages[0]["page_number"], 1)
        self.assertEqual(pages[1]["page_number"], 2)
        self.assertIn("F1 Score", pages[1]["text"])

        # Real PDF extraction via PyMuPDF
        pdf_path = Path(TEST_DIR.name) / "sample.pdf"
        pdf_doc = pymupdf.open()
        p1 = pdf_doc.new_page()
        p1.insert_text((72, 72), "Dr. Smith showed in Fig. 1 that semantic embeddings work reliably.")
        p2 = pdf_doc.new_page()
        p2.insert_text((72, 72), "Second page confirms reproducibility.")
        pdf_doc.save(pdf_path)
        pdf_doc.close()

        pdf_pages = extract_pdf_text(pdf_path)
        self.assertEqual(len(pdf_pages), 2)
        self.assertEqual(pdf_pages[1]["page_number"], 2)

    def test_spacy_splitting_and_overlapping_passages(self):
        text = "Dr. Patel tested Fig. 2 in 2024. The method improved recall. Another experiment confirmed it."
        sents = split_sentences(text)
        self.assertEqual(len(sents), 3)

        records = [{"sentence_id": i + 1, "page_number": 1, "text": s} for i, s in enumerate(sents)]
        passages = build_overlapping_passages(records, window_size=2, stride=1)
        self.assertEqual(len(passages), 2)
        self.assertEqual(passages[0]["sentence_ids"], [1, 2])
        self.assertEqual(passages[1]["sentence_ids"], [2, 3])

    def test_hard_negative_negation_and_antonym_guard(self):
        student = {"text": "Regular exercise improves cardiovascular health.", "page": 1, "position": 1}
        neg_source = {
            "title": "Negated Claim",
            "url": "https://example.org/neg",
            "text": "Regular exercise does not improve cardiovascular health.",
            "position": 1,
        }
        ant_source = {
            "title": "Antonym Claim",
            "url": "https://example.org/ant",
            "text": "Regular exercise worsens cardiovascular health.",
            "position": 1,
        }
        for src in (neg_source, ant_source):
            tfidf = float(calculate_tfidf_similarity([src], [student])[0][0])
            sbert = float(calculate_sbert_similarity([src], [student])[0][0])
            ev = analyze_evidence(student, src, tfidf, sbert, self.settings)
            self.assertTrue(ev["polarity_conflict"]["has_conflict"])
            self.assertEqual(ev["match_type"], "semantic_contradiction")
            self.assertEqual(ev["risk"], "no_strong_evidence")
            self.assertFalse(ev["detection"]["passed_threshold"])

    def test_paraphrase_intensity_and_all_five_methods(self):
        self.assertEqual(
            classify_paraphrase_level(0.95, 0.96, 0.956, self.settings),
            "exact_copying",
        )
        self.assertEqual(
            classify_paraphrase_level(0.60, 0.86, 0.756, self.settings),
            "light_paraphrasing",
        )
        self.assertEqual(
            classify_paraphrase_level(0.30, 0.74, 0.564, self.settings),
            "moderate_paraphrasing",
        )
        self.assertEqual(
            classify_paraphrase_level(0.10, 0.72, 0.472, self.settings),
            "heavy_paraphrasing",
        )

        ref_path = Path(TEST_DIR.name) / "ref.txt"
        sub_path = Path(TEST_DIR.name) / "sub.txt"
        ref_path.write_text(
            "Deep neural networks extract hierarchical representations from raw medical images. "
            "Careful hyperparameter validation prevents overfitting on held-out test sets.",
            encoding="utf-8",
        )
        sub_path.write_text(
            "Deep neural networks extract hierarchical representations from raw medical images. "
            "Rigorous parameter tuning on validation data avoids overfitting on unseen test samples.",
            encoding="utf-8",
        )

        for method in DETECTION_METHODS:
            cfg = self.settings.with_overrides(detection_method=method, alpha=0.65, threshold=0.45)
            report = analyze_document_pair_detailed(ref_path, sub_path, "ref.txt", "sub.txt", cfg)
            self.assertEqual(report["summary"]["detection_method"], method)
            self.assertEqual(report["summary"]["threshold"], 0.45)
            min_expected = 0.35 if method == "tfidf_only" else 0.70
            self.assertGreaterEqual(report["summary"]["highest_similarity"], min_expected)
            self.assertTrue(len(report["document_sentences"]) >= 2)

    def test_web_pipeline_zero_sources_or_failed_scrapes_do_not_crash(self):
        doc_path = Path(TEST_DIR.name) / "web_empty.txt"
        doc_path.write_text(
            "Explainable semantic similarity combines lexical overlap with dense sentence embeddings.",
            encoding="utf-8",
        )
        # 0 candidates from Tavily
        with patch("backend.services.plagiarism_pipeline.discover_sources", return_value=[]):
            report = analyze_web_document(doc_path, "web_empty.txt", self.settings)
        self.assertEqual(report["status"], "completed_with_warnings")
        self.assertEqual(report["matches"], [])
        self.assertEqual(report["summary"]["overall_risk"], "no_strong_evidence")

        # All Firecrawl scrapes fail/blocked
        candidates = [SourceCandidate(url="https://blocked.example/a", title="Blocked", search_score=0.9)]
        failed_src = WebSource(
            url="https://blocked.example/a",
            title="Blocked",
            text="",
            retrieved_at="2026-01-01T00:00:00Z",
            success=False,
            error="Firecrawl returned HTTP 403.",
            search_score=0.9,
        )
        with patch("backend.services.plagiarism_pipeline.discover_sources", return_value=candidates), \
             patch("backend.services.plagiarism_pipeline.retrieve_sources", return_value=[failed_src]):
            report2 = analyze_web_document(doc_path, "web_empty.txt", self.settings)
        self.assertEqual(report2["status"], "completed_with_warnings")
        self.assertTrue(any("blocked" in w.lower() for w in report2["warnings"]))

    def test_max_five_sources_ranked_by_relevance(self):
        candidates = [
            SourceCandidate(url=f"https://example.org/p{i}", title=f"P{i}", search_score=i * 0.1, matched_passage_ids=[1])
            for i in range(1, 9)
        ]
        self.assertEqual(self.settings.max_source_pages, 5)
        with patch("backend.services.web_content.requests.post") as mock_post:
            mock_post.return_value.ok = True
            mock_post.return_value.status_code = 200
            mock_post.return_value.json.return_value = {"data": {"markdown": "Valid source text body.", "metadata": {}}}
            retrieved = retrieve_sources(candidates, self.settings)
        self.assertEqual(len(retrieved), 5)
        self.assertEqual(retrieved[0].url, "https://example.org/p8")

    def test_flask_two_document_upload_and_history_consistency(self):
        from backend.services.database_service import derive_owner_id

        client = app.test_client()
        hdrs = {"X-History-Token": "phase2-test-owner"}
        owner = derive_owner_id("phase2-test-owner")
        ref_bytes = io.BytesIO(b"Explainable AI helps reviewers understand automated similarity decisions.")
        sub_bytes = io.BytesIO(b"Explainable AI helps reviewers understand automated similarity decisions.")
        res = client.post(
            "/api/analyze",
            headers=hdrs,
            data={
                "document": (sub_bytes, "submitted.txt"),
                "reference_document": (ref_bytes, "reference.txt"),
                "detection_method": "hybrid_minilm",
                "alpha": "0.60",
                "threshold": "0.50",
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(res.status_code, 200)
        body = res.json
        self.assertEqual(body["summary"]["detection_method"], "hybrid_minilm")
        self.assertGreaterEqual(body["summary"]["suspicious_matches"], 1)
        self.assertGreaterEqual(body["summary"]["highest_similarity"], 0.90)

        saved = get_analysis_by_id(body["analysis_id"], owner_id=owner)
        self.assertIsNotNone(saved)
        self.assertAlmostEqual(saved["summary"]["highest_similarity"], body["summary"]["highest_similarity"], places=4)
        self.assertEqual(saved["summary"]["threshold"], 0.50)

        # Invalid corrupted upload returns 422
        bad_pdf_res = client.post(
            "/api/analyze",
            data={"document": (io.BytesIO(b"%PDF-broken"), "broken.pdf")},
            content_type="multipart/form-data",
        )
        self.assertEqual(bad_pdf_res.status_code, 422)


if __name__ == "__main__":
    unittest.main()
