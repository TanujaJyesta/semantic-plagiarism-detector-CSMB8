"""Regression tests for false-positive elimination, academic filtering, and exact hybrid math."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

TEST_DIR = tempfile.TemporaryDirectory()
TEST_DB = Path(TEST_DIR.name) / "accuracy_noise.db"
os.environ["DATABASE_URL"] = f"sqlite:///{TEST_DB}"

from backend.config import Settings  # noqa: E402
from backend.database.database import configure_database, initialize_database  # noqa: E402
from backend.services.evidence_analyzer import analyze_evidence  # noqa: E402
from backend.services.plagiarism_pipeline import analyze_document_pair_detailed  # noqa: E402
from backend.services.sbert_model import (  # noqa: E402
    MODEL_NAME,
    MPNET_MODEL_NAME,
    calculate_sbert_similarity,
    clear_embedding_cache,
    generate_embeddings,
)
from backend.services.tfidf_model import calculate_tfidf_similarity  # noqa: E402


class AccuracyAndNoiseFilterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        configure_database(f"sqlite:///{TEST_DB}")
        initialize_database()

    def setUp(self):
        self.settings = Settings.from_environment().with_overrides(
            detection_method="hybrid_minilm", alpha=0.50, threshold=0.50
        )

    def _score_pair(self, text_a: str, text_b: str, settings: Settings | None = None) -> dict:
        cfg = settings or self.settings
        stu = {"text": text_a, "page": 1, "position": 1}
        src = {"title": "Source", "url": "https://example.org/s", "text": text_b, "position": 1}
        tfidf = float(calculate_tfidf_similarity([src], [stu])[0][0])
        model_name = cfg.active_sbert_model() or MODEL_NAME
        sbert = float(calculate_sbert_similarity([src], [stu], model_name=model_name)[0][0])
        return analyze_evidence(stu, src, tfidf, sbert, cfg)

    # 1. Two unrelated passages containing "Fig."
    def test_01_fig_label_does_not_flag(self):
        ev_exact = self._score_pair("Fig.", "Fig.")
        self.assertEqual(ev_exact["risk"], "no_strong_evidence")

        ev_ctx = self._score_pair(
            "Fig. 1 shows rainfall measurements in coastal regions.",
            "Fig. 4 illustrates semiconductor lithography throughput.",
        )
        self.assertEqual(ev_ctx["risk"], "no_strong_evidence")

    # 2. Common technical terms such as "[8] and cosine similarity" vs "Cosine Similarity"
    def test_02_generic_technical_terms_do_not_flag(self):
        ev1 = self._score_pair("[8] and cosine similarity", "Cosine Similarity")
        self.assertEqual(ev1["risk"], "no_strong_evidence")

        ev2 = self._score_pair(
            "We apply cosine similarity and TF-IDF for machine learning text classification.",
            "TF-IDF and cosine similarity are used in machine learning classification.",
        )
        self.assertEqual(ev2["risk"], "no_strong_evidence")

    # 3. Different DOI identifiers
    def test_03_doi_identifiers_do_not_flag(self):
        ev = self._score_pair(
            "DOI: 10.1109/CVPR.2022.00123",
            "DOI: 10.1007/978-3-030-58536-5_12",
        )
        self.assertEqual(ev["risk"], "no_strong_evidence")

    # 4. Standard Creative Commons licence statements
    def test_04_creative_commons_license_does_not_flag(self):
        cc_text = (
            "This is an open access article distributed under the terms of the "
            "Creative Commons Attribution License (https://creativecommons.org/licenses/by/4.0/)."
        )
        ev = self._score_pair(cc_text, cc_text)
        self.assertEqual(ev["risk"], "no_strong_evidence")

    # 5. Identical meaningful paragraphs
    def test_05_identical_meaningful_paragraphs_detected(self):
        para = (
            "Topological stabilizer measurements detect syndrome defects in superconducting qubit lattices, "
            "preserving logical quantum memory coherence across repeated error-correction cycles."
        )
        ev = self._score_pair(para, para)
        self.assertEqual(ev["risk"], "highly_suspicious")
        self.assertGreaterEqual(ev["similarity"]["combined"], 0.95)

    # 6. Genuine paraphrased plagiarism
    def test_06_genuine_paraphrased_plagiarism_detected(self):
        cfg_mpnet = self.settings.with_overrides(detection_method="hybrid_mpnet", alpha=0.60, threshold=0.45)
        ev = self._score_pair(
            "Consistent physical exercise strengthens cardiac muscle and improves vascular circulation in adults.",
            "Regular aerobic workouts boost heart performance and enhance blood flow throughout adult arteries.",
            cfg_mpnet,
        )
        self.assertNotEqual(ev["risk"], "no_strong_evidence")
        self.assertGreaterEqual(ev["similarity"]["sbert"], 0.70)

    # 7 & 8. Academic citations, bibliography sections, figure captions, and table headings
    def test_07_and_08_citations_bibliography_captions_filtered(self):
        ref_path = Path(TEST_DIR.name) / "acad_ref.txt"
        sub_path = Path(TEST_DIR.name) / "acad_sub.txt"
        shared_noise = (
            "Figure 1: System architecture.\n"
            "Table 2: Evaluation metrics.\n"
            "References\n"
            "[1] J. Smith et al., Semantic Plagiarism Analysis, Journal of NLP, 2021.\n"
            "Copyright (c) 2023 IEEE. All rights reserved.\n"
        )
        ref_path.write_text(
            "Quantum surface codes protect superconducting qubits from bit-flip noise.\n" + shared_noise,
            encoding="utf-8",
        )
        sub_path.write_text(
            "Microbial sourdough fermentation synthesizes lactic acid and volatile esters.\n" + shared_noise,
            encoding="utf-8",
        )
        report = analyze_document_pair_detailed(ref_path, sub_path, "acad_ref.txt", "acad_sub.txt", self.settings)
        self.assertEqual(report["summary"]["confirmed_aligned_passages"], 0)
        self.assertEqual(report["summary"]["overall_risk"], "no_strong_evidence")

    # 9. Very short but genuinely copied meaningful passages
    def test_09_short_meaningful_copied_passage_preserved(self):
        short_claim = "Topological stabilizer measurements detect syndrome defects in superconducting qubit lattices."
        ev = self._score_pair(short_claim, short_claim)
        self.assertNotEqual(ev["risk"], "no_strong_evidence")
        self.assertGreaterEqual(ev["similarity"]["combined"], 0.95)

    # 10. Full-length / real research paper PDFs (MiniLM and MPNet)
    def test_10_real_research_paper_pdfs_minilm_and_mpnet(self):
        repo_root = Path(__file__).resolve().parent.parent.parent
        abstract_pdf = repo_root / "BATCH B8 ABSTRACT.pdf"
        source_pdf = repo_root / "data" / "source.pdf"
        if not abstract_pdf.is_file() or not source_pdf.is_file():
            self.skipTest("Sample PDFs missing.")

        for method in ("hybrid_minilm", "hybrid_mpnet"):
            cfg = self.settings.with_overrides(detection_method=method, alpha=0.50, threshold=0.60)
            report = analyze_document_pair_detailed(
                source_pdf, abstract_pdf, "source.pdf", "BATCH B8 ABSTRACT.pdf", cfg
            )
            self.assertEqual(report["status"], "completed")
            for match in report["matches"]:
                sim = match["similarity"]
                expected_h = 0.50 * sim["sbert"] + 0.50 * sim["tfidf"]
                self.assertAlmostEqual(sim["combined"], expected_h, places=3)

    # 11. Large MPNet batch exceeding embedding cache capacity
    def test_11_large_mpnet_batch_exceeding_cache(self):
        clear_embedding_cache()
        items = [{"text": f"Distinctive scientific statement {i} about protein folding kinetics."} for i in range(2150)]
        emb = generate_embeddings(items, model_name=MPNET_MODEL_NAME, batch_size=64)
        self.assertEqual(emb.shape, (2150, 768))

    # 12. Exact mathematical consistency between component scores and hybrid score
    def test_12_hybrid_formula_consistency(self):
        for method in ("hybrid_minilm", "hybrid_mpnet"):
            for alpha in (0.30, 0.50, 0.75):
                cfg = self.settings.with_overrides(detection_method=method, alpha=alpha, threshold=0.50)
                ev = self._score_pair(
                    "Convolutional neural networks extract hierarchical spatial features from thoracic chest radiographs.",
                    "Convolutional neural networks learn hierarchical spatial representations from chest X-ray images.",
                    cfg,
                )
                sim = ev["similarity"]
                expected = alpha * sim["sbert"] + (1.0 - alpha) * sim["tfidf"]
                self.assertAlmostEqual(sim["combined"], expected, places=3)


if __name__ == "__main__":
    unittest.main()
