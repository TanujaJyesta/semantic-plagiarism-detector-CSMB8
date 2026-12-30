"""Automated tests for alignment-based sentence and span highlighting."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

TEST_DIR = tempfile.TemporaryDirectory()

from backend.config import Settings  # noqa: E402
from backend.services.evidence_analyzer import analyze_evidence  # noqa: E402
from backend.services.highlighter import (  # noqa: E402
    compute_aligned_highlight_spans,
    render_highlighted_html,
)


class HighlighterTests(unittest.TestCase):
    def test_01_identical_sentence_and_minor_hyphen_spacing_highlights_complete_sentence(self):
        sub = (
            "At the end, we also provide a user- friendly demo platform that allows users to "
            "upload a text library and intuitively participate in the plagiarism analysis."
        )
        src = (
            "At the end, we also provide a user-friendly demo platform that allows users to "
            "upload a text library and intuitively participate in the plagiarism analysis."
        )
        spans = compute_aligned_highlight_spans(sub, src)
        self.assertEqual(len(spans["submitted"]), 1)
        self.assertEqual(len(spans["source"]), 1)
        self.assertEqual(spans["submitted"][0]["start"], 0)
        self.assertEqual(spans["submitted"][0]["end"], len(sub))
        self.assertEqual(spans["source"][0]["start"], 0)
        self.assertEqual(spans["source"][0]["end"], len(src))

        rendered = render_highlighted_html(sub, spans["submitted"])
        self.assertTrue(rendered.startswith('<mark class="term-hit">At the end,'))
        self.assertTrue(rendered.endswith("plagiarism analysis.</mark>"))

    def test_02_partially_copied_sentence_highlights_contiguous_span_only(self):
        sub = "In our experiments, neural networks learn hierarchical features from raw medical images efficiently."
        src = "Deep neural networks learn hierarchical features from raw medical images."
        spans = compute_aligned_highlight_spans(sub, src)
        self.assertEqual(len(spans["submitted"]), 1)
        self.assertEqual(len(spans["source"]), 1)

        s_sub = spans["submitted"][0]
        highlighted_sub = sub[s_sub["start"] : s_sub["end"]]
        self.assertIn("neural networks learn hierarchical features from raw medical images", highlighted_sub)
        self.assertNotIn("In our experiments", highlighted_sub)
        self.assertNotIn("efficiently", highlighted_sub)

        s_src = spans["source"][0]
        highlighted_src = src[s_src["start"] : s_src["end"]]
        self.assertNotIn("Deep", highlighted_src)

    def test_03_paraphrased_sentence_does_not_highlight_unmatched_words(self):
        sub = "Consistent physical exercise strengthens cardiac muscle and improves vascular circulation."
        src = "Regular aerobic workouts boost heart performance and enhance blood flow throughout arteries."
        spans = compute_aligned_highlight_spans(sub, src)
        self.assertEqual(spans["submitted"], [])
        self.assertEqual(spans["source"], [])

        # Light paraphrase with two shared anchors -> only shared terms highlighted
        sub2 = "Machine learning systems detect paraphrased sentences across academic documents."
        src2 = "Machine learning models identify paraphrased passages in scholarly manuscripts."
        spans2 = compute_aligned_highlight_spans(sub2, src2)
        sub_html = render_highlighted_html(sub2, spans2["submitted"])
        self.assertIn('<mark class="term-hit">Machine learning</mark>', sub_html)
        self.assertNotIn('<mark class="term-hit">systems</mark>', sub_html)
        self.assertNotIn('<mark class="term-hit">documents</mark>', sub_html)

    def test_04_short_copied_phrase_inside_longer_paragraph(self):
        sub = (
            "In modern computational linguistics, many architectures are evaluated across benchmarks. "
            "A comprehensive detection method is proposed using transformer-based models and cosine similarity "
            "for institutional document verification across multilingual archives."
        )
        src = "A comprehensive detection method is proposed using transformer-based models and cosine similarity."
        spans = compute_aligned_highlight_spans(sub, src)
        self.assertEqual(len(spans["submitted"]), 1)
        s0 = spans["submitted"][0]
        extracted = sub[s0["start"] : s0["end"]]
        self.assertEqual(
            extracted,
            "A comprehensive detection method is proposed using transformer-based models and cosine similarity",
        )
        self.assertEqual(spans["source"][0]["start"], 0)
        self.assertEqual(spans["source"][0]["end"], len(src))

    def test_05_unrelated_sentences_produce_no_highlights(self):
        sub = "Quantum error correction protects superconducting qubits against bit-flip decoherence."
        src = "Microbial fermentation in sourdough starters synthesizes lactic acid and aromatic esters."
        spans = compute_aligned_highlight_spans(sub, src)
        self.assertEqual(spans["submitted"], [])
        self.assertEqual(spans["source"], [])

    def test_06_evidence_analyzer_attaches_highlight_spans_without_altering_scores(self):
        cfg = Settings.from_environment().with_overrides(detection_method="hybrid_minilm", alpha=0.60, threshold=0.50)
        text = "At the end, we also provide a user-friendly demo platform for interactive plagiarism analysis."
        ev = analyze_evidence(
            {"text": text, "page": 1, "position": 1},
            {"title": "Demo Paper", "url": "https://example.org/demo", "text": text, "position": 1},
            tfidf_score=1.0,
            sbert_score=1.0,
            settings=cfg,
        )
        self.assertEqual(ev["similarity"]["combined"], 1.0)
        self.assertEqual(ev["highlight_spans"]["submitted"][0]["end"], len(text))
        self.assertEqual(ev["highlight_spans"]["source"][0]["end"], len(text))


if __name__ == "__main__":
    unittest.main()
