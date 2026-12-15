"""SQLAlchemy ORM models for analyses, sentence/passage matches, and web sources."""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import Boolean, Column, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import relationship

from backend.database.database import Base


def _utc_now():
    return datetime.now(timezone.utc)


class Analysis(Base):
    __tablename__ = "analyses"

    id = Column(Integer, primary_key=True, index=True)
    source_document = Column(String, nullable=True)
    submitted_document = Column(String, nullable=True)
    filename = Column(String, nullable=True)
    document_sha256 = Column(String(64), nullable=True, index=True)
    analysis_uuid = Column(String(36), nullable=True, index=True)
    reference_filename = Column(String, nullable=True)
    status = Column(String, default="completed", nullable=False)
    total_passages = Column(Integer, default=0)
    searched_passages = Column(Integer, default=0)
    source_count = Column(Integer, default=0)
    retrieved_source_count = Column(Integer, default=0)
    readable_source_count = Column(Integer, default=0)
    unique_source_count = Column(Integer, default=0)
    candidate_match_count = Column(Integer, default=0)
    merged_match_count = Column(Integer, default=0)
    suspicious_match_count = Column(Integer, default=0)
    highest_similarity = Column(Float, default=0.0)
    overall_risk = Column(String, default="no_strong_evidence")
    detection_method = Column(String, default="hybrid_minilm")
    model_name = Column(String, default="all-MiniLM-L6-v2")
    alpha = Column(Float, default=0.60)
    detection_threshold = Column(Float, default=0.50)
    error_message = Column(Text, nullable=True)
    source_sentence_count = Column(Integer, default=0)
    submitted_sentence_count = Column(Integer, default=0)
    matched_sentence_count = Column(Integer, default=0)
    created_at = Column(DateTime, default=_utc_now)

    matches = relationship(
        "MatchResult",
        back_populates="analysis",
        cascade="all, delete-orphan",
    )
    sources = relationship(
        "SourceRecord",
        back_populates="analysis",
        cascade="all, delete-orphan",
    )


class MatchResult(Base):
    __tablename__ = "match_results"

    id = Column(Integer, primary_key=True, index=True)
    analysis_id = Column(Integer, ForeignKey("analyses.id"), nullable=False)
    source_sentence_id = Column(Integer, nullable=True)
    submitted_sentence_id = Column(Integer, nullable=True)
    source_page = Column(Integer, nullable=True)
    submitted_page = Column(Integer, nullable=True)
    source_text = Column(Text, nullable=False)
    submitted_text = Column(Text, nullable=False)
    matched_span_text = Column(Text, nullable=True)
    char_start = Column(Integer, nullable=True)
    char_end = Column(Integer, nullable=True)
    tfidf_score = Column(Float, nullable=False)
    sbert_score = Column(Float, nullable=False)
    containment_score = Column(Float, default=0.0)
    merged_window_count = Column(Integer, default=1)
    granularity_level = Column(String, nullable=True)
    match_type = Column(String, nullable=False)
    paraphrase_level = Column(String, nullable=True)
    explanation = Column(Text, nullable=False)
    page_number = Column(Integer, nullable=True)
    source_title = Column(String, nullable=True)
    source_url = Column(String, nullable=True)
    combined_score = Column(Float, default=0.0)
    alpha = Column(Float, default=0.60)
    detection_threshold = Column(Float, default=0.50)
    risk_level = Column(String, default="no_strong_evidence")
    matched_terms_json = Column(Text, nullable=True)
    polarity_conflict = Column(Boolean, default=False)
    polarity_reason = Column(Text, nullable=True)

    analysis = relationship("Analysis", back_populates="matches")


class SourceRecord(Base):
    __tablename__ = "source_records"

    id = Column(Integer, primary_key=True, index=True)
    analysis_id = Column(Integer, ForeignKey("analyses.id"), nullable=False)
    title = Column(String, nullable=False)
    url = Column(String, nullable=False)
    retrieval_status = Column(String, nullable=False)
    error_message = Column(Text, nullable=True)
    search_score = Column(Float, default=0.0)

    analysis = relationship("Analysis", back_populates="sources")
