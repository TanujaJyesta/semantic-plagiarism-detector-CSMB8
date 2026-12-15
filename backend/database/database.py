"""SQLite database engine, session factory, and safe schema initialization."""

from __future__ import annotations

from sqlalchemy import create_engine
from sqlalchemy.orm import declarative_base, sessionmaker

from backend.config import Settings


DATABASE_URL = Settings.from_environment().database_url

engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False},
)

SessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=engine,
)

Base = declarative_base()


def configure_database(database_url: str) -> None:
    """Rebind the shared session factory, primarily for controlled test databases."""
    global DATABASE_URL, engine
    engine.dispose()
    DATABASE_URL = database_url
    engine = create_engine(
        DATABASE_URL,
        connect_args={"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {},
    )
    SessionLocal.configure(bind=engine)


def initialize_database() -> None:
    """Create current tables and add safe columns to existing local SQLite tables."""
    from backend.database import models  # noqa: F401

    Base.metadata.create_all(bind=engine)
    if not DATABASE_URL.startswith("sqlite"):
        return

    expected_columns = {
        "analyses": {
            "filename": "VARCHAR",
            "document_sha256": "VARCHAR(64)",
            "analysis_uuid": "VARCHAR(36)",
            "reference_filename": "VARCHAR",
            "status": "VARCHAR DEFAULT 'completed'",
            "total_passages": "INTEGER DEFAULT 0",
            "searched_passages": "INTEGER DEFAULT 0",
            "source_count": "INTEGER DEFAULT 0",
            "retrieved_source_count": "INTEGER DEFAULT 0",
            "readable_source_count": "INTEGER DEFAULT 0",
            "unique_source_count": "INTEGER DEFAULT 0",
            "candidate_match_count": "INTEGER DEFAULT 0",
            "merged_match_count": "INTEGER DEFAULT 0",
            "suspicious_match_count": "INTEGER DEFAULT 0",
            "highest_similarity": "FLOAT DEFAULT 0",
            "overall_risk": "VARCHAR DEFAULT 'no_strong_evidence'",
            "detection_method": "VARCHAR DEFAULT 'hybrid_minilm'",
            "model_name": "VARCHAR DEFAULT 'all-MiniLM-L6-v2'",
            "alpha": "FLOAT DEFAULT 0.60",
            "detection_threshold": "FLOAT DEFAULT 0.50",
            "error_message": "TEXT",
        },
        "match_results": {
            "page_number": "INTEGER",
            "source_title": "VARCHAR",
            "source_url": "VARCHAR",
            "matched_span_text": "TEXT",
            "char_start": "INTEGER",
            "char_end": "INTEGER",
            "containment_score": "FLOAT DEFAULT 0",
            "merged_window_count": "INTEGER DEFAULT 1",
            "granularity_level": "VARCHAR",
            "combined_score": "FLOAT DEFAULT 0",
            "alpha": "FLOAT DEFAULT 0.60",
            "detection_threshold": "FLOAT DEFAULT 0.50",
            "paraphrase_level": "VARCHAR",
            "risk_level": "VARCHAR DEFAULT 'no_strong_evidence'",
            "matched_terms_json": "TEXT",
            "polarity_conflict": "BOOLEAN DEFAULT 0",
            "polarity_reason": "TEXT",
        },
    }
    with engine.begin() as connection:
        connection.exec_driver_sql("DROP TABLE IF EXISTS search_cache")
        connection.exec_driver_sql("DROP TABLE IF EXISTS page_cache")
        for table, columns in expected_columns.items():
            existing = {row[1] for row in connection.exec_driver_sql(f"PRAGMA table_info({table})")}
            for name, definition in columns.items():
                if name not in existing:
                    connection.exec_driver_sql(f"ALTER TABLE {table} ADD COLUMN {name} {definition}")
