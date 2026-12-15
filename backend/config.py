"""Environment-backed settings for the local plagiarism research prototype."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _load_local_env() -> None:
    """Load simple KEY=VALUE pairs from .env without overriding real env values."""
    env_file = Path(__file__).resolve().parent.parent / ".env"
    if not env_file.is_file():
        return

    for raw_line in env_file.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            os.environ.setdefault(key, value)


def _integer(name: str, default: int, minimum: int = 1) -> int:
    try:
        return max(minimum, int(os.getenv(name, default)))
    except (TypeError, ValueError):
        return default


def _number(name: str, default: float, minimum: float = 0.0) -> float:
    try:
        return max(minimum, float(os.getenv(name, default)))
    except (TypeError, ValueError):
        return default


DETECTION_METHODS = (
    "tfidf_only",
    "minilm_only",
    "mpnet_only",
    "hybrid_minilm",
    "hybrid_mpnet",
)

METHOD_MODEL_MAP = {
    "tfidf_only": None,
    "minilm_only": "all-MiniLM-L6-v2",
    "mpnet_only": "all-mpnet-base-v2",
    "hybrid_minilm": "all-MiniLM-L6-v2",
    "hybrid_mpnet": "all-mpnet-base-v2",
}


@dataclass(frozen=True)
class Settings:
    tavily_api_key: str | None
    firecrawl_api_key: str | None
    database_url: str
    max_file_size_mb: int
    max_search_passages: int
    max_search_queries: int
    max_search_results: int
    max_source_pages: int
    max_source_text_chars: int
    max_source_passages_per_page: int
    top_k_source_matches: int
    semantic_weight: float
    lexical_weight: float
    tfidf_direct_threshold: float
    sbert_semantic_threshold: float
    tfidf_lexical_threshold: float
    combined_high_threshold: float
    combined_likely_threshold: float
    combined_possible_threshold: float
    request_timeout: int
    tavily_search_depth: str
    detection_method: str = "hybrid_minilm"
    sbert_model_name: str = "all-MiniLM-L6-v2"
    mpnet_model_name: str = "all-mpnet-base-v2"
    spacy_model: str = "en_core_web_sm"
    passage_window_size: int = 2
    passage_window_stride: int = 1
    enable_negation_guard: bool = True
    brave_api_key: str | None = None
    enable_openalex: bool = True
    enable_crossref: bool = True
    enable_jina_fallback: bool = True
    cache_ttl_hours: int = 24
    subwindow_words: int = 10
    subwindow_stride: int = 4
    min_meaningful_tokens: int = 5
    max_queries_per_provider: int = 8

    @property
    def max_file_size_bytes(self) -> int:
        return self.max_file_size_mb * 1024 * 1024

    @property
    def alpha(self) -> float:
        """Semantic weight α in H = α * M + (1 - α) * L."""
        semantic, _lexical = self.normalized_weights
        return semantic

    @property
    def detection_threshold(self) -> float:
        """Primary cutoff above which a passage pair is flagged for review."""
        return self.combined_possible_threshold

    @property
    def normalized_weights(self) -> tuple[float, float]:
        if self.detection_method == "tfidf_only":
            return 0.0, 1.0
        if self.detection_method in {"minilm_only", "mpnet_only"}:
            return 1.0, 0.0
        total = self.semantic_weight + self.lexical_weight
        if total <= 0:
            return 0.60, 0.40
        return self.semantic_weight / total, self.lexical_weight / total

    def active_sbert_model(self) -> str | None:
        if self.detection_method == "tfidf_only":
            return None
        if self.detection_method == "mpnet_only" or self.detection_method == "hybrid_mpnet":
            return self.mpnet_model_name
        return self.sbert_model_name

    def with_overrides(
        self,
        detection_method: str | None = None,
        alpha: float | None = None,
        threshold: float | None = None,
    ) -> "Settings":
        """Return a copy of Settings with validated per-request overrides."""
        method = (detection_method or self.detection_method).strip().lower()
        if method not in DETECTION_METHODS:
            raise ValueError(
                f"Unsupported detection method '{detection_method}'. "
                f"Choose from: {', '.join(DETECTION_METHODS)}."
            )
        sem = self.semantic_weight
        lex = self.lexical_weight
        if alpha is not None:
            clamped = max(0.0, min(1.0, float(alpha)))
            sem = clamped
            lex = round(1.0 - clamped, 6)
        thresh = self.combined_possible_threshold
        if threshold is not None:
            thresh = max(0.0, min(1.0, float(threshold)))
        likely = max(self.combined_likely_threshold, thresh + 0.10) if thresh >= self.combined_likely_threshold else self.combined_likely_threshold
        high = max(self.combined_high_threshold, likely + 0.10) if likely >= self.combined_high_threshold else self.combined_high_threshold
        return Settings(
            tavily_api_key=self.tavily_api_key,
            firecrawl_api_key=self.firecrawl_api_key,
            database_url=self.database_url,
            max_file_size_mb=self.max_file_size_mb,
            max_search_passages=self.max_search_passages,
            max_search_queries=self.max_search_queries,
            max_search_results=self.max_search_results,
            max_source_pages=self.max_source_pages,
            max_source_text_chars=self.max_source_text_chars,
            max_source_passages_per_page=self.max_source_passages_per_page,
            top_k_source_matches=self.top_k_source_matches,
            semantic_weight=sem,
            lexical_weight=lex,
            tfidf_direct_threshold=self.tfidf_direct_threshold,
            sbert_semantic_threshold=self.sbert_semantic_threshold,
            tfidf_lexical_threshold=self.tfidf_lexical_threshold,
            combined_high_threshold=min(0.99, high),
            combined_likely_threshold=min(0.95, likely),
            combined_possible_threshold=thresh,
            request_timeout=self.request_timeout,
            tavily_search_depth=self.tavily_search_depth,
            detection_method=method,
            sbert_model_name=self.sbert_model_name,
            mpnet_model_name=self.mpnet_model_name,
            spacy_model=self.spacy_model,
            passage_window_size=self.passage_window_size,
            passage_window_stride=self.passage_window_stride,
            enable_negation_guard=self.enable_negation_guard,
            brave_api_key=self.brave_api_key,
            enable_openalex=self.enable_openalex,
            enable_crossref=self.enable_crossref,
            enable_jina_fallback=self.enable_jina_fallback,
            cache_ttl_hours=self.cache_ttl_hours,
            subwindow_words=self.subwindow_words,
            subwindow_stride=self.subwindow_stride,
            min_meaningful_tokens=self.min_meaningful_tokens,
            max_queries_per_provider=self.max_queries_per_provider,
        )

    @classmethod
    def from_environment(cls) -> "Settings":
        _load_local_env()
        depth = os.getenv("TAVILY_SEARCH_DEPTH", "basic").lower()
        if depth not in {"basic", "advanced", "fast", "ultra-fast"}:
            depth = "basic"
        method = os.getenv("DETECTION_METHOD", "hybrid_minilm").strip().lower()
        if method not in DETECTION_METHODS:
            method = "hybrid_minilm"
        semantic_weight = min(1.0, _number("SEMANTIC_WEIGHT", 0.60))
        lexical_env = os.getenv("LEXICAL_WEIGHT")
        lexical_weight = min(1.0, _number("LEXICAL_WEIGHT", 1.0 - semantic_weight)) if lexical_env is not None else round(1.0 - semantic_weight, 6)
        return cls(
            tavily_api_key=os.getenv("TAVILY_API_KEY") or None,
            firecrawl_api_key=os.getenv("FIRECRAWL_API_KEY") or None,
            database_url=os.getenv("DATABASE_URL", "sqlite:///./plagiarism.db"),
            max_file_size_mb=_integer("MAX_FILE_SIZE_MB", 10),
            max_search_passages=_integer("MAX_SEARCH_PASSAGES", 10),
            max_search_queries=_integer("MAX_SEARCH_QUERIES", 20),
            max_search_results=min(20, _integer("MAX_SEARCH_RESULTS", 5)),
            max_source_pages=min(5, _integer("MAX_SOURCE_PAGES", 5)),
            max_source_text_chars=_integer("MAX_SOURCE_TEXT_CHARS", 50000),
            max_source_passages_per_page=_integer("MAX_SOURCE_PASSAGES_PER_PAGE", 200),
            top_k_source_matches=_integer("TOP_K_SOURCE_MATCHES", 3),
            semantic_weight=semantic_weight,
            lexical_weight=lexical_weight,
            tfidf_direct_threshold=_number("TFIDF_DIRECT_THRESHOLD", 0.85),
            sbert_semantic_threshold=_number("SBERT_SEMANTIC_THRESHOLD", 0.75),
            tfidf_lexical_threshold=_number("TFIDF_LEXICAL_THRESHOLD", 0.55),
            combined_high_threshold=_number("COMBINED_HIGH_THRESHOLD", 0.85),
            combined_likely_threshold=_number("COMBINED_LIKELY_THRESHOLD", 0.70),
            combined_possible_threshold=_number("COMBINED_POSSIBLE_THRESHOLD", 0.50),
            request_timeout=_integer("REQUEST_TIMEOUT", 30),
            tavily_search_depth=depth,
            detection_method=method,
            sbert_model_name=os.getenv("SBERT_MODEL_NAME", "all-MiniLM-L6-v2"),
            mpnet_model_name=os.getenv("MPNET_MODEL_NAME", "all-mpnet-base-v2"),
            spacy_model=os.getenv("SPACY_MODEL", "en_core_web_sm"),
            passage_window_size=_integer("PASSAGE_WINDOW_SIZE", 2),
            passage_window_stride=_integer("PASSAGE_WINDOW_STRIDE", 1),
            enable_negation_guard=os.getenv("ENABLE_NEGATION_GUARD", "true").lower() not in {"0", "false", "no"},
            brave_api_key=os.getenv("BRAVE_API_KEY") or None,
            enable_openalex=os.getenv("ENABLE_OPENALEX", "true").lower() not in {"0", "false", "no"},
            enable_crossref=os.getenv("ENABLE_CROSSREF", "true").lower() not in {"0", "false", "no"},
            enable_jina_fallback=os.getenv("ENABLE_JINA_FALLBACK", "true").lower() not in {"0", "false", "no"},
            cache_ttl_hours=_integer("CACHE_TTL_HOURS", 24),
            subwindow_words=_integer("SUBWINDOW_WORDS", 10),
            subwindow_stride=_integer("SUBWINDOW_STRIDE", 4),
            min_meaningful_tokens=_integer("MIN_MEANINGFUL_TOKENS", 5),
            max_queries_per_provider=_integer("MAX_QUERIES_PER_PROVIDER", 8),
        )
