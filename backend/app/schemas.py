from datetime import datetime
from typing import Any
from pydantic import BaseModel, Field


class ExtractedTags(BaseModel):
    category: str
    subcategory: str
    key_features: list[str]
    use_case: str
    target_audience: str
    complexity: str
    sentiment: str


class ExtractRequest(BaseModel):
    text: str = Field(..., min_length=10, max_length=10000)
    product_id: int | None = None


class ExtractResponse(BaseModel):
    tags: ExtractedTags
    product_id: int | None
    latency_ms: float


class SearchResult(BaseModel):
    product_id: int
    asin: str
    title: str
    tags: ExtractedTags
    similarity_score: float
    rank: int
    # Per-leg diagnostics (populated for hybrid / rerank stages)
    dense_rank: int | None = None
    lexical_rank: int | None = None
    rrf_score: float | None = None
    ce_score: float | None = None


class SearchResponse(BaseModel):
    query: str
    stage: str
    results: list[SearchResult]
    latency_ms: float
    stage_latency_ms: dict[str, float] = {}
    total_results: int


class ProductResponse(BaseModel):
    id: int
    asin: str
    title: str
    description: str | None
    raw_text: str
    tags: ExtractedTags | None
    created_at: datetime

    class Config:
        from_attributes = True


class EvaluationMetrics(BaseModel):
    """Retrieval-quality report. The circular tag precision/recall headline was
    removed in Phase 0; quality is now the per-stage IR ladder produced by the
    eval/ harness (nDCG@10 / MRR@10 / Recall) plus measured search latency."""
    total_products: int
    tagged_products: int
    ir_ladder: dict[str, Any] | None = None
    n_queries_evaluated: int | None = None
    note: str


class HealthResponse(BaseModel):
    status: str
    database: str
    total_products: int
    tagged_products: int
