"""FastAPI endpoint tests for the two-stage hybrid retriever."""

import pytest
from httpx import AsyncClient


@pytest.mark.asyncio
async def test_health_ok(client: AsyncClient):
    resp = await client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] in ("ok", "degraded")
    assert data["total_products"] >= 50


@pytest.mark.asyncio
async def test_dense_stage_returns_k_ordered_results(client: AsyncClient):
    resp = await client.get("/search", params={"q": "wireless noise cancelling headphones", "k": 5, "stage": "dense"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["stage"] == "dense"
    assert data["total_results"] == 5
    assert data["latency_ms"] > 0
    scores = [r["similarity_score"] for r in data["results"]]
    assert scores == sorted(scores, reverse=True)
    # dense similarity is cosine in [0, 1]
    assert all(0.0 <= s <= 1.0 for s in scores)


@pytest.mark.asyncio
async def test_hybrid_stage_runs_and_reports_legs(client: AsyncClient):
    resp = await client.get("/search", params={"q": "wireless headphones", "k": 8, "stage": "hybrid"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["stage"] == "hybrid"
    assert len(data["results"]) > 0
    # at least one result should carry per-leg diagnostics
    assert any(r.get("dense_rank") is not None for r in data["results"])
    assert "rrf" in data["stage_latency_ms"]


@pytest.mark.asyncio
async def test_rerank_stage_runs(client: AsyncClient):
    # downloads the ms-marco-MiniLM cross-encoder on first run
    resp = await client.get("/search", params={"q": "gaming laptop rtx", "k": 5, "stage": "rerank"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["stage"] == "rerank"
    assert len(data["results"]) > 0
    assert "rerank" in data["stage_latency_ms"]
    scores = [r["similarity_score"] for r in data["results"]]
    assert scores == sorted(scores, reverse=True)


@pytest.mark.asyncio
async def test_result_schema(client: AsyncClient):
    resp = await client.get("/search", params={"q": "bluetooth speaker", "k": 3, "stage": "dense"})
    assert resp.status_code == 200
    for r in resp.json()["results"]:
        assert {"product_id", "asin", "title", "tags", "similarity_score", "rank"} <= r.keys()
        tags = r["tags"]
        assert {"category", "subcategory", "key_features", "use_case"} <= tags.keys()
        assert tags["complexity"] in ("Beginner", "Intermediate", "Advanced")
        assert tags["sentiment"] in ("Positive", "Neutral", "Negative")


@pytest.mark.asyncio
async def test_invalid_stage_rejected(client: AsyncClient):
    resp = await client.get("/search", params={"q": "camera", "stage": "magic"})
    assert resp.status_code == 422


@pytest.mark.asyncio
async def test_query_too_short_rejected(client: AsyncClient):
    resp = await client.get("/search", params={"q": "a"})
    assert resp.status_code == 422


@pytest.mark.asyncio
async def test_product_by_id_and_not_found(client: AsyncClient):
    s = await client.get("/search", params={"q": "keyboard", "k": 1, "stage": "dense"})
    pid = s.json()["results"][0]["product_id"]
    ok = await client.get(f"/product/{pid}")
    assert ok.status_code == 200
    assert ok.json()["id"] == pid
    missing = await client.get("/product/99999999")
    assert missing.status_code == 404


@pytest.mark.asyncio
async def test_metrics_endpoint_new_shape(client: AsyncClient):
    resp = await client.get("/metrics")
    assert resp.status_code == 200
    data = resp.json()
    assert data["total_products"] >= 50
    assert "note" in data
    # circular tag precision/recall must be gone
    assert "precision" not in data
    assert "recall" not in data
