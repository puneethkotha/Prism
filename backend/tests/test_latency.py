"""Latency check for the dense stage (encode + pgvector kNN)."""

import time
import statistics
import pytest
from httpx import AsyncClient

QUERIES = [
    "wireless bluetooth headphones", "gaming laptop rtx", "smart home security camera",
    "portable charger usb-c", "mechanical keyboard", "4k ultrawide monitor",
    "fitness tracker heart rate", "usb-c hub", "camera drone 4k", "smart speaker alexa",
]


@pytest.mark.asyncio
async def test_dense_search_latency(client: AsyncClient):
    # warm up (prime the encoder and DB connection)
    for q in QUERIES[:3]:
        await client.get("/search", params={"q": q, "k": 10, "stage": "dense"})

    latencies = []
    for i in range(40):
        q = QUERIES[i % len(QUERIES)]
        start = time.perf_counter()
        resp = await client.get("/search", params={"q": q, "k": 10, "stage": "dense"})
        latencies.append((time.perf_counter() - start) * 1000)
        assert resp.status_code == 200

    s = sorted(latencies)
    p50 = s[int(len(s) * 0.50)]
    p95 = s[int(len(s) * 0.95)]
    print(f"\ndense search: p50={p50:.1f}ms p95={p95:.1f}ms avg={statistics.mean(latencies):.1f}ms")
    # generous bound: encode on CPU dominates; the point is no pathological outliers
    assert p95 < 800, f"dense p95 {p95:.1f}ms too high"
