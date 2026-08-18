"""Data-integrity tests: tag schema, embedding dimension, pgvector ordering."""

import pytest
from httpx import AsyncClient
from sqlalchemy import text
from app.database import AsyncSessionLocal


@pytest.mark.asyncio
async def test_stored_tags_have_required_fields(client: AsyncClient):
    async with AsyncSessionLocal() as db:
        rows = (await db.execute(text("SELECT tags FROM product_tags ORDER BY RANDOM() LIMIT 30"))).fetchall()
    required = {"category", "subcategory", "key_features", "use_case", "target_audience", "complexity", "sentiment"}
    assert rows
    for (tags,) in rows:
        assert required <= tags.keys()
        assert tags["complexity"] in {"Beginner", "Intermediate", "Advanced"}
        assert tags["sentiment"] in {"Positive", "Neutral", "Negative"}
        assert isinstance(tags["key_features"], list)


@pytest.mark.asyncio
async def test_embeddings_are_384_dim():
    async with AsyncSessionLocal() as db:
        rows = (await db.execute(text(
            "SELECT vector_dims(embedding) FROM product_tags WHERE embedding IS NOT NULL LIMIT 10"
        ))).fetchall()
    assert rows, "no embeddings found"
    assert all(r[0] == 384 for r in rows)


@pytest.mark.asyncio
async def test_pgvector_topk_ordering():
    async with AsyncSessionLocal() as db:
        probe = (await db.execute(text(
            "SELECT embedding FROM product_tags WHERE embedding IS NOT NULL LIMIT 1"
        ))).fetchone()
        assert probe is not None
        vec_str = str(probe[0])
        sims = [r[0] for r in (await db.execute(text(
            "SELECT 1 - (embedding <=> cast(:q as vector)) AS sim FROM product_tags "
            "WHERE embedding IS NOT NULL ORDER BY embedding <=> cast(:q as vector) LIMIT 15"
        ), {"q": vec_str})).fetchall()]
    assert sims[0] >= 0.999  # self match
    assert sims == sorted(sims, reverse=True)


@pytest.mark.asyncio
async def test_corpus_and_embedding_coverage():
    async with AsyncSessionLocal() as db:
        total = (await db.execute(text("SELECT COUNT(*) FROM products"))).scalar_one()
        embedded = (await db.execute(text(
            "SELECT COUNT(*) FROM product_tags WHERE embedding IS NOT NULL"
        ))).scalar_one()
    assert total >= 50
    assert embedded / total >= 0.9
