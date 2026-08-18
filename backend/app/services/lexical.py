"""Lexical (BM25) leg of the hybrid retriever.

Design note on BM25 in Postgres, per the plan:

  * The production choice is ParadeDB `pg_search` (Tantivy-backed real BM25 with
    IDF, TF saturation and length normalization). It is not on every managed
    Postgres (Neon disabled it for new projects in 2026), so it is optional.
  * The zero-dependency fallback wired here is native `tsvector` + `ts_rank_cd`.
    This is NOT true BM25 -- `ts_rank` has no IDF, no TF saturation and no
    document-length normalization -- so it is a weaker lexical signal. We use it
    only so the server reference runs anywhere; the published metrics and the
    on-device build use the portable Okapi BM25 in `eval/ir/bm25.py` /
    `frontend/src/engine/bm25.ts`, which is real BM25.

`ensure_fts` creates a GIN index over title+raw_text. `lexical_search` returns
a ranked list of (product_id, score). If `pg_search` is available the caller can
switch `BACKEND` to "pg_search".
"""
from __future__ import annotations

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

BACKEND = "tsvector"  # or "pg_search" where the extension is installed


async def ensure_fts(db: AsyncSession) -> None:
    """Create the full-text GIN index if it does not exist (tsvector backend)."""
    await db.execute(text(
        "CREATE INDEX IF NOT EXISTS products_fts_idx ON products "
        "USING gin (to_tsvector('english', coalesce(title,'') || ' ' || coalesce(raw_text,'')))"
    ))
    await db.commit()


async def lexical_search(query: str, k: int, db: AsyncSession) -> list[tuple[int, float]]:
    if BACKEND == "pg_search":
        # ParadeDB pg_search (Tantivy BM25). Requires the extension + a bm25 index.
        sql = text(
            "SELECT id, paradedb.score(id) AS score FROM products "
            "WHERE id @@@ :q ORDER BY score DESC LIMIT :k"
        )
        rows = (await db.execute(sql, {"q": query, "k": k})).fetchall()
        return [(r.id, float(r.score)) for r in rows]

    # tsvector fallback (websearch parsing handles quotes / negation gracefully)
    sql = text(
        "SELECT id, ts_rank_cd("
        "  to_tsvector('english', coalesce(title,'') || ' ' || coalesce(raw_text,'')),"
        "  websearch_to_tsquery('english', :q)) AS score "
        "FROM products "
        "WHERE to_tsvector('english', coalesce(title,'') || ' ' || coalesce(raw_text,'')) "
        "      @@ websearch_to_tsquery('english', :q) "
        "ORDER BY score DESC LIMIT :k"
    )
    rows = (await db.execute(sql, {"q": query, "k": k})).fetchall()
    return [(r.id, float(r.score)) for r in rows]
