"""Two-stage hybrid retriever (server reference implementation).

Three switchable configurations, each a measurement point:
  * stage="dense"  : dense-only pgvector kNN (the original system).
  * stage="hybrid" : dense + BM25 (lexical) fused with RRF (k=60).
  * stage="rerank" : hybrid, then a cross-encoder rerank of the fused top-N.

The published IR metrics come from eval/ (the harness), which uses the same
algorithms. This service is the FastAPI reference; it exposes per-leg
diagnostics so a reader can see why a doc ranks where it does.
"""
import time

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.services.embedding import embedding_service
from app.services.lexical import lexical_search
from app.services.fuse import rrf_fuse
from app.services.rerank import reranker
from app.schemas import SearchResult, SearchResponse, ExtractedTags

CANDIDATES = 100  # per-leg depth
FUSE_N = 50       # fused shortlist size fed to the reranker


def _tags_from(row_tags) -> ExtractedTags:
    tags_data = row_tags if isinstance(row_tags, dict) else {}
    try:
        return ExtractedTags(**tags_data)
    except Exception:
        return ExtractedTags(
            category=tags_data.get("category", ""),
            subcategory=tags_data.get("subcategory", ""),
            key_features=tags_data.get("key_features", []),
            use_case=tags_data.get("use_case", ""),
            target_audience=tags_data.get("target_audience", ""),
            complexity=tags_data.get("complexity", "Beginner"),
            sentiment=tags_data.get("sentiment", "Neutral"),
        )


class SearchService:
    async def _dense_leg(self, query_vec_literal: str, k: int, db: AsyncSession) -> list[tuple[int, float]]:
        # Use CAST(...) not :param::vector — SQLAlchemy's colon param parser
        # collides with the `::` cast syntax under the asyncpg driver.
        sql = text(
            "SELECT p.id, 1 - (pt.embedding <=> cast(:qv as vector)) AS sim "
            "FROM product_tags pt JOIN products p ON p.id = pt.product_id "
            "ORDER BY pt.embedding <=> cast(:qv as vector) LIMIT :k"
        )
        rows = (await db.execute(sql, {"qv": query_vec_literal, "k": k})).fetchall()
        return [(r.id, float(r.sim)) for r in rows]

    async def _fetch_meta(self, ids: list[int], db: AsyncSession) -> dict[int, dict]:
        if not ids:
            return {}
        sql = text(
            "SELECT p.id, p.asin, p.title, p.raw_text, pt.tags "
            "FROM products p JOIN product_tags pt ON pt.product_id = p.id "
            "WHERE p.id = ANY(:ids)"
        )
        rows = (await db.execute(sql, {"ids": ids})).fetchall()
        return {r.id: {"asin": r.asin, "title": r.title, "raw_text": r.raw_text, "tags": r.tags} for r in rows}

    async def semantic_search(
        self, query: str, k: int, db: AsyncSession, stage: str = "rerank"
    ) -> SearchResponse:
        start = time.perf_counter()
        stage_lat: dict[str, float] = {}

        t = time.perf_counter()
        query_vector = embedding_service.embed(query)
        qv = "[" + ",".join(str(v) for v in query_vector) + "]"
        stage_lat["encode"] = round((time.perf_counter() - t) * 1000, 2)

        t = time.perf_counter()
        dense_hits = await self._dense_leg(qv, CANDIDATES, db)
        stage_lat["dense"] = round((time.perf_counter() - t) * 1000, 2)
        dense_ids = [pid for pid, _ in dense_hits]
        dense_sim = {pid: s for pid, s in dense_hits}
        dense_rank = {pid: i + 1 for i, pid in enumerate(dense_ids)}

        lexical_rank: dict[int, int] = {}
        rrf_scores: dict[int, float] = {}
        ce_scores: dict[int, float] = {}

        if stage == "dense":
            ordered = dense_ids[:k]
        else:
            t = time.perf_counter()
            lex = await lexical_search(query, CANDIDATES, db)
            stage_lat["bm25"] = round((time.perf_counter() - t) * 1000, 2)
            lexical_ids = [pid for pid, _ in lex]
            lexical_rank = {pid: i + 1 for i, pid in enumerate(lexical_ids)}

            t = time.perf_counter()
            fused = rrf_fuse([dense_ids, lexical_ids])
            rrf_scores = dict(fused)
            stage_lat["rrf"] = round((time.perf_counter() - t) * 1000, 2)
            fused_ids = [pid for pid, _ in fused]

            if stage == "rerank":
                shortlist = fused_ids[:FUSE_N]
                meta = await self._fetch_meta(shortlist, db)
                t = time.perf_counter()
                docs = [(pid, f"{meta[pid]['title']}. {meta[pid]['raw_text']}"[:2000])
                        for pid in shortlist if pid in meta]
                reranked = reranker.rerank(query, docs, top_k=k)
                ce_scores = dict(reranked)
                stage_lat["rerank"] = round((time.perf_counter() - t) * 1000, 2)
                ordered = [pid for pid, _ in reranked]
            else:
                ordered = fused_ids[:k]

        meta = await self._fetch_meta(ordered, db)
        results = []
        for rank, pid in enumerate(ordered, start=1):
            m = meta.get(pid)
            if not m:
                continue
            results.append(SearchResult(
                product_id=pid,
                asin=m["asin"],
                title=m["title"],
                tags=_tags_from(m["tags"]),
                similarity_score=round(
                    ce_scores.get(pid, rrf_scores.get(pid, dense_sim.get(pid, 0.0))), 4
                ),
                rank=rank,
                dense_rank=dense_rank.get(pid),
                lexical_rank=lexical_rank.get(pid),
                rrf_score=round(rrf_scores[pid], 6) if pid in rrf_scores else None,
                ce_score=round(ce_scores[pid], 4) if pid in ce_scores else None,
            ))

        latency_ms = (time.perf_counter() - start) * 1000
        return SearchResponse(
            query=query,
            stage=stage,
            results=results,
            latency_ms=round(latency_ms, 2),
            stage_latency_ms=stage_lat,
            total_results=len(results),
        )


search_service = SearchService()
