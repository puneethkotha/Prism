from fastapi import APIRouter, Depends, Query, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession
from app.database import get_db
from app.schemas import SearchResponse
from app.services.search import search_service
from app.services.lexical import ensure_fts
from app.config import settings

router = APIRouter(prefix="/search", tags=["search"])

_VALID_STAGES = {"dense", "hybrid", "rerank"}


@router.get("", response_model=SearchResponse)
async def semantic_search(
    q: str = Query(..., min_length=2, max_length=500, description="Search query"),
    k: int = Query(default=settings.search_top_k_default, ge=1, le=50),
    stage: str = Query(default="rerank", description="dense | hybrid | rerank"),
    db: AsyncSession = Depends(get_db),
):
    if stage not in _VALID_STAGES:
        raise HTTPException(status_code=422, detail=f"stage must be one of {sorted(_VALID_STAGES)}")
    try:
        if stage != "dense":
            await ensure_fts(db)
        return await search_service.semantic_search(query=q, k=k, db=db, stage=stage)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Search failed: {exc}")
