import json
from pathlib import Path
from fastapi import APIRouter, Depends
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession
from app.database import get_db
from app.schemas import EvaluationMetrics, HealthResponse

router = APIRouter(tags=["metrics"])

# The IR ladder is produced by the repo-root eval/ harness.
SUMMARY_FILE = Path(__file__).parent.parent.parent.parent / "eval" / "results" / "summary.json"


@router.get("/metrics", response_model=EvaluationMetrics)
async def get_metrics(db: AsyncSession = Depends(get_db)):
    total = (await db.execute(text("SELECT COUNT(*) FROM products"))).scalar_one()
    tagged = (await db.execute(
        text("SELECT COUNT(*) FROM product_tags WHERE embedding IS NOT NULL")
    )).scalar_one()

    ladder = None
    n_eval = None
    if SUMMARY_FILE.exists():
        summary = json.loads(SUMMARY_FILE.read_text())
        ladder = summary.get("ladder")
        n_eval = summary.get("n_queries_evaluated")

    return EvaluationMetrics(
        total_products=total,
        tagged_products=tagged,
        ir_ladder=ladder,
        n_queries_evaluated=n_eval,
        note=(
            "Retrieval quality is the per-stage IR ladder from eval/ (nDCG@10 / "
            "MRR@10 / Recall over a pooled, graded, spot-checked qrels set). Run "
            "eval/run_all.py to (re)generate. Tag precision/recall is no longer a "
            "quality headline (it was circular); tags are a preprocessing detail."
        ),
    )


@router.get("/health", response_model=HealthResponse)
async def health_check(db: AsyncSession = Depends(get_db)):
    try:
        result = await db.execute(text("SELECT COUNT(*) FROM products"))
        total = result.scalar_one()
        tagged = await db.execute(text("SELECT COUNT(DISTINCT product_id) FROM product_tags"))
        tagged_count = tagged.scalar_one()
        db_status = "healthy"
    except Exception as exc:
        return HealthResponse(status="degraded", database=str(exc), total_products=0, tagged_products=0)

    return HealthResponse(
        status="ok",
        database=db_status,
        total_products=total,
        tagged_products=tagged_count,
    )
