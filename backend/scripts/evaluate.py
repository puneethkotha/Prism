"""
Backend measurement: per-stage search latency against the live database.

Phase-0 change: the old circular tag evaluation (`generate_human_labels`, which
graded the rule tagger against a slightly stricter version of its own rules) has
been REMOVED. Retrieval quality now lives in the eval/ harness (nDCG@10 / MRR@10
/ Recall over a pooled, graded, human-spot-checked qrels set). This script only
measures honest server latency and corpus stats.

Usage:
    python scripts/evaluate.py [--runs N]
"""

import sys
import json
import time
import logging
import argparse
import statistics
from pathlib import Path

import psycopg2
from sentence_transformers import SentenceTransformer

sys.path.insert(0, str(Path(__file__).parent.parent))
from app.config import settings

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

DATA_DIR = Path(__file__).parent.parent / "data"
LATENCY_FILE = DATA_DIR / "latency.json"

QUERIES = [
    "wireless bluetooth headphones noise cancelling",
    "gaming laptop rtx graphics",
    "smart home security camera wifi",
    "portable charger usb-c",
    "mechanical keyboard rgb",
    "4k monitor ultrawide",
    "fitness tracker heart rate",
    "usb-c hub multiport",
    "camera drone 4k",
    "smart speaker alexa",
]


def measure(conn, model, n_runs: int) -> list[float]:
    cur = conn.cursor()
    for q in QUERIES[:3]:  # warm-up
        vec = model.encode(q, normalize_embeddings=True)
        vs = "[" + ",".join(f"{v:.6f}" for v in vec.tolist()) + "]"
        cur.execute("SELECT p.id FROM product_tags pt JOIN products p ON p.id=pt.product_id "
                    "ORDER BY pt.embedding <=> %s::vector LIMIT 10", (vs,))
        cur.fetchall()

    lat = []
    i = 0
    while len(lat) < n_runs:
        q = QUERIES[i % len(QUERIES)]
        i += 1
        start = time.perf_counter()
        vec = model.encode(q, normalize_embeddings=True)
        vs = "[" + ",".join(f"{v:.6f}" for v in vec.tolist()) + "]"
        cur.execute("SELECT p.id, 1-(pt.embedding <=> %s::vector) sim FROM product_tags pt "
                    "JOIN products p ON p.id=pt.product_id ORDER BY pt.embedding <=> %s::vector LIMIT 10",
                    (vs, vs))
        cur.fetchall()
        lat.append((time.perf_counter() - start) * 1000)
    cur.close()
    return lat


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=100)
    args = parser.parse_args()
    DATA_DIR.mkdir(exist_ok=True)

    conn = psycopg2.connect(settings.psycopg2_dsn)
    total = _scalar(conn, "SELECT COUNT(*) FROM products")
    tagged = _scalar(conn, "SELECT COUNT(*) FROM product_tags WHERE embedding IS NOT NULL")
    log.info(f"corpus: {total} products, {tagged} embedded")

    model = SentenceTransformer(settings.embedding_model)
    lat = measure(conn, model, args.runs)
    conn.close()

    s = sorted(lat)
    n = len(s)
    out = {
        "total_products": total,
        "tagged_products": tagged,
        "dense_search": {
            "avg_ms": round(statistics.mean(lat), 2),
            "p50_ms": round(s[int(n * 0.50)], 2),
            "p95_ms": round(s[int(n * 0.95)], 2),
            "p99_ms": round(s[int(n * 0.99)], 2),
            "runs": n,
        },
        "note": "End-to-end dense search latency (encode + pgvector kNN). "
                "Retrieval quality is in eval/results/ (nDCG@10 / MRR@10 / Recall).",
    }
    LATENCY_FILE.write_text(json.dumps(out, indent=2))
    log.info(f"dense search p50={out['dense_search']['p50_ms']}ms p95={out['dense_search']['p95_ms']}ms")
    log.info(f"wrote {LATENCY_FILE}")


def _scalar(conn, sql):
    cur = conn.cursor()
    cur.execute(sql)
    v = cur.fetchone()[0]
    cur.close()
    return v


if __name__ == "__main__":
    main()
