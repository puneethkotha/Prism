"""
Load Amazon Electronics product records (Amazon Reviews 2023, metadata split)
into PostgreSQL.

Corpus size is configurable via --limit (default 25000) so the same pipeline
runs at portfolio scale locally and at full scale on a bigger host. The reader
prefers the locally cached Arrow shards and streams them batch-by-batch so it
stays memory-safe on a loaded machine; if no cache is present it falls back to
`datasets` streaming from the Hub.

Usage:
    python scripts/load_dataset.py [--limit N] [--batch-size N]
"""

import os
import sys
import glob
import logging
import argparse
from pathlib import Path

import psycopg2

sys.path.insert(0, str(Path(__file__).parent.parent))
from app.config import settings

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

DEFAULT_TARGET = 25_000
CATEGORY = "Electronics"


def build_raw_text(item: dict) -> str:
    parts = []
    if item.get("title"):
        parts.append(item["title"])
    desc = item.get("description") or []
    if isinstance(desc, list):
        parts.extend(desc)
    elif isinstance(desc, str):
        parts.append(desc)
    features = item.get("features") or []
    if isinstance(features, list):
        parts.extend(features)
    cats = item.get("categories") or []
    if isinstance(cats, list):
        parts.extend(cats)
    return " ".join(str(p) for p in parts if p).strip()


def find_cached_shards() -> list[str]:
    home = os.path.expanduser("~")
    pattern = os.path.join(
        home, ".cache", "huggingface", "datasets",
        "McAuley-Lab*amazon-reviews-2023", f"raw_meta_{CATEGORY}", "*", "*", "*.arrow",
    )
    shards = sorted(glob.glob(pattern))
    return shards


def iter_records_from_cache(shards: list[str], batch_size: int):
    """Yield product dicts from cached Arrow shards, one record batch at a time."""
    import pyarrow as pa

    for shard in shards:
        with pa.memory_map(shard, "r") as src:
            try:
                reader = pa.ipc.open_file(src)
                n_batches = reader.num_record_batches
                get = reader.get_batch
                batches = (get(i) for i in range(n_batches))
            except pa.lib.ArrowInvalid:
                src.seek(0)
                reader = pa.ipc.open_stream(src)
                batches = reader  # iterable of batches
            for batch in batches:
                for row in batch.to_pylist():
                    yield row


def iter_records_from_hub(batch_size: int):
    from datasets import load_dataset

    ds = load_dataset(
        "McAuley-Lab/Amazon-Reviews-2023",
        f"raw_meta_{CATEGORY}",
        split="full",
        streaming=True,
        trust_remote_code=True,
    )
    for row in ds:
        yield row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=int(os.getenv("PRISM_CORPUS_SIZE", DEFAULT_TARGET)))
    parser.add_argument("--batch-size", type=int, default=1000)
    args = parser.parse_args()
    target = args.limit

    log.info("Connecting to PostgreSQL...")
    conn = psycopg2.connect(settings.psycopg2_dsn)
    cur = conn.cursor()

    cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
    cur.execute("""
        CREATE TABLE IF NOT EXISTS products (
            id SERIAL PRIMARY KEY,
            asin VARCHAR(20) UNIQUE NOT NULL,
            title TEXT NOT NULL,
            description TEXT,
            raw_text TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT NOW()
        )
    """)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS product_tags (
            id SERIAL PRIMARY KEY,
            product_id INTEGER REFERENCES products(id) ON DELETE CASCADE,
            tags JSONB NOT NULL,
            embedding vector(384),
            created_at TIMESTAMP DEFAULT NOW()
        )
    """)
    conn.commit()
    log.info("Schema ready.")

    cur.execute("SELECT COUNT(*) FROM products")
    existing = cur.fetchone()[0]
    if existing >= target:
        log.info(f"Already have {existing} products (>= {target}). Skipping load.")
        cur.close(); conn.close(); return

    shards = find_cached_shards()
    if shards:
        log.info(f"Reading from {len(shards)} cached Arrow shard(s).")
        records = iter_records_from_cache(shards, args.batch_size)
    else:
        log.info("No cache found; streaming from the Hub.")
        records = iter_records_from_hub(args.batch_size)

    inserted = existing
    batch = []
    seen_asins = set()
    for item in records:
        if inserted >= target:
            break
        asin = item.get("parent_asin") or item.get("asin") or ""
        title = item.get("title") or ""
        if not asin or asin in seen_asins or not title or len(title) < 5:
            continue
        raw_text = build_raw_text(item)
        if len(raw_text) < 20:
            continue
        seen_asins.add(asin)

        desc_raw = item.get("description") or []
        if isinstance(desc_raw, list):
            description = " ".join(str(d) for d in desc_raw if d)
        else:
            description = str(desc_raw) if desc_raw else None

        batch.append((asin, title[:500], description[:2000] if description else None, raw_text[:5000]))
        if len(batch) >= args.batch_size:
            cur.executemany(
                "INSERT INTO products (asin, title, description, raw_text) "
                "VALUES (%s, %s, %s, %s) ON CONFLICT (asin) DO NOTHING",
                batch,
            )
            conn.commit()
            cur.execute("SELECT COUNT(*) FROM products")
            inserted = cur.fetchone()[0]
            batch = []
            log.info(f"Inserted so far: {inserted}")

    if batch:
        cur.executemany(
            "INSERT INTO products (asin, title, description, raw_text) "
            "VALUES (%s, %s, %s, %s) ON CONFLICT (asin) DO NOTHING",
            batch,
        )
        conn.commit()

    cur.execute("SELECT COUNT(*) FROM products")
    final = cur.fetchone()[0]
    log.info(f"Load complete. Total products in DB: {final}")
    cur.close(); conn.close()


if __name__ == "__main__":
    main()
