"""
Pytest fixtures for the Prism backend.

Tests target a live PostgreSQL (pgvector) instance. To run anywhere -- locally
against the full corpus or in CI against an empty database -- the session
fixture seeds a small synthetic corpus (products + rule tags + embeddings + FTS
index) if the database has fewer than SEED_MIN products. If the real corpus is
already loaded, nothing is seeded.
"""

import os
import sys
import json
from pathlib import Path

os.environ.setdefault("PRISM_TEST", "1")  # must be set before importing the app

import pytest
import pytest_asyncio
import psycopg2
from httpx import AsyncClient, ASGITransport

sys.path.insert(0, str(Path(__file__).parent.parent))
from app.main import app
from app.config import settings
from app.services.embedding import embedding_service
from scripts.tag_from_text import tag_product

SEED_MIN = 50

_SYNTHETIC = [
    "Acme Wireless Bluetooth Headphones Over-Ear Active Noise Cancelling 40 Hour Battery",
    "Nimbus True Wireless Earbuds Bluetooth 5.3 IPX7 Waterproof Noise Cancelling Mic",
    "Vertex Gaming Laptop 16 inch RTX 4070 Core i9 32GB RAM 1TB SSD 240Hz",
    "Orbit Smart Home Security Camera Indoor WiFi 2K Night Vision Motion Detection",
    "Volt 20000mAh Portable Charger Power Bank USB-C PD 65W Fast Charging",
    "Clack Mechanical Keyboard RGB Backlit Hot-Swappable Red Switches Gaming",
    "Wide 34 inch Ultrawide Curved Monitor 4K 144Hz IPS HDR Gaming Display",
    "Pulse Fitness Tracker Heart Rate GPS Sleep Monitor Waterproof Smartwatch",
    "Portal USB-C Hub 8-in-1 Multiport Adapter 4K HDMI Ethernet SD 100W PD",
    "SkyView Camera Drone 4K Gimbal Stabilization GPS 46 Min Flight Quadcopter",
    "Echoes Smart Speaker Voice Assistant Alexa WiFi Multi-Room Audio",
    "Riser Motorized Standing Desk Electric Height Adjustable Dual Motor Memory",
    "ClearCast 1080p Streaming Webcam Autofocus Dual Microphone 60fps",
    "Rocket Portable External SSD 2TB USB-C NVMe 1050MB/s Fast Transfer",
    "Talon Gaming Mouse 26000 DPI Wireless RGB Programmable 8 Buttons Optical",
    "Nova VR Headset Virtual Reality 4K Per Eye Standalone Immersive Gaming",
    "ThermoWise Smart Thermostat WiFi Energy Saving Programmable Alexa Google",
    "SweepBot Robot Vacuum LiDAR Mapping Self-Emptying App Control Smart Navigation",
    "BrewMaster Programmable Coffee Maker 12 Cup Timer Carafe Auto Shutoff",
    "PureAir HEPA Air Purifier True HEPA Large Room Allergen Smart Sensor",
    "Titan Graphics Card RTX 4060 8GB GDDR6 Ray Tracing 1440p Gaming GPU",
    "FluxRAM DDR5 32GB 6000MHz RGB Dual Channel Gaming Memory Kit",
    "FrostFlow AIO Liquid CPU Cooler 360mm Radiator RGB Pump Quiet",
    "Blaze NVMe M.2 SSD 2TB PCIe Gen4 7000MB/s Internal Solid State Drive",
    "VaultBox NAS Network Attached Storage 4 Bay RAID Home Media Plex Backup",
    "MeshNet Whole Home WiFi 6 Mesh Router System Tri-Band 6000 sq ft Coverage",
    "GuardStrip Surge Protector Power Strip 12 Outlets 4 USB Ports 4000 Joules",
    "DualArm Monitor Mount Ergonomic Gas Spring Dual Desk VESA Adjustable",
    "StudioMic Condenser Microphone USB Cardioid Podcast Recording Studio",
    "AudioPro Studio Headphones Open Back Monitoring Mixing Professional Flat",
]


def _seed():
    conn = psycopg2.connect(settings.psycopg2_dsn)
    cur = conn.cursor()
    cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
    cur.execute("""CREATE TABLE IF NOT EXISTS products (id SERIAL PRIMARY KEY, asin VARCHAR(20) UNIQUE NOT NULL,
                   title TEXT NOT NULL, description TEXT, raw_text TEXT NOT NULL, created_at TIMESTAMP DEFAULT NOW())""")
    cur.execute("""CREATE TABLE IF NOT EXISTS product_tags (id SERIAL PRIMARY KEY,
                   product_id INTEGER REFERENCES products(id) ON DELETE CASCADE, tags JSONB NOT NULL,
                   embedding vector(384), created_at TIMESTAMP DEFAULT NOW())""")
    conn.commit()

    cur.execute("SELECT COUNT(*) FROM products")
    if cur.fetchone()[0] >= SEED_MIN:
        cur.close(); conn.close(); return

    # duplicate the templates to comfortably exceed SEED_MIN with distinct asins
    rows = []
    i = 0
    while len(rows) < SEED_MIN + 20:
        base = _SYNTHETIC[i % len(_SYNTHETIC)]
        variant = base if i < len(_SYNTHETIC) else f"{base} (Model {i})"
        rows.append((f"SYN{i:05d}", variant[:200], variant[:400]))
        i += 1

    ids = []
    for asin, title, raw in rows:
        cur.execute("INSERT INTO products (asin,title,description,raw_text) VALUES (%s,%s,%s,%s) "
                    "ON CONFLICT (asin) DO NOTHING RETURNING id", (asin, title, None, raw))
        r = cur.fetchone()
        if r:
            ids.append((r[0], title, raw))
    conn.commit()

    texts = [f"{t}. {rt}" for _, t, rt in ids]
    vecs = embedding_service.embed_batch(texts) if hasattr(embedding_service, "embed_batch") else [embedding_service.embed(x) for x in texts]
    for (pid, title, raw), vec in zip(ids, vecs):
        tags = tag_product(title, raw)
        vs = "[" + ",".join(f"{v:.6f}" for v in vec) + "]"
        cur.execute("INSERT INTO product_tags (product_id, tags, embedding) VALUES (%s,%s,%s::vector)",
                    (pid, json.dumps(tags), vs))
    conn.commit()
    cur.execute("CREATE INDEX IF NOT EXISTS products_fts_idx ON products USING gin "
                "(to_tsvector('english', coalesce(title,'') || ' ' || coalesce(raw_text,'')))")
    conn.commit()
    cur.close(); conn.close()


@pytest.fixture(scope="session", autouse=True)
def seed_db():
    _seed()


@pytest_asyncio.fixture
async def client():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        yield ac
