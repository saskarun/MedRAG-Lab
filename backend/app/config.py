import os
from pathlib import Path
from dotenv import load_dotenv
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")
SAMPLE_DIR = ROOT / "backend" / "data" / "sample"
BENCHMARK_PATH = ROOT / "backend" / "data" / "benchmark.json"

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "").strip()
OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "anthropic/claude-sonnet-4.5")
EMBED_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
RERANK_MODEL = os.getenv("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")


# Optional pricing (USD per 1M tokens) so cost KPIs can be shown; leave 0 to hide cost
PRICE_IN_PER_M = float(os.getenv("PRICE_IN_PER_M", "0"))
PRICE_OUT_PER_M = float(os.getenv("PRICE_OUT_PER_M", "0"))
SLO_MS = (5000, 10000)   # latency SLO thresholds reported in benchmarks

# Security / limits
APP_API_KEY = os.getenv("APP_API_KEY", "").strip()          # if set: required (X-API-Key) on write endpoints from any host
CORS_ORIGINS = [o.strip() for o in os.getenv("CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",") if o.strip()]
MAX_UPLOAD_MB = float(os.getenv("MAX_UPLOAD_MB", "10"))
MAX_UPLOAD_FILES = int(os.getenv("MAX_UPLOAD_FILES", "20"))
ALLOWED_EXT = {".pdf", ".docx", ".txt"}
# Teaching switch: lets the Workflow tab bypass the Guardrail stage. Never enable on a shared deployment.
ALLOW_GUARDRAIL_BYPASS = os.getenv("ALLOW_GUARDRAIL_BYPASS", "0") == "1"


class Hyper(BaseModel):
    """The 4 tunable hyperparameters exposed in Tab 4."""
    chunk_size: int = Field(500, ge=100, le=2000)     # words per chunk (applied at ingestion)
    top_k: int = Field(5, ge=1, le=20)
    rrf_k: int = Field(60, ge=1, le=200)              # RRF constant (hybrid)
    hop_depth: int = Field(2, ge=1, le=3)             # graph traversal depth
    dense_weight: float = Field(1.0, ge=0.0, le=3.0)  # dense-vs-BM25 weight in RRF (BM25 fixed at 1.0)
