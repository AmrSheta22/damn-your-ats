"""Vercel serverless entrypoint for Damn Your ATS (FastAPI)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

# Vercel serverless filesystem is read-only outside /tmp; NLTK rejects group/world-writable dirs
os.environ.setdefault("VERCEL", "1")
os.environ.setdefault("NLTK_DATA", "/tmp/nltk_data")
_nltk_dir = Path("/tmp/nltk_data")
_nltk_dir.mkdir(parents=True, exist_ok=True)
try:
    os.chmod(str(_nltk_dir), 0o700)
except Exception:
    pass

from furats.api.app import app  # noqa: E402,F401
