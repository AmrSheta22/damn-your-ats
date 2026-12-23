"""Vercel serverless entrypoint for Damn Your ATS (FastAPI)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

# Vercel serverless filesystem is read-only outside /tmp
os.environ.setdefault("VERCEL", "1")
os.environ.setdefault("NLTK_DATA", "/tmp/nltk_data")
Path("/tmp/nltk_data").mkdir(parents=True, exist_ok=True)

from furats.api.app import app  # noqa: E402,F401
