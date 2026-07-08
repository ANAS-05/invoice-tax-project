"""Project-wide configuration.

Centralizes paths and default settings so the rest of the code stays
parameterizable but the defaults Just Work for local dev.
"""

from __future__ import annotations

from pathlib import Path


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


PROJECT_ROOT: Path = _project_root()

DATA_DIR: Path = PROJECT_ROOT / "data" / "invoices"
OUTPUT_DIR: Path = PROJECT_ROOT / "output"
INVOICE_CACHE_DIR: Path = PROJECT_ROOT / ".invoice_cache"

OCR_LANGS: list[str] = ["en"]

SUPPORTED_IMAGE_SUFFIXES: tuple[str, ...] = (".png", ".jpg", ".jpeg", ".pdf")

PDF_DPI: int = 300
