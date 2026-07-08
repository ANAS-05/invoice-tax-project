"""Filesystem helpers for the invoice OCR pipeline."""

from __future__ import annotations

from pathlib import Path

from invoice_ocr.config import SUPPORTED_IMAGE_SUFFIXES


def resolve_under_root(path: Path, root: Path) -> Path:
    """Return ``path`` as absolute, resolving relative paths against ``root``."""
    if path.is_absolute():
        return path
    return (root / path).resolve()


def is_supported_image(path: Path) -> bool:
    return path.suffix.lower() in SUPPORTED_IMAGE_SUFFIXES


def is_pdf(path: Path) -> bool:
    return path.suffix.lower() == ".pdf"


def list_images(directory: Path) -> list[Path]:
    """Return supported images in ``directory``, sorted by name."""
    if not directory.is_dir():
        return []
    return sorted(
        p for p in directory.iterdir() if p.is_file() and is_supported_image(p)
    )


def ensure_dir(directory: Path) -> Path:
    """Create ``directory`` (and parents) if missing, then return it."""
    directory.mkdir(parents=True, exist_ok=True)
    return directory
