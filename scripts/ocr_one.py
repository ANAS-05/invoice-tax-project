"""Entry point for step 1: OCR a single invoice image or PDF.

Writes a single consolidated ``<stem>.result.json`` to the output dir.

Usage:
    uv run python scripts/ocr_one.py <path-to-image-or-pdf>
    uv run python scripts/ocr_one.py <path-to-image-or-pdf> --output-dir output/
    uv run python scripts/ocr_one.py <path-to-image-or-pdf> --min-confidence 0.3
    uv run python scripts/ocr_one.py <path-to-image-or-pdf> --gpu
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from invoice_ocr.config import INVOICE_CACHE_DIR, OCR_LANGS
from invoice_ocr.ocr.paddle_engine import PaddleOcrEngine
from invoice_ocr.pipeline.run_ocr import run_ocr
from invoice_ocr.utils.files import is_supported_image, resolve_under_root


def _project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run PaddleOCR on a single invoice image or PDF; writes a single result.json.",
    )
    parser.add_argument(
        "source",
        type=Path,
        help="Path to a PNG/JPEG/PDF invoice source (absolute or relative to project root).",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=INVOICE_CACHE_DIR,
        help="Directory to write the OCR cache (default: ./.invoice_cache, gitignored).",
    )
    parser.add_argument(
        "--lang",
        nargs="+",
        default=None,
        help=f"OCR languages (e.g. en). Defaults to {OCR_LANGS}.",
    )
    parser.add_argument(
        "--gpu",
        action="store_true",
        help="Enable GPU for EasyOCR (default: CPU).",
    )
    parser.add_argument(
        "--min-confidence",
        type=float,
        default=0.3,
        help="Drop paragraph detections below this confidence (0-1, default: 0.3).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    root = _project_root()
    source_path = resolve_under_root(args.source, root)

    if not source_path.exists():
        print(f"[error] source not found: {source_path}", file=sys.stderr)
        return 1
    if not is_supported_image(source_path):
        print(f"[error] unsupported source suffix: {source_path}", file=sys.stderr)
        return 1

    langs = args.lang if args.lang else OCR_LANGS
    engine = PaddleOcrEngine(lang=langs[0], gpu=args.gpu)

    print(f"[ocr] source:         {source_path}")
    print(f"[ocr] langs:          {langs}")
    print(f"[ocr] min-confidence: {args.min_confidence}")
    print(f"[ocr] cache:          {args.cache_dir}")

    outputs = run_ocr(
        source_path,
        args.cache_dir,
        engine,
        min_confidence=args.min_confidence,
    )

    print(f"[ocr] pages:           {outputs.pages}")
    print(f"[ocr] paragraphs kept: {outputs.paragraphs}")
    print(f"[ocr] wrote:           {outputs.cache_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
