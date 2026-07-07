"""Entry point for step 1: OCR a single invoice image.

Usage:
    uv run python scripts/ocr_one.py <path-to-image>
    uv run python scripts/ocr_one.py <path-to-image> --output-dir output/
    uv run python scripts/ocr_one.py <path-to-image> --min-confidence 0.3
    uv run python scripts/ocr_one.py <path-to-image> --gpu
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from invoice_ocr.config import OCR_LANGS, OUTPUT_DIR
from invoice_ocr.ocr.easyocr_engine import EasyOcrEngine
from invoice_ocr.pipeline.run_ocr import run_ocr_on_image
from invoice_ocr.utils.files import is_supported_image, resolve_under_root


def _project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run EasyOCR on a single invoice image and dump text + JSON.",
    )
    parser.add_argument(
        "image",
        type=Path,
        help="Path to a PNG/JPEG invoice image (absolute or relative to project root).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_DIR,
        help="Directory to write outputs (default: ./output).",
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
    image_path = resolve_under_root(args.image, root)

    if not image_path.exists():
        print(f"[error] image not found: {image_path}", file=sys.stderr)
        return 1
    if not is_supported_image(image_path):
        print(f"[error] unsupported image suffix: {image_path}", file=sys.stderr)
        return 1

    langs = args.lang if args.lang else OCR_LANGS
    engine = EasyOcrEngine(langs=langs, gpu=args.gpu)

    print(f"[ocr] image:          {image_path}")
    print(f"[ocr] langs:          {langs}")
    print(f"[ocr] min-confidence: {args.min_confidence}")
    print(f"[ocr] output:         {args.output_dir}")

    outputs = run_ocr_on_image(
        image_path,
        args.output_dir,
        engine,
        min_confidence=args.min_confidence,
    )

    print(f"[ocr] word detections: {outputs.detections}")
    print(f"[ocr] paragraphs kept: {outputs.paragraphs}")
    print(f"[ocr] wrote:           {outputs.text_path}")
    print(f"[ocr] wrote:           {outputs.paragraphs_json_path}")
    print(f"[ocr] wrote:           {outputs.json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
