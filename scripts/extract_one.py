"""Entry point for step 2: extract structured fields from OCR text.

Usage:
    uv run python scripts/extract_one.py output/invoice1.txt
    uv run python scripts/extract_one.py output/invoice1.txt --provider mock
    uv run python scripts/extract_one.py output/invoice1.txt --output-dir output/

The input may be the .txt (preferred) or the .json from step 1; for .json
inputs, the paragraph text is reconstructed from the JSON.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from invoice_ocr.config import OUTPUT_DIR
from invoice_ocr.llm.base import LLMClient
from invoice_ocr.llm.mock import MockLLMClient
from invoice_ocr.pipeline.run_structured import run_structured_extraction
from invoice_ocr.utils.files import resolve_under_root


def _project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _load_text(path: Path) -> str:
    if path.suffix.lower() == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        # Prefer paragraph-merged text; fall back to per-word detections.
        if "paragraphs" in data and data["paragraphs"]:
            return "\n".join(p["text"] for p in data["paragraphs"])
        if "detections" in data:
            return "\n".join(d["text"] for d in data["detections"])
        return ""
    return path.read_text(encoding="utf-8")


def _make_client(provider: str, model: str | None, api_key: str | None) -> LLMClient:
    provider = provider.lower()
    if provider == "mock":
        return MockLLMClient()
    if provider == "gemini":
        from invoice_ocr.llm.gemini import GeminiClient

        if model and api_key:
            return GeminiClient(api_key=api_key, model=model)
        if model:
            return GeminiClient(model=model)
        if api_key:
            return GeminiClient(api_key=api_key)
        return GeminiClient()
    raise SystemExit(
        f"[error] unknown provider: {provider!r}. "
        f"Available: mock, gemini."
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract structured invoice fields from OCR text via an LLM.",
    )
    parser.add_argument(
        "input",
        type=Path,
        help="Path to OCR text (.txt) or JSON (.json) from step 1.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_DIR,
        help="Directory to write <stem>.structured.json (default: ./output).",
    )
    parser.add_argument(
        "--provider",
        default="mock",
        choices=["mock", "gemini"],
        help="LLM provider to use (default: mock).",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Override the LLM model (e.g. 'gemini-2.5-flash'). Provider-specific.",
    )
    parser.add_argument(
        "--api-key",
        default=None,
        help="Override the API key (otherwise reads GEMINI_API_KEY/GOOGLE_API_KEY or .env).",
    )
    parser.add_argument(
        "--input-as-text",
        action="store_true",
        help="Treat the input file as raw text even if it ends in .json.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    root = _project_root()
    input_path = resolve_under_root(args.input, root)
    if not input_path.exists():
        print(f"[error] input not found: {input_path}", file=sys.stderr)
        return 1

    text = _load_text(input_path) if not args.input_as_text else input_path.read_text(encoding="utf-8")
    if not text.strip():
        print(f"[error] input is empty: {input_path}", file=sys.stderr)
        return 1

    # Write into a sibling .txt so the structured pipeline sees a flat file.
    # We pick a stem derived from the input so the output is predictable.
    scratch_dir = args.output_dir / "_input_cache"
    scratch_dir.mkdir(parents=True, exist_ok=True)
    scratch_text_path = scratch_dir / f"{input_path.stem}.txt"
    scratch_text_path.write_text(text, encoding="utf-8")

    client = _make_client(args.provider, args.model, args.api_key)
    print(f"[llm] input:   {input_path}")
    print(f"[llm] provider: {client.name}")
    print(f"[llm] output:  {args.output_dir}")

    out = run_structured_extraction(scratch_text_path, args.output_dir, client)
    print(f"[llm] wrote:   {out.output_path}")
    print(f"[llm] fields:")
    for k, v in out.fields.to_json_dict().items():
        print(f"           {k}: {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
