"""Entry point for step 2: extract structured fields from an OCR cache.

Reads ``.invoice_cache/<stem>.ocr.json`` (written by step 1), runs the
LLM, and writes a clean ``output/<stem>.json`` containing ONLY the 11
fields from the project spec (``output.txt``).

Usage:
    uv run python scripts/extract_one.py Medwise
    uv run python scripts/extract_one.py Medwise --provider gemini
    uv run python scripts/extract_one.py Medwise --provider mock
    uv run python scripts/extract_one.py Medwise --cache-dir .invoice_cache --output-dir output
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from invoice_ocr.config import INVOICE_CACHE_DIR, OUTPUT_DIR
from invoice_ocr.llm.base import LLMClient
from invoice_ocr.llm.mock import MockLLMClient
from invoice_ocr.utils.files import ensure_dir, resolve_under_root


def _project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _load_prompt_text(cache_path: Path) -> str:
    """Build LLM prompt text from an OCR cache's per-page text arrays."""
    data = json.loads(cache_path.read_text(encoding="utf-8"))
    pages = data.get("pages", [])
    if not pages:
        return ""
    chunks: list[str] = []
    for page in pages:
        page_num = page.get("page_number")
        if len(pages) > 1 and page_num is not None:
            chunks.append(f"--- Page {page_num} ---")
        chunks.extend(page.get("text", []))
    return "\n".join(chunks)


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
        description="Extract the 11 structured invoice fields from an OCR cache via an LLM.",
    )
    parser.add_argument(
        "stem",
        type=str,
        help="Source stem (e.g. 'Medwise'). Reads <cache_dir>/<stem>.ocr.json.",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=INVOICE_CACHE_DIR,
        help="Directory containing the OCR cache (default: ./.invoice_cache).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_DIR,
        help="Directory to write the final <stem>.json (default: ./output).",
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
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    root = _project_root()
    cache_dir = resolve_under_root(args.cache_dir, root)
    output_dir = resolve_under_root(args.output_dir, root)
    cache_path = cache_dir / f"{args.stem}.ocr.json"

    if not cache_path.exists():
        print(f"[error] OCR cache not found: {cache_path}", file=sys.stderr)
        print(f"        Run: uv run python scripts/ocr_one.py <source.pdf>", file=sys.stderr)
        return 1

    text = _load_prompt_text(cache_path)
    if not text.strip():
        print(f"[error] OCR cache is empty: {cache_path}", file=sys.stderr)
        return 1

    client = _make_client(args.provider, args.model, args.api_key)
    print(f"[llm] cache:    {cache_path}")
    print(f"[llm] provider: {client.name}")

    fields = client.extract(text)

    ensure_dir(output_dir)
    out_path = output_dir / f"{args.stem}.json"
    out_path.write_text(
        json.dumps(fields.to_json_dict(), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"[llm] wrote:    {out_path}")
    print(f"[llm] fields:")
    for k, v in fields.to_json_dict().items():
        print(f"           {k}: {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
