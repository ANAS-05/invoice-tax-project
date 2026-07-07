"""Pipeline for step 2: turn OCR text into structured invoice fields."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from invoice_ocr.llm.base import LLMClient
from invoice_ocr.llm.schema import InvoiceFields
from invoice_ocr.utils.files import ensure_dir


@dataclass(frozen=True)
class StructuredOutputs:
    fields: InvoiceFields
    output_path: Path
    provider: str


def run_structured_extraction(
    text_path: Path,
    output_dir: Path,
    client: LLMClient,
) -> StructuredOutputs:
    text_path = Path(text_path)
    if not text_path.is_file():
        raise FileNotFoundError(f"text file not found: {text_path}")

    text = text_path.read_text(encoding="utf-8")
    fields = client.extract(text)

    output_dir = ensure_dir(Path(output_dir))
    output_path = output_dir / f"{text_path.stem}.structured.json"

    payload = {
        "source": str(text_path),
        "provider": client.name,
        "fields": fields.to_json_dict(),
    }
    output_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    return StructuredOutputs(
        fields=fields,
        output_path=output_path,
        provider=client.name,
    )
