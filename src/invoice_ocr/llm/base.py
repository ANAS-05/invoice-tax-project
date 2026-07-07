"""LLM client interface.

Defines a small Protocol so we can swap providers (OpenAI / Anthropic /
Ollama / mock) without touching the rest of the pipeline.
"""

from __future__ import annotations

from typing import Protocol

from invoice_ocr.llm.schema import InvoiceFields


class LLMClient(Protocol):
    """Anything that can turn raw OCR text into :class:`InvoiceFields`."""

    name: str

    def extract(self, text: str) -> InvoiceFields: ...
