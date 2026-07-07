"""Gemini LLM client.

Uses the official ``google-genai`` SDK and Gemini's native structured output
(``response_schema``) to force the model to return a JSON object that
matches :class:`InvoiceFields`. This avoids manual JSON parsing/regex
post-processing on the response.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import ValidationError

from invoice_ocr.llm.base import LLMClient
from invoice_ocr.llm.schema import InvoiceFields


DEFAULT_MODEL: str = "gemini-2.5-flash"


_PROMPT_TEMPLATE = """You are extracting header-level fields from a NOISY OCR \
dump of a printed invoice. OCR character substitutions are common. Your job \
is NOT to echo the OCR — it is to RECOVER the intended value by reasoning \
over context.

OCR noise patterns you must correct:
  - 0 (digit) is often read as O (letter), and vice versa
  - 1 (digit) is often read as I (letter) or l (lowercase L)
  - 5 (digit) is often read as S (letter), and vice versa
  - 8 (digit) is often read as B (letter), and vice versa
  - Stray spaces, commas, or periods are inserted inside tokens
  - Letters may be in the wrong case

Fields to extract:
  1. tax_total: SUM of all taxes (CGST + SGST + IGST combined) as a \
single numeric string, e.g. '546.90'. If only individual lines present, \
ADD them up.
  2. grand_total: final NET / GRAND / TOTAL amount payable. Numeric \
only, e.g. '11483.00'. Ignore trailing 'Only' words.
  3. invoice_number: invoice / bill number. Look for 'Invoice No', \
'Inv No', 'Bill No', 'Inv.', 'Invoice #'. Strip stray spaces/punctuation. \
Example: 'INV/2026/0001', 'NAK-4523'. Prefer the one near 'Invoice No' \
(not 'Ack No' or 'IRN No').
  4. invoice_date: invoice date in DD-MM-YYYY format, e.g. '04-07-2026'. \
Look for labels 'Date', 'Invoice Date', 'Dated', 'Inv. Date'. Apply the \
OCR noise corrections if needed (e.g. 'O4-07-2026' -> '04-07-2026').
  5. gst_number: SELLER's 15-character GSTIN. Structure: 2 digits + 5 \
letters + 4 digits + 1 letter + 1 digit + 'Z' + 1 alphanumeric. Example: \
'36AAHFN9185K1Z5'. Apply noise corrections. Return your best repair.
  6. gst_rate: GST rate as a percentage number, e.g. '12' (meaning 12%). \
If both CGST and SGST rates are listed separately, return the combined \
rate (e.g. CGST 6% + SGST 6% -> '12'). May also appear as 'IGST %' for \
interstate invoices. Apply OCR noise corrections.
  7. total_qty: total quantity across all line items as a numeric \
string, e.g. '12.00'. Look for 'Total Qty', 'TOTAL QTY', 'Grand Qty', or \
'Qty Total'.
  8. supplier_name: SELLER's company name as printed on the invoice, \
e.g. 'NAKSHATRA CLOTHING'. Look in the top section of the invoice, \
usually the first or second prominent text block. The supplier is the \
party that SOLD the goods (not 'Bill To' or 'Ship To').

If a field truly cannot be recovered (no candidate text exists at all), \
return null. Otherwise, prefer a best-effort repair over null.

OCR TEXT:
\"\"\"
{text}
\"\"\"
"""


def _normalize_gstin(value: str | None) -> str | None:
    """Best-effort cleanup of OCR-tainted GSTIN strings."""
    if value is None:
        return None
    cleaned = "".join(ch for ch in value.upper() if ch.isalnum())
    if len(cleaned) < 15:
        return cleaned or None
    if len(cleaned) > 15:
        cleaned = cleaned[:15]
    # Structural fix: 14th char must be 'Z'.
    chars = list(cleaned)
    if chars[13] != "Z":
        chars[13] = "Z"
    return "".join(chars)


class GeminiClient:
    """Gemini-backed :class:`LLMClient`.

    Key resolution order:
        1. ``api_key=`` argument
        2. ``GEMINI_API_KEY`` / ``GOOGLE_API_KEY`` in ``os.environ``
        3. ``GEMINI_API_KEY`` in a local ``.env`` file
    """

    name: str = "gemini"

    def __init__(
        self,
        api_key: str | None = None,
        model: str = DEFAULT_MODEL,
        temperature: float = 0.0,
        env_file: Path | None = None,
    ) -> None:
        if env_file is None:
            env_file = Path(__file__).resolve().parents[3] / ".env"
        # Load .env without overriding already-exported env vars.
        load_dotenv(env_file, override=False)

        self._api_key = (
            api_key
            or os.environ.get("GEMINI_API_KEY")
            or os.environ.get("GOOGLE_API_KEY")
        )
        if not self._api_key:
            raise RuntimeError(
                "Gemini API key not set. Pass api_key=, set GEMINI_API_KEY "
                "(or GOOGLE_API_KEY) in the environment, or add it to .env."
            )
        self._client = genai.Client(api_key=self._api_key)
        self._model = model
        self._temperature = temperature

    def extract(self, text: str) -> InvoiceFields:
        prompt = _PROMPT_TEMPLATE.format(text=text)

        response = self._client.models.generate_content(
            model=self._model,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=self._temperature,
                response_mime_type="application/json",
                response_schema=InvoiceFields,
            ),
        )

        raw: str | None = response.text
        if not raw:
            raise RuntimeError("Gemini returned an empty response")

        try:
            fields = InvoiceFields.model_validate_json(raw)
        except ValidationError as exc:
            raise RuntimeError(
                f"Gemini response failed InvoiceFields validation: {exc}\nResponse:\n{raw}"
            ) from exc

        # Post-validate: enforce GSTIN structure even if the model slips up.
        if fields.gst_number is not None:
            fields.gst_number = _normalize_gstin(fields.gst_number)
        return fields



