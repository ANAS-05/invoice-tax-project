"""Mock LLM client: regex-based extraction. No external API required.

Useful for local development, CI, and verifying the pipeline end-to-end
before wiring up a real provider. The heuristics are deliberately
conservative and are tuned to the patterns that EasyOCR produces after
the paragraph-mode cleanup.
"""

from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation

from invoice_ocr.llm.base import LLMClient
from invoice_ocr.llm.schema import InvoiceFields


# A 15-char GSTIN with light OCR-noise tolerance: 0/O, 1/I, 5/S, 8/B swaps
# are common. The pattern matches the structural shape, not exact chars.
_GSTIN_RE = re.compile(
    r"\b(\d{2}[\dA-Z]{5}\d{4}[A-Z]\d[Z][A-Z\d])\b",
    flags=re.IGNORECASE,
)

# Invoice number: any token after an "invoice" / "inv" / "bill no" label
_INVOICE_LABEL_RE = re.compile(
    r"(?:invoice|inv|bill|inv\.|invoice\s*no\.?)\s*[:\-]?\s*([A-Z0-9][A-Z0-9\-_/]{2,})",
    flags=re.IGNORECASE,
)

# Grand total: prefer "NET AMOUNT" / "GRAND TOTAL" / "TOTAL AMOUNT" / "AMOUNT"
_GRAND_TOTAL_RE = re.compile(
    r"(?:net\s+amount|grand\s+total|total\s+amount|invoice\s+amount)"
    r"\s*[:\-]?\s*"
    r"([0-9][0-9,]*(?:\.\d{1,2})?)",
    flags=re.IGNORECASE,
)

# Tax total: sum of CGST + SGST (or "IGST AMT") amounts when present
_CGST_RE = re.compile(r"CGST\s*(?:AMOUNT|AMT)?\s*[:\-]?\s*([0-9][0-9,]*(?:\.\d{1,2})?)", re.IGNORECASE)
_SGST_RE = re.compile(r"SGST\s*(?:AMOUNT|AMT)?\s*[:\-]?\s*([0-9][0-9,]*(?:\.\d{1,2})?)", re.IGNORECASE)
_IGST_RE = re.compile(r"IGST\s*(?:AMOUNT|AMT)?\s*[:\-]?\s*([0-9][0-9,]*(?:\.\d{1,2})?)", re.IGNORECASE)
_TAX_TOTAL_RE = re.compile(
    r"(?:total\s+tax|tax\s+total|tax\s+amount)\s*[:\-]?\s*"
    r"([0-9][0-9,]*(?:\.\d{1,2})?)",
    flags=re.IGNORECASE,
)


def _to_number(s: str) -> Decimal | None:
    try:
        return Decimal(s.replace(",", ""))
    except (InvalidOperation, ValueError):
        return None


class MockLLMClient:
    """Regex-based extractor. No API, no network."""

    name: str = "mock"

    def extract(self, text: str) -> InvoiceFields:
        # 1. GSTIN: pick the first 15-char match.
        gst = None
        m = _GSTIN_RE.search(text)
        if m:
            gst = m.group(1).upper()

        # 2. Invoice number: first hit near a label.
        invoice_no = None
        m = _INVOICE_LABEL_RE.search(text)
        if m:
            invoice_no = m.group(1).strip().rstrip(".,;")

        # 3. Grand total.
        grand_total = None
        m = _GRAND_TOTAL_RE.search(text)
        if m:
            grand_total = m.group(1)

        # 4. Tax components.
        cgst_match = _CGST_RE.search(text)
        sgst_match = _SGST_RE.search(text)
        igst_match = _IGST_RE.search(text)
        cgst_amt = cgst_match.group(1) if cgst_match else None
        sgst_amt = sgst_match.group(1) if sgst_match else None
        igst_amt = igst_match.group(1) if igst_match else None

        cgst_dec = _to_number(cgst_amt) if cgst_amt else None
        sgst_dec = _to_number(sgst_amt) if sgst_amt else None
        igst_dec = _to_number(igst_amt) if igst_amt else None

        # 5. Tax type: IGST if present, else CGST+SGST.
        if igst_dec is not None and cgst_dec is None and sgst_dec is None:
            tax_type = "IGST"
        elif cgst_dec is not None and sgst_dec is not None:
            tax_type = "CGST_SGST"
        else:
            tax_type = None

        # 6. Tax total: prefer explicit label, else sum components.
        tax_total = None
        m = _TAX_TOTAL_RE.search(text)
        if m:
            tax_total = m.group(1)
        else:
            parts = [v for v in (cgst_dec, sgst_dec, igst_dec) if v is not None]
            if parts:
                tax_total = f"{sum(parts):.2f}"

        return InvoiceFields(
            invoice_number=invoice_no,
            gst_number=gst,
            grand_total=grand_total,
            tax_total=tax_total,
            tax_type=tax_type,
            cgst_amount=cgst_amt,
            sgst_amount=sgst_amt,
            igst_amount=igst_amt,
        )
