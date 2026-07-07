"""Pydantic schema for extracted invoice fields."""

from __future__ import annotations

from pydantic import BaseModel, Field


class InvoiceFields(BaseModel):
    """Header-level fields we want from every invoice.

    All values are strings (or null) so the model can return them as-is from
    raw OCR; downstream code is responsible for parsing numeric values.
    """

    invoice_number: str | None = Field(
        default=None, description="Invoice / bill number, e.g. 'INV-2026-0001'"
    )
    invoice_date: str | None = Field(
        default=None,
        description="Invoice date in DD-MM-YYYY or DD/MM/YYYY format, e.g. '04-07-2026'",
    )
    gst_number: str | None = Field(
        default=None, description="Seller GSTIN, 15-char alphanumeric, e.g. '36AAHFN9185K1Z5'"
    )
    gst_rate: str | None = Field(
        default=None,
        description="GST rate as a percentage, e.g. '12' (for 12%). If both CGST and SGST are listed, return the combined rate (e.g. CGST 6% + SGST 6% = 12).",
    )
    grand_total: str | None = Field(
        default=None, description="Final amount payable, e.g. '11483.00'"
    )
    tax_total: str | None = Field(
        default=None,
        description="Total tax (CGST + SGST + IGST combined), e.g. '546.90'",
    )
    total_qty: str | None = Field(
        default=None,
        description="Total quantity across all line items, e.g. '12.00'",
    )
    supplier_name: str | None = Field(
        default=None,
        description="Seller / supplier company name as printed on the invoice, e.g. 'NAKSHATRA CLOTHING'",
    )

    def to_json_dict(self) -> dict:
        return self.model_dump()
