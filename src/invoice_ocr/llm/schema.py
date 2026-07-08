"""Pydantic schema for extracted invoice fields.

Field order matches the user's spec in ``output.txt`` exactly.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class InvoiceFields(BaseModel):
    """The 11 fields per the project's output spec."""

    gst_number: str | None = Field(
        default=None,
        description="Seller GSTIN, 15-char alphanumeric, e.g. '36AAHFN9185K1Z5'",
    )
    invoice_date: str | None = Field(
        default=None,
        description="Invoice date in DD-MM-YYYY format, e.g. '04-07-2026'",
    )
    invoice_number: str | None = Field(
        default=None,
        description="Invoice / bill number, e.g. 'INV-2026-0001'",
    )
    supplier_name: str | None = Field(
        default=None,
        description="Seller / supplier company name as printed on the invoice",
    )
    total_qty: str | None = Field(
        default=None,
        description="Total quantity across all line items, e.g. '12.00'",
    )
    grand_total: str | None = Field(
        default=None,
        description="Final amount payable, e.g. '11483.00'",
    )
    gst_rate: str | None = Field(
        default=None,
        description="GST rate as a percentage, e.g. '18' (for 18%)",
    )
    tax_type: str | None = Field(
        default=None,
        description=(
            "Type of GST applied. 'CGST_SGST' (intra-state) or 'IGST' (inter-state). "
            "Null if neither pattern is present."
        ),
    )
    igst_amount: str | None = Field(
        default=None,
        description="IGST amount as a numeric string, e.g. '546.90'. Null if not applicable.",
    )
    cgst_amount: str | None = Field(
        default=None,
        description="CGST amount as a numeric string, e.g. '273.45'. Null if not applicable.",
    )
    sgst_amount: str | None = Field(
        default=None,
        description="SGST amount as a numeric string, e.g. '273.45'. Null if not applicable.",
    )

    def to_json_dict(self) -> dict:
        return self.model_dump()
