# Invoice OCR

Local pipeline that extracts structured fields (invoice number, GST number, grand total, tax total, etc.) from invoice images or PDFs using **PaddleOCR** + an **LLM**.

## Status

- [x] **Step 1** — Single source (image/PDF) → consolidated `result.json`
- [ ] **Step 2** — LLM-based structuring → merged into same `result.json`
- [ ] **Step 3** — FastAPI wrapper (deferred)

## Layout

```
output/             # <stem>.result.json
src/invoice_ocr/    # pipeline package (ocr, llm, pipeline, utils)
scripts/            # CLI entry points
```

Supported input formats: `.png`, `.jpg`, `.jpeg`, `.pdf` (multi-page).

## Setup

```bash
uv sync
```

Models are downloaded on first OCR run (~17 MB for English detection + recognition).

## Run

The pipeline is two steps. Step 1 runs OCR. Step 2 calls the LLM and writes the final 11-field file. **The order matters** — step 2 reads step 1's cache.

`<source>` is the path to your image (`.png`/`.jpg`/`.jpeg`) or PDF (`.pdf`). `<stem>` is the filename without the extension (e.g. `invoice.pdf` → `invoice`).

### On an image or PDF

```bash
# Step 1: OCR → .invoice_cache/<stem>.ocr.json
uv run python scripts/ocr_one.py <source>

# Step 2: extract the 11 fields → output/<stem>.json
uv run python scripts/extract_one.py <stem> --provider gemini
```

### With the offline mock provider (no API key needed)

```bash
uv run python scripts/ocr_one.py <source>
uv run python scripts/extract_one.py <stem> --provider mock
```

### Re-run step 2 only (no re-OCR)

Step 2 reads from the cache, so you can swap providers or models without paying the OCR cost again:

```bash
uv run python scripts/extract_one.py <stem> --provider mock     # try mock first
uv run python scripts/extract_one.py <stem> --provider gemini   # then real
```

### Examples

```bash
# Image
uv run python scripts/ocr_one.py PHOTO.jpg
uv run python scripts/extract_one.py PHOTO --provider gemini

# PDF (multi-page supported)
uv run python scripts/ocr_one.py invoice.pdf
uv run python scripts/extract_one.py invoice --provider gemini
```

### File layout

```
.invoice_cache/<stem>.ocr.json   # gitignored — intermediate OCR cache
output/<stem>.json               # the 11 fields per output.txt
```

`output/<stem>.json` contains **only the 11 fields from the spec** — nothing else.

`output/<stem>.json` shape:

```json
{
  "gst_number":     "36AAHFN9185K1Z5",
  "invoice_date":   "04-07-2026",
  "invoice_number": "INV-2026-0001",
  "supplier_name":  "<SUPPLIER NAME>",
  "total_qty":      "3.00",
  "grand_total":    "1475.00",
  "gst_rate":       "18",
  "tax_type":       "CGST_SGST",
  "igst_amount":    null,
  "cgst_amount":    "112.50",
  "sgst_amount":    "112.50"
}
```

Field mapping (matches `output.txt` exactly):

| Spec line | JSON field |
|---|---|
| GST NUMBER | `gst_number` |
| INVOICE DATE | `invoice_date` |
| INVOICE ID | `invoice_number` |
| SUPPLIER | `supplier_name` |
| Qty | `total_qty` |
| Amount | `grand_total` |
| Rate | `gst_rate` |
| TAX TYPE | `tax_type` (`"CGST_SGST"` / `"IGST"` / null) |
| IGST | `igst_amount` |
| CGST (Amount) | `cgst_amount` |
| SGST (Amount) | `sgst_amount` |

## API keys

Copy `.env.example` to `.env` and fill in `GEMINI_API_KEY` (get one at <https://aistudio.google.com/apikey>). The key can also be exported directly:

```bash
# Windows (PowerShell)
$env:GEMINI_API_KEY = "your-key"

# Windows (cmd)
set GEMINI_API_KEY=your-key
```
