# Invoice OCR

Local pipeline that extracts structured fields (invoice number, GST number, grand total, tax total, etc.) from invoice images using **EasyOCR** + an **LLM**.

## Status

- [x] **Step 1** — Project scaffold + single-image OCR runner
- [ ] **Step 2** — LLM-based structuring of OCR output
- [ ] **Step 3** — FastAPI wrapper (deferred)

## Layout

```
data/invoices/      # input images (PNG/JPEG)
output/             # OCR text + JSON dumps
src/invoice_ocr/    # pipeline package (ocr, llm, pipeline, utils)
scripts/            # CLI entry points
```

## Setup

```bash
uv sync --extra ml
```

(Torch is under the `ml` extra to keep the core install lightweight.)

## Run

```bash
# Place an image in data/invoices/, then:
uv run python scripts/ocr_one.py data/invoices/sample_01.png

# Then extract structured fields (mock provider, no API key):
uv run python scripts/extract_one.py output/sample_01.txt --provider mock

# Or with Gemini (set GEMINI_API_KEY first):
uv run python scripts/extract_one.py output/sample_01.txt --provider gemini
```

Outputs:

- `output/sample_01.txt` — reading-order plain text
- `output/sample_01.json` — `[{bbox, text, confidence}, ...]`
- `output/sample_01.structured.json` — `{invoice_number, gst_number, grand_total, tax_total}`

## API keys

Copy `.env.example` to `.env` and fill in `GEMINI_API_KEY` (get one at <https://aistudio.google.com/apikey>). The key can also be exported directly:

```bash
# Windows (PowerShell)
$env:GEMINI_API_KEY = "your-key"

# Windows (cmd)
set GEMINI_API_KEY=your-key
```
