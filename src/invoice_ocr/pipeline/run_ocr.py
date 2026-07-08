"""Step-1 pipeline: OCR a single invoice image or PDF.

Writes an OCR cache to ``.invoice_cache/<stem>.ocr.json`` (gitignored)
containing the per-page text and paragraph bboxes. Step 2 reads this
cache to build the LLM prompt.

The cache is intentionally hidden from ``output/`` so the final output
directory only contains the user-facing structured result file.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from invoice_ocr.config import INVOICE_CACHE_DIR
from invoice_ocr.ocr.paddle_engine import OcrResult, PaddleOcrEngine
from invoice_ocr.ocr.pdf import render_pdf_pages
from invoice_ocr.utils.files import ensure_dir, is_pdf


@dataclass(frozen=True)
class PipelineOutputs:
    cache_path: Path
    pages: int
    paragraphs: int


def _bbox_center(bbox: tuple[tuple[int, int], ...]) -> tuple[float, float]:
    xs = [p[0] for p in bbox]
    ys = [p[1] for p in bbox]
    return (sum(xs) / len(xs), sum(ys) / len(ys))


def _bbox_height(bbox: tuple[tuple[int, int], ...]) -> float:
    ys = [p[1] for p in bbox]
    return max(ys) - min(ys)


def sort_reading_order(results: list[OcrResult]) -> list[OcrResult]:
    """Sort detections into reading order using a row-cluster heuristic."""
    if not results:
        return []

    heights = sorted(_bbox_height(r.bbox) for r in results if _bbox_height(r.bbox) > 0)
    median_h = heights[len(heights) // 2] if heights else 20.0
    row_tolerance: float = max(median_h * 0.5, 6.0)

    decorated: list[tuple[float, float, OcrResult]] = []
    for r in results:
        cx, cy = _bbox_center(r.bbox)
        decorated.append((cy, cx, r))

    decorated.sort(key=lambda t: (t[0], t[1]))

    rows: list[list[tuple[float, float, OcrResult]]] = []
    for item in decorated:
        if rows and abs(item[0] - rows[-1][-1][0]) <= row_tolerance:
            rows[-1].append(item)
        else:
            rows.append([item])

    ordered: list[OcrResult] = []
    for row in rows:
        row_sorted = sorted(row, key=lambda t: t[1])
        ordered.extend(t[2] for t in row_sorted)
    return ordered


def filter_by_confidence(
    results: list[OcrResult],
    min_confidence: float,
) -> list[OcrResult]:
    if min_confidence <= 0:
        return results
    return [r for r in results if r.confidence >= min_confidence]


def _ocr_single_source(
    source,
    engine: PaddleOcrEngine,
    min_confidence: float,
) -> list[OcrResult]:
    """Run OCR on a single image source and return reading-ordered paragraphs."""
    paragraphs = engine.read_paragraph(source)
    paragraphs_filtered = filter_by_confidence(paragraphs, min_confidence)
    return sort_reading_order(paragraphs_filtered)


def run_ocr(
    source_path: Path,
    cache_dir: Path,
    engine: PaddleOcrEngine,
    min_confidence: float = 0.0,
) -> PipelineOutputs:
    """Run OCR on ``source_path`` (image or PDF) and write the OCR cache."""
    source_path = Path(source_path)
    cache_dir = ensure_dir(Path(cache_dir))

    if is_pdf(source_path):
        rendered = render_pdf_pages(source_path)
        page_sources: list = [p.image for p in rendered]
    else:
        page_sources = [source_path]

    paragraphs_by_page: list[list[OcrResult]] = [
        _ocr_single_source(page_source, engine, min_confidence)
        for page_source in page_sources
    ]

    return _write_cache(
        source=str(source_path),
        paragraphs_by_page=paragraphs_by_page,
        cache_dir=cache_dir,
        stem=source_path.stem,
        min_confidence=min_confidence,
    )


def _write_cache(
    source: str,
    paragraphs_by_page: list[list[OcrResult]],
    cache_dir: Path,
    stem: str,
    min_confidence: float,
) -> PipelineOutputs:
    cache_path = cache_dir / f"{stem}.ocr.json"

    pages_payload = [
        {
            "page_number": idx,
            "text": [r.text for r in page_paragraphs],
            "paragraphs": [r.to_dict() for r in page_paragraphs],
        }
        for idx, page_paragraphs in enumerate(paragraphs_by_page, start=1)
    ]

    payload = {
        "source": source,
        "min_confidence": min_confidence,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "pages": pages_payload,
        "summary": {
            "pages": len(paragraphs_by_page),
            "paragraphs": sum(len(p) for p in paragraphs_by_page),
        },
    }

    cache_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    return PipelineOutputs(
        cache_path=cache_path,
        pages=len(paragraphs_by_page),
        paragraphs=sum(len(p) for p in paragraphs_by_page),
    )
