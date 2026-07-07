"""Step-1 pipeline: OCR a single invoice image.

Produces two artifacts per image:
    - <stem>.txt  : paragraph-merged, confidence-filtered, reading-order text
    - <step>.json : full per-word detections with bbox + confidence (unsorted,
                    spatial info preserved for the LLM step)

A second JSON, ``<stem>.paragraphs.json``, holds the paragraph-merged view
with bboxes for cases where the LLM benefits from grouped cells.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from invoice_ocr.ocr.easyocr_engine import EasyOcrEngine, OcrResult
from invoice_ocr.utils.files import ensure_dir


@dataclass(frozen=True)
class PipelineOutputs:
    text_path: Path
    json_path: Path
    paragraphs_json_path: Path
    detections: int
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


def run_ocr_on_image(
    image_path: Path,
    output_dir: Path,
    engine: EasyOcrEngine,
    min_confidence: float = 0.0,
) -> PipelineOutputs:
    """Run OCR on ``image_path`` and write text + JSON dumps."""
    image_path = Path(image_path)
    output_dir = ensure_dir(Path(output_dir))

    # Detail pass: per-word, preserves spatial info for the LLM step.
    detail = engine.read_detail(image_path)

    # Paragraph pass: groups nearby words into cells; more robust on
    # columnar invoice tables. Used for the human-readable .txt.
    paragraphs = engine.read_paragraph(image_path)

    paragraphs_filtered = filter_by_confidence(paragraphs, min_confidence)
    paragraphs_ordered = sort_reading_order(paragraphs_filtered)

    stem = image_path.stem
    text_path = output_dir / f"{stem}.txt"
    json_path = output_dir / f"{stem}.json"
    paragraphs_json_path = output_dir / f"{stem}.paragraphs.json"

    text_path.write_text(
        "\n".join(r.text for r in paragraphs_ordered) + ("\n" if paragraphs_ordered else ""),
        encoding="utf-8",
    )

    json_path.write_text(
        json.dumps(
            {
                "image": str(image_path),
                "min_confidence": min_confidence,
                "detections": [r.to_dict() for r in detail],
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    paragraphs_json_path.write_text(
        json.dumps(
            {
                "image": str(image_path),
                "min_confidence": min_confidence,
                "paragraphs": [r.to_dict() for r in paragraphs_ordered],
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    return PipelineOutputs(
        text_path=text_path,
        json_path=json_path,
        paragraphs_json_path=paragraphs_json_path,
        detections=len(detail),
        paragraphs=len(paragraphs_ordered),
    )
