"""EasyOCR engine wrapper.

Provides a small, typed surface over :mod:`easyocr` so the rest of the
pipeline does not depend on EasyOCR's raw list-of-lists return type.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import easyocr


@dataclass(frozen=True)
class OcrResult:
    """A single OCR detection."""

    bbox: tuple[tuple[int, int], ...]
    text: str
    confidence: float

    def to_dict(self) -> dict:
        return {
            "bbox": [list(pt) for pt in self.bbox],
            "text": self.text,
            "confidence": round(float(self.confidence), 4),
        }


class EasyOcrEngine:
    """Lazy-initialised EasyOCR reader.

    EasyOCR downloads model weights on first use; we defer the ``Reader``
    construction so that just importing this module is cheap.
    """

    def __init__(self, langs: Sequence[str], gpu: bool = False) -> None:
        self._langs: list[str] = list(langs)
        self._gpu: bool = gpu
        self._reader: easyocr.Reader | None = None

    @property
    def reader(self) -> easyocr.Reader:
        if self._reader is None:
            self._reader = easyocr.Reader(
                self._langs,
                gpu=self._gpu,
                verbose=False,
            )
        return self._reader

    def _to_results(self, raw: list) -> list[OcrResult]:
        results: list[OcrResult] = []
        for item in raw:
            if len(item) == 3:
                bbox, text, conf = item
            else:
                bbox, text = item
                conf = 1.0
            bbox_tuple = tuple((int(pt[0]), int(pt[1])) for pt in bbox)
            cleaned = str(text).strip()
            if not cleaned:
                continue
            results.append(
                OcrResult(
                    bbox=bbox_tuple,
                    text=cleaned,
                    confidence=float(conf),
                )
            )
        return results

    def read_detail(self, image_path: Path) -> list[OcrResult]:
        """Per-word detection. Preserves spatial info (best for LLM step)."""
        path = Path(image_path)
        if not path.is_file():
            raise FileNotFoundError(f"image not found: {path}")
        raw = self.reader.readtext(str(path), detail=1, paragraph=False)
        return self._to_results(raw)

    def read_paragraph(self, image_path: Path) -> list[OcrResult]:
        """Paragraph-grouped detection. Fewer fragments on columnar data.

        EasyOCR joins nearby words into paragraph bboxes, which is much more
        robust on invoice line-item tables. The bbox is the paragraph bbox.
        Note: paragraph mode returns ``(bbox, text)`` without per-paragraph
        confidence, so confidence is set to 1.0 for paragraph results.
        """
        path = Path(image_path)
        if not path.is_file():
            raise FileNotFoundError(f"image not found: {path}")
        raw = self.reader.readtext(str(path), detail=1, paragraph=True)
        return self._to_results(raw)
