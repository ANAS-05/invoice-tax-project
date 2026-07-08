"""PaddleOCR engine wrapper.

Provides the same ``OcrResult`` interface the pipeline expects, so the
rest of the code is engine-agnostic.

PaddleOCR returns one ``ocr()`` call's worth of *text lines* (already
grouped from per-word detections). We expose both ``read_detail`` and
``read_paragraph`` for compatibility with the previous EasyOCR-based
pipeline; both return the same line-level data.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Union

import numpy as np
from paddleocr import PaddleOCR


@dataclass(frozen=True)
class OcrResult:
    """A single OCR detection (one text line)."""

    bbox: tuple[tuple[int, int], ...]
    text: str
    confidence: float

    def to_dict(self) -> dict:
        return {
            "bbox": [list(pt) for pt in self.bbox],
            "text": self.text,
            "confidence": round(float(self.confidence), 4),
        }


class PaddleOcrEngine:
    """Lazy-initialised PaddleOCR reader."""

    def __init__(
        self,
        lang: str = "en",
        gpu: bool = False,
        use_angle_cls: bool = True,
    ) -> None:
        self._lang = lang
        self._gpu = gpu
        self._use_angle_cls = use_angle_cls
        self._reader: PaddleOCR | None = None

    @property
    def reader(self) -> PaddleOCR:
        if self._reader is None:
            self._reader = PaddleOCR(
                use_angle_cls=self._use_angle_cls,
                lang=self._lang,
                use_gpu=self._gpu,
                show_log=False,
            )
        return self._reader

    def read_detail(self, source: Union[Path, str, np.ndarray]) -> list[OcrResult]:
        """Per-line detection. Same granularity as paragraph for PaddleOCR."""
        return self._read(source)

    def read_paragraph(self, source: Union[Path, str, np.ndarray]) -> list[OcrResult]:
        """Per-line detection. PaddleOCR's natural output unit."""
        return self._read(source)

    def _read(self, source: Union[Path, str, np.ndarray]) -> list[OcrResult]:
        if isinstance(source, np.ndarray):
            img_input: Union[str, np.ndarray] = source
        else:
            if not Path(source).is_file():
                raise FileNotFoundError(f"image not found: {source}")
            img_input = str(source)
        raw = self.reader.ocr(img_input, cls=True)
        return self._to_results(raw)

    def _to_results(self, raw) -> list[OcrResult]:
        """Parse PaddleOCR output into a list of ``OcrResult``.

        Shape: ``[[(bbox, (text, conf)), ...], ...]`` for a single image
        (one entry per image), or ``[]`` / ``[[]]`` if nothing detected.
        """
        if not raw:
            return []
        lines = raw[0] if isinstance(raw[0], list) else raw
        if not lines:
            return []
        results: list[OcrResult] = []
        for item in lines:
            if not item or len(item) < 2:
                continue
            bbox_pts, payload = item[0], item[1]
            if isinstance(payload, (list, tuple)) and len(payload) >= 2:
                text, conf = payload[0], payload[1]
            else:
                text, conf = payload, 1.0
            cleaned = str(text).strip()
            if not cleaned:
                continue
            bbox_tuple = tuple((int(pt[0]), int(pt[1])) for pt in bbox_pts)
            confidence = float(conf)
            if confidence > 1.0:
                confidence = confidence / 100.0
            results.append(
                OcrResult(bbox=bbox_tuple, text=cleaned, confidence=confidence)
            )
        return results
