"""PDF rendering helpers.

Converts each page of a PDF to a BGR numpy array (the format EasyOCR
expects) using pypdfium2, which is pure-Python and has no system
dependencies (no poppler required).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pypdfium2 as pdfium

from invoice_ocr.config import PDF_DPI


@dataclass(frozen=True)
class RenderedPage:
    """A single rendered PDF page."""

    page_number: int
    image: np.ndarray
    width: int
    height: int


def render_pdf_pages(
    pdf_path: Path,
    dpi: int = PDF_DPI,
) -> list[RenderedPage]:
    """Render every page of ``pdf_path`` to a BGR numpy array.

    Pages are returned in 1-based reading order. An empty PDF raises
    :class:`ValueError` because downstream OCR has nothing to do.
    """
    path = Path(pdf_path)
    if not path.is_file():
        raise FileNotFoundError(f"pdf not found: {path}")

    pdf = pdfium.PdfDocument(str(path))
    try:
        page_count = len(pdf)
        if page_count == 0:
            raise ValueError(f"pdf has no pages: {path}")

        scale = dpi / 72.0
        pages: list[RenderedPage] = []
        for index in range(page_count):
            page = pdf[index]
            bitmap = page.render(scale=scale)
            pil_image = bitmap.to_pil()
            rgb = np.asarray(pil_image)
            bgr = np.ascontiguousarray(rgb[:, :, ::-1])
            height, width = bgr.shape[:2]
            pages.append(
                RenderedPage(
                    page_number=index + 1,
                    image=bgr,
                    width=width,
                    height=height,
                )
            )
        return pages
    finally:
        pdf.close()
