"""Generate a simple synthetic invoice PNG for smoke testing."""
from pathlib import Path

import cv2
import numpy as np

OUT = Path("data/invoices/sample_01.png")
OUT.parent.mkdir(parents=True, exist_ok=True)

img = np.ones((600, 800, 3), dtype=np.uint8) * 255
font = cv2.FONT_HERSHEY_SIMPLEX

lines = [
    ("INVOICE", 60, 50, 1.6, 2.0),
    ("Invoice No: INV-2026-0001", 60, 130, 0.8, 2.0),
    ("Date: 04-07-2026", 60, 170, 0.7, 2.0),
    ("GSTIN: 22AAAAA0000A1Z5", 60, 210, 0.7, 2.0),
    ("Bill To: Acme Corp", 60, 270, 0.7, 2.0),
    ("Item     Qty   Price   Total", 60, 340, 0.7, 2.0),
    ("Widget   2     500     1000", 60, 380, 0.7, 2.0),
    ("Gadget   1     250     250",  60, 420, 0.7, 2.0),
    ("Subtotal: 1250.00", 60, 490, 0.7, 2.0),
    ("Tax Total: 225.00", 60, 530, 0.7, 2.0),
    ("Grand Total: 1475.00", 60, 570, 0.8, 2.0),
]
for text, x, y, scale, thick in lines:
    cv2.putText(img, text, (x, y), font, scale, (0, 0, 0), int(thick), cv2.LINE_AA)

cv2.imwrite(str(OUT), img)
print(f"wrote {OUT}")
