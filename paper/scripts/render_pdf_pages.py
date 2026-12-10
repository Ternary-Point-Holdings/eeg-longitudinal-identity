"""Render every page of paper/main.pdf to PNG in paper/scripts/_pdf_preview/ for visual QA."""
from pathlib import Path
import fitz

PDF = Path(r"C:\Users\opnin\eeg-identity-paper\paper\main.pdf")
OUT = Path(r"C:\Users\opnin\eeg-identity-paper\paper\scripts\_pdf_preview")
OUT.mkdir(parents=True, exist_ok=True)

doc = fitz.open(PDF)
print(f"PDF page count: {len(doc)}")
for i, page in enumerate(doc):
    pix = page.get_pixmap(dpi=150)
    out_path = OUT / f"page_{i+1:02d}.png"
    pix.save(out_path)
    print(f"  Rendered {out_path.name} ({pix.width}x{pix.height})")
doc.close()
