"""PDF / image loading.

Two things real documents throw at you that toy demos ignore:
1. Repeated page furniture. The ICICI policy repeats a 6-line letterhead (address, IRDA reg.
   no., toll-free numbers) on all 26 pages. Left in, it pollutes ~15% of every chunk and makes
   unrelated chunks look similar to each other. We drop lines that occur on most pages.
2. Scanned pages. A photographed claim form has no text layer, so text extraction returns
   nothing. We detect that and hand the page images to a vision model instead.
"""

from __future__ import annotations

import io
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader

MIN_TEXT_CHARS_PER_PAGE = 40
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff"}


@dataclass
class Page:
    number: int  # 1-based
    text: str


@dataclass
class LoadedDocument:
    path: str
    pages: list[Page]
    is_scanned: bool  # True when there is no usable text layer -> use the VLM path

    @property
    def text(self) -> str:
        return "\n".join(p.text for p in self.pages)


def _norm_line(line: str) -> str:
    return re.sub(r"\s+", " ", line).strip()


def strip_repeated_lines(pages: list[str], min_fraction: float = 0.5) -> list[str]:
    """Remove lines (headers/footers) that appear on at least `min_fraction` of pages."""
    if len(pages) < 3:
        return pages
    counts: Counter[str] = Counter()
    for text in pages:
        counts.update({_norm_line(line) for line in text.splitlines() if _norm_line(line)})
    threshold = max(2, int(len(pages) * min_fraction))
    boiler = {line for line, c in counts.items() if c >= threshold}
    cleaned = []
    for text in pages:
        kept = [line for line in text.splitlines() if _norm_line(line) not in boiler]
        cleaned.append("\n".join(kept))
    return cleaned


def fix_extraction_artifacts(text: str) -> str:
    """pypdf splits some words around kerned glyphs: 'pre -existing', 'r eaction', 'K IDNEY'.
    We only repair the safe, common case of a hyphen with a stray space before it."""
    text = re.sub(r"(\w) -(\w)", r"\1-\2", text)
    text = text.replace("\u2019", "'").replace("\u201c", '"').replace("\u201d", '"')
    return text


def load_pdf(path: str | Path, strip_boilerplate: bool = True) -> LoadedDocument:
    reader = PdfReader(str(path))
    raw = [(p.extract_text() or "") for p in reader.pages]
    cleaned = strip_repeated_lines(raw) if strip_boilerplate else raw
    pages = [Page(i + 1, fix_extraction_artifacts(t)) for i, t in enumerate(cleaned)]
    text_chars = sum(len(t.strip()) for t in raw)
    is_scanned = text_chars < MIN_TEXT_CHARS_PER_PAGE * max(1, len(raw))
    return LoadedDocument(str(path), pages, is_scanned)


def load_document(path: str | Path) -> LoadedDocument:
    path = Path(path)
    if path.suffix.lower() in IMAGE_SUFFIXES:
        return LoadedDocument(str(path), [Page(1, "")], is_scanned=True)
    return load_pdf(path)


def _jpeg(img, max_side: int) -> bytes:
    """JPEG, longest side capped: scans are noisy, and PNG of noise is huge (vision APIs cap request size)."""
    img = img.convert("RGB")
    img.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def page_images(path: str | Path, max_pages: int = 4, scale: float = 1.6, max_side: int = 1600) -> list[bytes]:
    """Render PDF pages (or pass through an image) as JPEG bytes for a vision model."""
    path = Path(path)
    if path.suffix.lower() in IMAGE_SUFFIXES:
        from PIL import Image

        return [_jpeg(Image.open(path), max_side)]
    import pypdfium2 as pdfium

    pdf = pdfium.PdfDocument(str(path))
    return [_jpeg(pdf[i].render(scale=scale).to_pil(), max_side) for i in range(min(len(pdf), max_pages))]
