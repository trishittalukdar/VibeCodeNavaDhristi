"""
Dual-path PDF and plain-text resume extraction powered by PyMuPDF (fitz)
with Vision OCR fallback for image/scanned/Canva PDFs (zero Tesseract/Poppler binaries).
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import fitz  # PyMuPDF

try:
    from .ai_providers import call_vision_ocr
except ImportError:
    from ai_providers import call_vision_ocr


@dataclass
class ParsedResume:
    """Structured result of parsing a single resume document."""

    file_name: str
    candidate_name: str
    text: str
    source_type: str
    page_count: int
    word_count: int
    parse_ms: float
    ocr_engine: Optional[str] = None


def infer_candidate_name(text: str, file_name: str) -> str:
    """Infer a human-readable candidate name from the first valid line or filename."""
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if 2 < len(line) <= 45 and re.fullmatch(r"[A-Za-z\s.'-]+", line):
            return line.title()
    stem = Path(file_name).stem
    return re.sub(r"[_-]+", " ", stem).strip() or "Candidate"


def _normalize_text(raw_text: str) -> str:
    """Clean extracted PDF/TXT whitespace while keeping meaningful line structure."""
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in raw_text.splitlines()]
    cleaned = "\n".join(lines)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def extract_resume_from_bytes(
    file_bytes: bytes,
    file_name: str,
    candidate_name: Optional[str] = None,
    ai_provider: Optional[str] = None,
    ai_api_key: Optional[str] = None,
    ai_base_url: Optional[str] = None,
) -> ParsedResume:
    """
    Extract text and metadata from PDF or TXT bytes using Dual-Path Ingestion:
    1. Digital text path via PyMuPDF (fitz)
    2. Scanned/Canva image PDF path via PyMuPDF rasterization + Vision OCR
    """
    t0 = time.perf_counter()
    ext = Path(file_name).suffix.lower()
    ocr_engine: Optional[str] = None

    if ext == ".pdf":
        page_texts: list[str] = []
        with fitz.open(stream=file_bytes, filetype="pdf") as doc:
            page_count = len(doc)
            for page in doc:
                page_texts.append(page.get_text("text"))
            normalized = _normalize_text("\n\n".join(page_texts))

            # Dual-Path Detection: image/scanned/Canva PDF when digital text is sparse
            if len(normalized) < 80:
                png_pages: list[bytes] = []
                for idx in range(min(3, page_count)):
                    pix = doc[idx].get_pixmap(dpi=150)
                    png_pages.append(pix.tobytes("png"))
                try:
                    ocr_text, ocr_engine = call_vision_ocr(
                        png_pages,
                        file_name,
                        provider=ai_provider,
                        api_key=ai_api_key,
                        base_url=ai_base_url,
                    )
                    normalized = _normalize_text(ocr_text)
                    source_type = "PDF (Vision OCR)"
                except Exception as exc:
                    if len(normalized) < 20:
                        raise ValueError(
                            f"'{file_name}' appears to be an image/scanned PDF. "
                            "Configure an AI API key (Gemini/OpenAI/Claude/Groq) for Vision OCR or upload a text-based PDF."
                        ) from exc
                    source_type = "PDF (Digital Text)"
            else:
                source_type = "PDF (Digital Text)"
    elif ext == ".txt":
        try:
            decoded = file_bytes.decode("utf-8")
        except UnicodeDecodeError:
            decoded = file_bytes.decode("latin-1", errors="ignore")
        normalized = _normalize_text(decoded)
        page_count = 1
        source_type = "TXT"
    else:
        raise ValueError(f"Unsupported file type '{ext}' for '{file_name}'. Only .pdf and .txt are supported.")

    if ext != ".txt" and len(normalized) < 20:
        raise ValueError(f"Could not extract sufficient text from '{file_name}'.")

    resolved_name = candidate_name or infer_candidate_name(normalized, file_name)
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)

    return ParsedResume(
        file_name=file_name,
        candidate_name=resolved_name,
        text=normalized,
        source_type=source_type,
        page_count=page_count,
        word_count=len(normalized.split()),
        parse_ms=elapsed_ms,
        ocr_engine=ocr_engine,
    )
