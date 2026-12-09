"""
Dual-path PDF, DOCX, and plain-text resume extraction powered by PyMuPDF (fitz)
with pypdf fallback, stdlib DOCX XML extraction, and Vision OCR fallback for
image/scanned/Canva PDFs (zero Tesseract/Poppler binaries required).
"""

from __future__ import annotations

import io
import re
import time
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

try:
    import fitz  # type: ignore[import-not-found]
except ImportError:
    fitz = None  # type: ignore[assignment]

try:
    from pypdf import PdfReader  # type: ignore[import-not-found]
except ImportError:
    PdfReader = None  # type: ignore[assignment,misc]

try:
    from .ai_providers import call_vision_ocr
    from .detecting_module import MAX_FILE_SIZE_BYTES, sanitize_document_text, validate_resume_file_size
except ImportError:
    from ai_providers import call_vision_ocr
    from detecting_module import MAX_FILE_SIZE_BYTES, sanitize_document_text, validate_resume_file_size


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


def _extract_docx_text(file_bytes: bytes) -> str:
    """Extract paragraph text from a DOCX archive using only Python stdlib."""
    try:
        with zipfile.ZipFile(io.BytesIO(file_bytes)) as archive:
            if "word/document.xml" not in archive.namelist():
                raise ValueError("Missing word/document.xml in DOCX archive.")
            xml_bytes = archive.read("word/document.xml")
    except (zipfile.BadZipFile, KeyError) as exc:
        raise ValueError("Invalid or corrupted DOCX file.") from exc

    root = ET.fromstring(xml_bytes)
    paragraphs: list[str] = []
    for p_elem in root.iter():
        if p_elem.tag.endswith("}p") or p_elem.tag == "p":
            texts = [
                t.text for t in p_elem.iter()
                if (t.tag.endswith("}t") or t.tag == "t") and t.text
            ]
            if texts:
                paragraphs.append("".join(texts))
    return "\n".join(paragraphs)


def _extract_pdf_text_and_pages(
    file_bytes: bytes,
    file_name: str,
    ai_provider: Optional[str],
    ai_api_key: Optional[str],
    ai_base_url: Optional[str],
) -> tuple[str, int, str, Optional[str]]:
    """Extract text (with Vision OCR fallback for sparse/image PDFs)."""
    ocr_engine: Optional[str] = None

    if fitz is not None:
        try:
            doc: Any = fitz.open(stream=file_bytes, filetype="pdf")
        except Exception as exc:
            raise ValueError(f"Could not read PDF file '{file_name}': {exc}") from exc

        with doc:
            page_count = len(doc)
            if page_count == 0:
                raise ValueError(f"PDF file '{file_name}' contains zero pages.")

            page_texts = [str(page.get_text("text") or "") for page in doc]
            normalized = sanitize_document_text("\n\n".join(page_texts))

            # Dual-Path Detection: image/scanned/Canva PDF when digital text is sparse
            if len(normalized) < 80:
                png_pages: list[bytes] = []
                for idx in range(min(3, page_count)):
                    pix = doc[idx].get_pixmap(dpi=150)
                    png_pages.append(pix.tobytes("png"))
                if png_pages:
                    try:
                        ocr_text, ocr_engine = call_vision_ocr(
                            png_pages,
                            file_name,
                            provider=ai_provider,
                            api_key=ai_api_key,
                            base_url=ai_base_url,
                        )
                        normalized = sanitize_document_text(ocr_text)
                        return normalized, page_count, "PDF (Vision OCR)", ocr_engine
                    except Exception as exc:
                        if len(normalized) < 20:
                            raise ValueError(
                                f"'{file_name}' appears to be an image/scanned PDF. "
                                "Configure an AI API key (Gemini/OpenAI/Claude/Groq) for Vision OCR or upload a text-based PDF."
                            ) from exc
            return normalized, page_count, "PDF (Digital Text)", ocr_engine

    if PdfReader is not None:
        try:
            reader = PdfReader(io.BytesIO(file_bytes))
            page_count = len(reader.pages)
            if page_count == 0:
                raise ValueError(f"PDF file '{file_name}' contains zero pages.")
            normalized = sanitize_document_text(
                "\n\n".join((page.extract_text() or "") for page in reader.pages)
            )
            return normalized, page_count, "PDF (Digital Text)", None
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError(f"Could not read PDF file '{file_name}': {exc}") from exc

    raise RuntimeError("No PDF parser library available (install 'pymupdf' or 'pypdf').")


def extract_resume_from_bytes(
    file_bytes: bytes,
    file_name: str,
    candidate_name: Optional[str] = None,
    ai_provider: Optional[str] = None,
    ai_api_key: Optional[str] = None,
    ai_base_url: Optional[str] = None,
) -> ParsedResume:
    """
    Extract text and metadata from PDF, DOCX, or TXT bytes using Dual-Path Ingestion:
    1. Digital text path via PyMuPDF (with pypdf fallback) or stdlib DOCX XML
    2. Scanned/Canva image PDF path via PyMuPDF rasterization + Vision OCR
    """
    t0 = time.perf_counter()
    validate_resume_file_size(file_bytes, file_name)

    ext = Path(file_name).suffix.lower()
    ocr_engine: Optional[str] = None

    if ext == ".pdf":
        normalized, page_count, source_type, ocr_engine = _extract_pdf_text_and_pages(
            file_bytes, file_name, ai_provider, ai_api_key, ai_base_url
        )
    elif ext == ".docx":
        normalized = sanitize_document_text(_extract_docx_text(file_bytes))
        page_count = 1
        source_type = "DOCX"
    elif ext == ".txt":
        try:
            decoded = file_bytes.decode("utf-8-sig")
        except UnicodeDecodeError:
            decoded = file_bytes.decode("latin-1", errors="ignore")
        normalized = sanitize_document_text(decoded)
        page_count = 1
        source_type = "TXT"
    else:
        raise ValueError(
            f"Unsupported file type '{ext}' for '{file_name}'. Supported formats: .pdf, .docx, .txt."
        )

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
