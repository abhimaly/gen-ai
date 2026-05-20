from pathlib import Path

import fitz
from docx import Document


SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt"}


def extract_text(file_path: Path) -> str:
    suffix = file_path.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file type: {suffix}")

    if suffix == ".pdf":
        return _extract_pdf_text(file_path)
    if suffix == ".docx":
        return _extract_docx_text(file_path)
    return _extract_txt_text(file_path)


def _extract_pdf_text(file_path: Path) -> str:
    chunks = []
    with fitz.open(file_path) as document:
        for page in document:
            chunks.append(page.get_text("text"))
    return "\n".join(chunks).strip()


def _extract_docx_text(file_path: Path) -> str:
    document = Document(file_path)
    lines = [paragraph.text for paragraph in document.paragraphs if paragraph.text.strip()]
    return "\n".join(lines).strip()


def _extract_txt_text(file_path: Path) -> str:
    return file_path.read_text(encoding="utf-8", errors="ignore").strip()
