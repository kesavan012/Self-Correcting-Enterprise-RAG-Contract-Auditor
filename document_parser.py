from __future__ import annotations

from pathlib import Path


def parse_pdf_to_markdown(pdf_path: str | Path) -> str:
    """Convert a PDF to Markdown with Docling to preserve layout and tables."""
    from docling.document_converter import DocumentConverter

    result = DocumentConverter().convert(str(pdf_path))
    markdown = result.document.export_to_markdown()
    if not markdown.strip():
        raise ValueError(f"No readable text was extracted from {Path(pdf_path).name}.")
    return markdown
