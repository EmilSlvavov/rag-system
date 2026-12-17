from pathlib import Path

from llama_index.core import Document
from pypdf import PdfReader


def clean_text(text: str) -> str:
    """Rejoin hyphen-split words, collapse whitespace."""
    return " ".join(text.replace("-\n", "").split())


def read_pdf_pages(path: Path) -> list[str]:
    """Raw text of each PDF page."""
    reader = PdfReader(path)
    return [page.extract_text() for page in reader.pages]


def load_folder(folder: Path) -> list[tuple[str, str]]:
    """Load each .txt file and PDF page in folder as (source, text)."""
    files: list[tuple[str, str]] = []
    for file in sorted(folder.iterdir()):
        if file.suffix.lower() == ".txt":
            files.append((file.name, file.read_text(encoding="utf-8")))
        elif file.suffix.lower() == ".pdf":
            files.extend(
                [(f"{file.name} (page {n})", clean_text(text)) 
                for n, text in enumerate(read_pdf_pages(file), start=1)
                if clean_text(text)])
    return files


def empty_pdfs(folder: Path) -> list[str]:
    """List PDFs with no text, usually scans needing OCR."""
    return [file.name for file in sorted(folder.iterdir())
        if file.suffix.lower() == ".pdf"
        and not any(page.strip() for page in read_pdf_pages(file))]


def to_documents(sections: list[tuple[str, str]]) -> list[Document]:
    """Turn (source, text) sections into LlamaIndex Documents with source metadata."""
    docs: list[Document] = []
    for source, text in sections:
        docs.append(Document(text=text, metadata={"source": source}))
    return docs
