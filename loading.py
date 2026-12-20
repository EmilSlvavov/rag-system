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


def find_files(folder: Path) -> dict[str, Path]:
    """Map the name of every .txt and .pdf in folder to its path."""
    files: dict[str, Path] = {}
    for file in sorted(folder.iterdir()):
        if file.suffix.lower() == ".txt" or file.suffix.lower() == ".pdf":
            files[file.name] = file
    return files


def load_file(file: Path) -> list[tuple[str, str]]:
    """Load one .txt file or PDF as (source, text), one per PDF page; [] if it has no text."""
    sections: list[tuple[str, str]] = []
    if file.suffix.lower() == ".txt":
        sections.append((file.name, file.read_text(encoding="utf-8")))
    if file.suffix.lower() == ".pdf":
        sections.extend(
            [(f"{file.name} (page {n})", clean_text(text)) 
            for n, text in enumerate(read_pdf_pages(file), start=1)
            if clean_text(text)])
    return sections


def to_documents(sections: list[tuple[str, str]]) -> list[Document]:
    """Turn (source, text) sections into LlamaIndex Documents with source metadata."""
    docs: list[Document] = []
    for source, text in sections:
        docs.append(Document(text=text, metadata={"source": source}))
    return docs
