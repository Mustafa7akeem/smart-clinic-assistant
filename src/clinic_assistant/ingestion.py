"""Safe document ingestion: txt/md/pdf -> overlapping chunks -> embeddings."""
import io

from sqlalchemy.ext.asyncio import AsyncSession

from .config import settings
from .embeddings import embed
from .models import Chunk, Document

MAX_UPLOAD_BYTES = 5 * 1024 * 1024
ALLOWED_EXTENSIONS = {".txt", ".md", ".pdf"}


def extract_text(filename: str, raw: bytes) -> str:
    if len(raw) > MAX_UPLOAD_BYTES:
        raise ValueError("file too large (max 5 MB)")
    lower = filename.lower()
    if lower.endswith(".pdf"):
        import fitz  # PyMuPDF

        with fitz.open(stream=io.BytesIO(raw), filetype="pdf") as doc:
            return "\n".join(page.get_text() for page in doc)
    if lower.endswith((".txt", ".md")):
        return raw.decode("utf-8", errors="strict")
    raise ValueError("only .txt, .md and .pdf documents are accepted")


def chunk_text(text: str, size: int | None = None, overlap: int | None = None) -> list[str]:
    size = size or settings.chunk_chars
    overlap = overlap if overlap is not None else settings.chunk_overlap
    text = "\n".join(line.strip() for line in text.splitlines() if line.strip())
    if len(text) <= size:
        return [text] if text else []
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):  # prefer breaking at a sentence/space boundary
            cut = max(text.rfind(". ", start, end), text.rfind(" ", start, end))
            if cut > start + size // 2:
                end = cut + 1
        chunks.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return [c for c in chunks if c]


async def ingest_document(
    session: AsyncSession, title: str, text: str, source: str = "clinic",
    language: str = "ar",
) -> Document:
    pieces = chunk_text(text)
    if not pieces:
        raise ValueError("document contains no readable text")
    doc = Document(title=title, source=source, language=language)
    session.add(doc)
    await session.flush()
    for pos, piece in enumerate(pieces):
        session.add(
            Chunk(document_id=doc.id, position=pos, text=piece, embedding=embed(piece))
        )
    await session.commit()
    await session.refresh(doc)
    return doc
