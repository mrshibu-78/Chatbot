"""
PDF processing module: extraction, chunking, and metadata enrichment.
"""

import logging
from io import BytesIO
from typing import BinaryIO

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

logger = logging.getLogger(__name__)

# Chunking defaults tuned for RAG retrieval quality vs. context window usage.
DEFAULT_CHUNK_SIZE = 1000
DEFAULT_CHUNK_OVERLAP = 200


def extract_text_from_pdf(
    file_obj: BinaryIO,
    filename: str,
) -> list[Document]:
    """
    Extract text from a PDF file page by page.

    Args:
        file_obj: File-like object containing PDF bytes.
        filename: Original filename for source attribution.

    Returns:
        List of LangChain Document objects with page-level metadata.
    """
    documents: list[Document] = []

    try:
        reader = PdfReader(file_obj)
        total_pages = len(reader.pages)
        logger.info("Processing '%s' (%d pages)", filename, total_pages)

        for page_num, page in enumerate(reader.pages, start=1):
            text = page.extract_text()

            if not text or not text.strip():
                logger.debug("Empty page %d in '%s', skipping.", page_num, filename)
                continue

            documents.append(
                Document(
                    page_content=text.strip(),
                    metadata={
                        "source": filename,
                        "page": page_num,
                        "total_pages": total_pages,
                    },
                )
            )

        logger.info(
            "Extracted %d non-empty pages from '%s'.",
            len(documents),
            filename,
        )

    except Exception as exc:
        logger.error("Failed to extract text from '%s': %s", filename, exc)
        raise ValueError(f"Could not read PDF '{filename}': {exc}") from exc

    return documents


def extract_text_from_bytes(pdf_bytes: bytes, filename: str) -> list[Document]:
    """Convenience wrapper for in-memory PDF bytes (e.g. Streamlit uploads)."""
    return extract_text_from_pdf(BytesIO(pdf_bytes), filename)


def chunk_documents(
    documents: list[Document],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[Document]:
    """
    Split documents into smaller chunks while preserving source metadata.

    Page numbers are carried forward so citations remain accurate after splitting.
    """
    if not documents:
        return []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks = splitter.split_documents(documents)
    logger.info("Created %d chunks from %d page documents.", len(chunks), len(documents))
    return chunks


def process_pdf_files(
    uploaded_files: list[tuple[str, bytes]],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[Document]:
    """
    Process multiple uploaded PDF files end-to-end.

    Args:
        uploaded_files: List of (filename, raw_bytes) tuples.
        chunk_size: Maximum characters per chunk.
        chunk_overlap: Overlap between consecutive chunks.

    Returns:
        Chunked documents ready for embedding.
    """
    all_page_docs: list[Document] = []

    for filename, pdf_bytes in uploaded_files:
        page_docs = extract_text_from_bytes(pdf_bytes, filename)
        if not page_docs:
            logger.warning("No extractable text found in '%s'.", filename)
            continue
        all_page_docs.extend(page_docs)

    if not all_page_docs:
        raise ValueError(
            "No text could be extracted from the uploaded PDF(s). "
            "They may be scanned images or password-protected."
        )

    return chunk_documents(all_page_docs, chunk_size, chunk_overlap)