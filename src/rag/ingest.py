
"""Extract, chunk, embed, and index maintenance PDFs."""

import hashlib
from pathlib import Path

from dotenv import load_dotenv
from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma


PROJECT_ROOT = Path(__file__).resolve().parents[2]

PDF_DIRECTORY = PROJECT_ROOT / "data" / "knowledge_base"
VECTOR_DIRECTORY = PROJECT_ROOT / "data" / "vector_store"

COLLECTION_NAME = "edgeops_maintenance"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150

load_dotenv(PROJECT_ROOT / ".env")


def load_pdf_documents():
    """Extract text and metadata from all PDFs."""

    pdf_files = sorted(PDF_DIRECTORY.glob("*.pdf"))

    if not pdf_files:
        raise FileNotFoundError(
            f"No PDF files found in {PDF_DIRECTORY}"
        )

    documents = []

    for pdf_path in pdf_files:
        print(f"Reading: {pdf_path.name}")

        reader = PdfReader(str(pdf_path))

        for page_number, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""

            if not text.strip():
                continue

            documents.append(
                Document(
                    page_content=text,
                    metadata={
                        "source": pdf_path.name,
                        "page": page_number,
                    },
                )
            )

    if not documents:
        raise ValueError(
            "No extractable text found in the PDF documents."
        )

    print(f"Extracted {len(documents)} non-empty pages.")

    return documents


def split_documents(documents):
    """Split extracted pages into overlapping text chunks."""

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks = splitter.split_documents(documents)

    for index, chunk in enumerate(chunks):
        chunk.metadata["chunk_index"] = index

    print(f"Created {len(chunks)} text chunks.")

    return chunks


def index_documents(chunks):
    """Store locally embedded chunks in persistent ChromaDB."""

    VECTOR_DIRECTORY.mkdir(parents=True, exist_ok=True)

    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        persist_directory=str(VECTOR_DIRECTORY),
    )

    ids = []

    for chunk in chunks:
        unique_text = (
            f"{chunk.metadata['source']}:"
            f"{chunk.metadata['page']}:"
            f"{chunk.metadata['chunk_index']}:"
            f"{chunk.page_content}"
        )

        ids.append(
            hashlib.sha256(
                unique_text.encode("utf-8")
            ).hexdigest()
        )

    # Upsert by deterministic IDs to avoid duplicate records
    # when the same PDFs are indexed again.
    batch_size = 64

    for start in range(0, len(chunks), batch_size):
        batch_chunks = chunks[start:start + batch_size]
        batch_ids = ids[start:start + batch_size]

        vector_store.add_documents(
            documents=batch_chunks,
            ids=batch_ids,
        )

        print(
            f"Indexed {min(start + batch_size, len(chunks))}"
            f"/{len(chunks)} chunks."
        )

    print("ChromaDB indexing completed.")

    return vector_store


def main():
    print("Starting EdgeOps AI PDF ingestion...")

    documents = load_pdf_documents()
    chunks = split_documents(documents)
    index_documents(chunks)

    print("\nKnowledge base created successfully!")
    print(f"PDF pages: {len(documents)}")
    print(f"Text chunks: {len(chunks)}")
    print(f"Vector database: {VECTOR_DIRECTORY}")


if __name__ == "__main__":
    main()
