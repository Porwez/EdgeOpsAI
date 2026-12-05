
"""Retrieve relevant maintenance knowledge from ChromaDB."""

from pathlib import Path

from langchain_chroma import Chroma


PROJECT_ROOT = Path(__file__).resolve().parents[2]

VECTOR_DIRECTORY = PROJECT_ROOT / "data" / "vector_store"

COLLECTION_NAME = "edgeops_maintenance"


def get_vector_store():
    """Load the existing persistent ChromaDB collection."""

    if not VECTOR_DIRECTORY.exists():
        raise FileNotFoundError(
            "Vector database not found. Run src/rag/ingest.py first."
        )

    return Chroma(
        collection_name=COLLECTION_NAME,
        persist_directory=str(VECTOR_DIRECTORY),
    )


def retrieve_documents(query: str, k: int = 4):
    """Find the most relevant maintenance document chunks."""

    if not query or not query.strip():
        raise ValueError("Search query cannot be empty.")

    if k < 1:
        raise ValueError("k must be at least 1.")

    vector_store = get_vector_store()

    return vector_store.similarity_search(
        query=query,
        k=k,
    )


def format_retrieved_context(documents):
    """Format retrieved passages with their source information."""

    if not documents:
        return "No relevant maintenance information was found."

    context_parts = []

    for index, document in enumerate(documents, start=1):
        source = document.metadata.get("source", "Unknown")
        page = document.metadata.get("page", "Unknown")

        context_parts.append(
            f"[Source {index}: {source}, Page {page}]\n"
            f"{document.page_content}"
        )

    return "\n\n".join(context_parts)


def search_maintenance_knowledge(query: str, k: int = 4):
    """Search the maintenance knowledge base and return formatted results."""

    documents = retrieve_documents(query, k)

    return {
        "query": query,
        "results_count": len(documents),
        "context": format_retrieved_context(documents),
        "sources": [
            {
                "source": doc.metadata.get("source", "Unknown"),
                "page": doc.metadata.get("page", "Unknown"),
            }
            for doc in documents
        ],
    }
