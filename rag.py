import os
import sys
from dotenv import load_dotenv
from pypdf import PdfReader
import chromadb
from chromadb.utils.embedding_functions import (
    DefaultEmbeddingFunction,
    SentenceTransformerEmbeddingFunction,
)

load_dotenv()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_FOLDER = os.getenv("CHROMA_DB_DIR", os.path.join(BASE_DIR, "chroma_db"))
COLLECTION_NAME = "legal_tax_gst"
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

# Map subfolder names to canonical domain tags
DOMAIN_SUBFOLDERS = {
    "tax": "tax",
    "income_tax": "tax",
    "gst": "gst",
}


def resolve_docs_dir() -> str:
    """Resolve the legal documents root directory."""
    primary = os.path.join(BASE_DIR, "data", "document")
    fallback = os.path.join(BASE_DIR, "Legal_data", "documents")

    env_dir = os.getenv("DOCS_DIR")
    if env_dir:
        resolved = env_dir if os.path.isabs(env_dir) else os.path.join(BASE_DIR, env_dir)
        if os.path.isdir(resolved):
            return resolved

    if os.path.isdir(primary):
        return primary
    if os.path.isdir(fallback):
        return fallback
    return primary


def get_embedding_function():
    """Return a local open-source embedding function with zero OpenAI dependency.

    Uses ChromaDB's fast local ONNX all-MiniLM-L6-v2 by default to avoid
    heavy torch/transformers startup overhead, unless USE_SENTENCE_TRANSFORMERS=1.
    """
    if os.getenv("USE_SENTENCE_TRANSFORMERS", "").lower() in ("1", "true", "yes"):
        try:
            import sentence_transformers  # noqa: F401

            return SentenceTransformerEmbeddingFunction(model_name=EMBEDDING_MODEL)
        except ImportError:
            pass
    return DefaultEmbeddingFunction()


_chroma_client = None
_embedding_function = None


def get_chroma_client():
    """Return a lazily initialized persistent ChromaDB client."""
    global _chroma_client
    if _chroma_client is None:
        _chroma_client = chromadb.PersistentClient(path=DB_FOLDER)
    return _chroma_client


def get_collection():
    """Get or create the ChromaDB collection for Tax & GST legal documents."""
    global _embedding_function
    if _embedding_function is None:
        _embedding_function = get_embedding_function()
    client = get_chroma_client()
    try:
        return client.get_or_create_collection(
            name=COLLECTION_NAME,
            embedding_function=_embedding_function,
        )
    except ValueError as err:
        if "Embedding function conflict" in str(err):
            _embedding_function = DefaultEmbeddingFunction()
            return client.get_or_create_collection(
                name=COLLECTION_NAME,
                embedding_function=_embedding_function,
            )
        raise


def _chunk_text(text: str, chunk_size: int = 1200, overlap: int = 200) -> list[str]:
    """Split text into overlapping character chunks."""
    cleaned = " ".join(text.split())
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks = []
    start = 0
    step = max(1, chunk_size - overlap)
    while start < len(cleaned):
        end = start + chunk_size
        chunks.append(cleaned[start:end])
        if end >= len(cleaned):
            break
        start += step
    return chunks


def ingest_documents(collection=None) -> int:
    """Load PDFs from tax and gst subfolders and index them with metadata."""
    if collection is None:
        collection = get_collection()

    docs_dir = resolve_docs_dir()
    if not os.path.isdir(docs_dir):
        raise FileNotFoundError(
            f"Documents directory not found: {docs_dir}. "
            "Expected subfolders 'tax' and 'gst' under data/document/ (or Legal_data/documents/)."
        )

    documents: list[str] = []
    metadatas: list[dict] = []
    ids: list[str] = []
    chunk_counter = 0

    for entry in sorted(os.listdir(docs_dir)):
        subfolder = os.path.join(docs_dir, entry)
        if not os.path.isdir(subfolder):
            continue

        domain = DOMAIN_SUBFOLDERS.get(entry.lower())
        if domain is None:
            continue

        for filename in sorted(os.listdir(subfolder)):
            if not filename.lower().endswith(".pdf"):
                continue

            pdf_path = os.path.join(subfolder, filename)
            print(f"[{domain.upper()}] Reading {filename}...", flush=True)
            reader = PdfReader(pdf_path)
            total_pages = len(reader.pages)
            for page_idx, page in enumerate(reader.pages, start=1):
                page_text = page.extract_text() or ""
                for chunk in _chunk_text(page_text):
                    documents.append(chunk)
                    metadatas.append(
                        {
                            "domain": domain,
                            "source": filename,
                            "page": page_idx,
                        }
                    )
                    ids.append(f"{domain}_{filename}_{page_idx}_{chunk_counter}")
                    chunk_counter += 1
            print(f"[{domain.upper()}] Extracted {total_pages} pages from {filename} (total chunks: {len(documents)})", flush=True)

    if not documents:
        return 0

    batch_size = 200
    total_batches = (len(documents) + batch_size - 1) // batch_size
    for batch_num, i in enumerate(range(0, len(documents), batch_size), start=1):
        print(f"Embedding & indexing batch {batch_num}/{total_batches}...", flush=True)
        collection.add(
            documents=documents[i : i + batch_size],
            metadatas=metadatas[i : i + batch_size],
            ids=ids[i : i + batch_size],
        )

    return len(documents)


def reindex_documents() -> int:
    """Drop and rebuild the ChromaDB collection from disk."""
    try:
        get_chroma_client().delete_collection(name=COLLECTION_NAME)
    except Exception:
        pass
    col = get_collection()
    return ingest_documents(col)


def ensure_indexed() -> None:
    """Ensure the collection has documents indexed if the docs directory exists."""
    col = get_collection()
    if col.count() == 0 and os.path.isdir(resolve_docs_dir()):
        ingest_documents(col)


def search_documents(query: str, domain: str = "all", n_results: int = 5, max_chars: int = 800) -> str:
    """Query the legal vector store, optionally filtered by domain ('tax', 'gst', or 'all')."""
    col = get_collection()
    if col.count() == 0:
        return "No legal documents are currently indexed. Please run `python rag.py --reindex` first."

    normalized = domain.strip().lower()
    query_kwargs: dict = {"query_texts": [query], "n_results": n_results}
    if normalized in ("tax", "gst"):
        query_kwargs["where"] = {"domain": normalized}

    results = col.query(**query_kwargs)
    docs = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]

    if not docs:
        return f"No relevant passages found in the '{normalized}' legal documents."

    formatted = []
    for doc, meta in zip(docs, metas):
        doc_domain = str(meta.get("domain", "unknown")).upper()
        source = meta.get("source", "unknown")
        page = meta.get("page", "?")
        snippet = doc[:max_chars] + ("..." if max_chars and len(doc) > max_chars else "")
        formatted.append(f"[Domain: {doc_domain} | Source: {source} | Page: {page}]\n{snippet}")

    return "\n\n---\n\n".join(formatted)


def get_indexed_sources() -> dict[str, list[str]]:
    """Return indexed PDF filenames grouped by domain."""
    sources: dict[str, set[str]] = {"tax": set(), "gst": set()}
    col = get_collection()
    if col.count() > 0:
        data = col.get(include=["metadatas"])
        for meta in data.get("metadatas") or []:
            domain = meta.get("domain")
            source = meta.get("source")
            if domain in sources and source:
                sources[domain].add(source)
    return {k: sorted(v) for k, v in sources.items()}


if __name__ == "__main__":
    if "--reindex" in sys.argv:
        count = reindex_documents()
        print(f"Re-indexed {count} chunks from {resolve_docs_dir()} into '{COLLECTION_NAME}'.")
    else:
        col = get_collection()
        if col.count() == 0:
            count = ingest_documents(col)
            print(f"Indexed {count} chunks from {resolve_docs_dir()} into '{COLLECTION_NAME}'.")
        else:
            print(f"Collection '{COLLECTION_NAME}' already has {col.count()} chunks. Use --reindex to rebuild.")
