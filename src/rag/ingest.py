"""RAG ingestion pipeline — load, chunk, embed, and persist to ChromaDB."""
from __future__ import annotations

import os
from pathlib import Path

import chromadb
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings

from src.core.config import get_settings
from src.utils.helpers import get_logger

logger = get_logger(__name__)
settings = get_settings()

# Maps each knowledge-base filename prefix to its agent category.
# Used to add `category` metadata to every chunk at ingest time, enabling
# category-filtered retrieval so each agent only searches its own domain.
CATEGORY_MAP: dict[str, str] = {
    "01_": "education", "02_": "education", "03_": "education",
    "04_": "education", "06_": "education", "07_": "education",
    "11_": "education", "15_": "education", "35_": "education",
    "36_": "education", "41_": "education", "48_": "education",
    "49_": "education",
    "05_": "portfolio", "10_": "portfolio", "17_": "portfolio",
    "18_": "portfolio", "20_": "portfolio", "27_": "portfolio",
    "29_": "portfolio", "30_": "portfolio", "31_": "portfolio",
    "33_": "portfolio", "42_": "portfolio", "44_": "portfolio",
    "13_": "market",  "14_": "market",  "16_": "market",
    "19_": "market",  "25_": "market",  "26_": "market",
    "28_": "market",  "34_": "market",  "45_": "market",
    "47_": "market",
    "08_": "tax", "09_": "tax", "22_": "tax", "23_": "tax",
    "37_": "tax", "39_": "tax", "46_": "tax",
    "12_": "planning", "21_": "planning", "24_": "planning",
    "32_": "planning", "38_": "planning", "40_": "planning",
    "43_": "planning", "50_": "planning",
}


def _get_category(filename: str) -> str:
    """Return the agent category for a given knowledge-base filename."""
    basename = os.path.basename(filename)
    for prefix, category in CATEGORY_MAP.items():
        if basename.startswith(prefix):
            return category
    return "education"  # safe default


def _get_embedding_function() -> HuggingFaceEmbeddings:
    """Load the local sentence-transformers embedding model."""
    return HuggingFaceEmbeddings(
        model_name=settings.embedding_model,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def _get_chroma_client() -> chromadb.PersistentClient:
    persist_dir = settings.chroma_persist_dir
    Path(persist_dir).mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=persist_dir)


def load_documents() -> list:
    """Load all .md and .txt files from the knowledge base directory."""
    kb_dir = settings.knowledge_base_dir
    if not Path(kb_dir).exists():
        logger.warning("Knowledge base directory not found: %s", kb_dir)
        return []

    loader = DirectoryLoader(
        kb_dir,
        glob="**/*.md",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
        show_progress=False,
    )
    docs = loader.load()
    logger.info("Loaded %d documents from knowledge base.", len(docs))
    return docs


def chunk_documents(docs: list) -> list:
    """Split documents into smaller chunks."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.rag_chunk_size,
        chunk_overlap=settings.rag_chunk_overlap,
        separators=["\n## ", "\n### ", "\n\n", "\n", " ", ""],
    )
    chunks = splitter.split_documents(docs)
    logger.info("Split into %d chunks.", len(chunks))
    return chunks


def build_vector_store(force_rebuild: bool = False) -> chromadb.Collection:
    """
    Build (or load) the ChromaDB vector store from the knowledge base.
    Returns the ChromaDB collection.
    """
    client = _get_chroma_client()
    collection_name = settings.chroma_collection

    # Check if collection already exists and is populated
    existing = [c.name for c in client.list_collections()]
    if collection_name in existing and not force_rebuild:
        collection = client.get_collection(collection_name)
        if collection.count() > 0:
            logger.info(
                "Loaded existing ChromaDB collection '%s' with %d chunks.",
                collection_name,
                collection.count(),
            )
            return collection
        else:
            client.delete_collection(collection_name)

    # Build from scratch
    logger.info("Building ChromaDB collection '%s'...", collection_name)
    docs = load_documents()
    if not docs:
        logger.error("No documents found — cannot build vector store.")
        # Return empty collection so app can still run
        return client.get_or_create_collection(collection_name)

    chunks = chunk_documents(docs)
    embedder = _get_embedding_function()

    collection = client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )

    # Embed and add in batches of 100
    batch_size = 100
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i : i + batch_size]
        texts = [c.page_content for c in batch]
        metadatas = [
            {
                "source": os.path.basename(c.metadata.get("source", "unknown")),
                "chunk_index": i + j,
                "category": _get_category(c.metadata.get("source", "")),
            }
            for j, c in enumerate(batch)
        ]
        ids = [f"chunk_{i + j}" for j in range(len(batch))]
        embeddings = embedder.embed_documents(texts)
        collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas,
        )

    logger.info("Successfully indexed %d chunks into ChromaDB.", len(chunks))
    return collection


def get_or_build_collection() -> chromadb.Collection:
    """Get existing collection or build if not present."""
    return build_vector_store(force_rebuild=False)


if __name__ == "__main__":
    """Run directly to (re)build the vector store."""
    import sys

    force = "--force" in sys.argv
    collection = build_vector_store(force_rebuild=force)
    print(f"Collection '{settings.chroma_collection}' ready with {collection.count()} chunks.")
