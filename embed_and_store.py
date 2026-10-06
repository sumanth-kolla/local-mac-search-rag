"""
Milestone 4 — Embed chunks and store in ChromaDB.

Pipeline:
  1. Load .txt and .md files from sample_data/
  2. Split into chunks (RecursiveCharacterTextSplitter)
  3. Embed each chunk with nomic-embed-text via Ollama
  4. Store vectors + text + metadata in a local ChromaDB collection
  5. Run two test queries to verify retrieval works

The database is written to ./chroma_db/ and persists across runs.
Run with: python embed_and_store.py

IMPORTANT: Ollama must be running before you execute this script.
           Start it with: ollama serve   (if not already running)
"""

from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

# ── Settings ──────────────────────────────────────────────────────────────────

SAMPLE_DIR = Path(__file__).parent / "sample_data"
CHROMA_DIR = Path(__file__).parent / "chroma_db"
COLLECTION  = "sample_corpus"

EMBEDDING_MODEL = "nomic-embed-text"   # must be pulled in Ollama
CHUNK_SIZE      = 400
CHUNK_OVERLAP   = 80

SUPPORTED_EXTENSIONS = {".txt", ".md"}

# ── Step 1: Load ──────────────────────────────────────────────────────────────

def load_documents(folder: Path) -> list[Document]:
    docs = []
    for path in sorted(folder.iterdir()):
        if path.suffix not in SUPPORTED_EXTENSIONS:
            continue
        text = path.read_text(encoding="utf-8")
        docs.append(Document(page_content=text, metadata={"source": str(path)}))
    return docs

# ── Step 2: Split ─────────────────────────────────────────────────────────────

def split_documents(docs: list[Document]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", " ", ""],
    )
    return splitter.split_documents(docs)

# ── Step 3 & 4: Embed + Store ─────────────────────────────────────────────────

def build_vectorstore(chunks: list[Document]) -> Chroma:
    print(f"  Embedding model : {EMBEDDING_MODEL}")
    print(f"  Chunks to embed : {len(chunks)}")
    print(f"  Persisting to   : {CHROMA_DIR}/\n")

    embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)

    # Chroma.from_documents embeds every chunk and writes to disk.
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=COLLECTION,
        persist_directory=str(CHROMA_DIR),
    )
    return vectorstore

# ── Step 5: Test retrieval ────────────────────────────────────────────────────

TEST_QUERIES = [
    "what drinks are made with espresso?",
    "how far is the Sun from Earth?",
    "which apple varieties exist?",
]

def test_retrieval(vectorstore: Chroma) -> None:
    print("=" * 60)
    print("Test retrieval\n")

    retriever = vectorstore.as_retriever(search_kwargs={"k": 2})

    for query in TEST_QUERIES:
        print(f"Q: {query}")
        results = retriever.invoke(query)
        for rank, doc in enumerate(results, start=1):
            source = Path(doc.metadata["source"]).name
            preview = doc.page_content[:120].replace("\n", " ")
            print(f"  [{rank}] ({source})  {preview}...")
        print()

# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("── Step 1: Load ──────────────────────────────────────────")
    docs = load_documents(SAMPLE_DIR)
    print(f"  Loaded {len(docs)} document(s)\n")

    print("── Step 2: Split ─────────────────────────────────────────")
    chunks = split_documents(docs)
    print(f"  Split into {len(chunks)} chunk(s)\n")

    print("── Step 3 & 4: Embed + Store ─────────────────────────────")
    vectorstore = build_vectorstore(chunks)
    print(f"  ✓ {len(chunks)} chunks stored in ChromaDB\n")

    test_retrieval(vectorstore)


if __name__ == "__main__":
    main()
