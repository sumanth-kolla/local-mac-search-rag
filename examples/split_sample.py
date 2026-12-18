"""
Milestone 3 — Split documents into chunks.

Loads the sample corpus, splits each Document into smaller chunks using
RecursiveCharacterTextSplitter, and prints every chunk so we can inspect
size, content, and boundaries.

Run with: python examples/split_sample.py
"""

from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

# ── Loader (same logic as load_sample.py) ────────────────────────────────────

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "sample_data"
SUPPORTED_EXTENSIONS = {".txt", ".md"}


def load_documents(folder: Path) -> list[Document]:
    documents = []
    for path in sorted(folder.iterdir()):
        if path.suffix not in SUPPORTED_EXTENSIONS:
            continue
        text = path.read_text(encoding="utf-8")
        documents.append(Document(page_content=text, metadata={"source": str(path)}))
    return documents


# ── Splitter settings ─────────────────────────────────────────────────────────

CHUNK_SIZE = 400     # max characters per chunk
CHUNK_OVERLAP = 80   # characters shared with the previous chunk


def split_documents(docs: list[Document]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        # Try to split on paragraph breaks first, then newlines, then spaces.
        separators=["\n\n", "\n", " ", ""],
    )
    return splitter.split_documents(docs)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    docs = load_documents(SAMPLE_DIR)
    print(f"Loaded {len(docs)} document(s) from {SAMPLE_DIR}\n")

    chunks = split_documents(docs)
    print(f"Split into {len(chunks)} chunk(s) "
          f"(chunk_size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP})\n")
    print("=" * 60)

    for i, chunk in enumerate(chunks, start=1):
        source = Path(chunk.metadata["source"]).name
        print(f"\n--- Chunk {i} | {source} | {len(chunk.page_content)} chars ---")
        print(chunk.page_content)

    print("\n" + "=" * 60)
    sizes = [len(c.page_content) for c in chunks]
    print(f"Chunk sizes: min={min(sizes)}  max={max(sizes)}  "
          f"avg={sum(sizes) // len(sizes)}")


if __name__ == "__main__":
    main()
