"""
Milestone 2 — Load a sample corpus.

Loads all .txt and .md files from sample_data/ and prints what each
Document object looks like.

Uses langchain_core.documents.Document directly (no langchain-community
dependency) — plain text and markdown files are just text, so Python's
built-in open() is all we need.

Run with: python examples/load_sample.py
"""

from pathlib import Path

from langchain_core.documents import Document

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "sample_data"

# File extensions we know how to load.
SUPPORTED_EXTENSIONS = {".txt", ".md"}


def load_documents(folder: Path) -> list:
    """Load all supported files from *folder* and return a flat list of Documents."""
    documents = []
    for path in sorted(folder.iterdir()):
        if path.suffix not in SUPPORTED_EXTENSIONS:
            print(f"  SKIP  {path.name}  (unsupported extension)")
            continue
        print(f"  LOAD  {path.name}")
        text = path.read_text(encoding="utf-8")
        doc = Document(page_content=text, metadata={"source": str(path)})
        documents.append(doc)
    return documents


def main():
    print(f"Loading documents from: {SAMPLE_DIR}\n")
    docs = load_documents(SAMPLE_DIR)

    print(f"\nLoaded {len(docs)} document(s).\n")
    print("=" * 60)

    for i, doc in enumerate(docs, start=1):
        print(f"\n--- Document {i} ---")
        print(f"source : {doc.metadata.get('source', 'unknown')}")
        print(f"type   : {type(doc).__name__}")
        print(f"chars  : {len(doc.page_content)}")
        print(f"content preview:\n{doc.page_content[:300]}")
        print()


if __name__ == "__main__":
    main()
