"""
Milestone 7 — Index ~/Documents/PD.

Scans that folder recursively, loads supported file types, splits into
chunks, embeds with nomic-embed-text, and stores in ChromaDB.

Supported formats: .txt  .md  .pdf
Skipped always:    hidden files/dirs (starting with .)
                   files larger than MAX_FILE_BYTES

Run with:     python index.py
Re-index:     python index.py          (overwrites the existing collection)

IMPORTANT: Ollama must be running (ollama serve).
"""

import sys
from dataclasses import dataclass, field
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

# ── Settings ──────────────────────────────────────────────────────────────────

SCAN_DIRS = [
    Path.home() / "Documents" / "PD",
]

CHROMA_DIR      = Path(__file__).parent / "chroma_db"
COLLECTION      = "mac_documents"
EMBEDDING_MODEL = "nomic-embed-text"
CHUNK_SIZE      = 400
CHUNK_OVERLAP   = 80
MAX_FILE_BYTES  = 5 * 1024 * 1024   # skip files larger than 5 MB
BATCH_SIZE      = 100

SUPPORTED_EXTENSIONS = {".txt", ".md", ".pdf"}

# ── Report dataclass ──────────────────────────────────────────────────────────

@dataclass
class IndexReport:
    loaded:  list[Path] = field(default_factory=list)
    skipped: list[tuple[Path, str]] = field(default_factory=list)   # (path, reason)
    failed:  list[tuple[Path, str]] = field(default_factory=list)   # (path, error)
    chunks:  int = 0

# ── File loaders ──────────────────────────────────────────────────────────────

def load_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def load_pdf(path: Path) -> str:
    reader = PdfReader(str(path))
    pages = [page.extract_text() or "" for page in reader.pages]
    text = "\n\n".join(pages).strip()
    return text


LOADERS = {
    ".txt": load_text,
    ".md":  load_text,
    ".pdf": load_pdf,
}

# ── Scanner ───────────────────────────────────────────────────────────────────

def scan(folders: list[Path], report: IndexReport) -> list[Document]:
    """Walk folders, load supported files, return list of Documents."""
    docs: list[Document] = []

    for folder in folders:
        if not folder.exists():
            print(f"  WARNING: {folder} does not exist — skipping.")
            continue
        print(f"  Scanning {folder} ...")

        for path in sorted(folder.rglob("*")):
            # Skip directories and hidden files/dirs
            if path.is_dir():
                continue
            if any(part.startswith(".") for part in path.parts):
                report.skipped.append((path, "hidden"))
                continue

            # Skip unsupported extensions
            if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
                report.skipped.append((path, f"unsupported ({path.suffix or 'no ext'})"))
                continue

            # Skip oversized files
            size = path.stat().st_size
            if size > MAX_FILE_BYTES:
                mb = size / 1024 / 1024
                report.skipped.append((path, f"too large ({mb:.1f} MB)"))
                continue

            # Skip empty files
            if size == 0:
                report.skipped.append((path, "empty"))
                continue

            # Load the file
            loader = LOADERS[path.suffix.lower()]
            try:
                text = loader(path)
                if not text.strip():
                    report.skipped.append((path, "no extractable text"))
                    continue
                docs.append(Document(
                    page_content=text,
                    metadata={
                        "source": str(path),
                        "suffix": path.suffix.lower(),
                        "modified_at_ns": str(path.stat().st_mtime_ns),
                    },
                ))
                report.loaded.append(path)
            except Exception as exc:
                report.failed.append((path, str(exc)))

    return docs

# ── Text quality filter ──────────────────────────────────────────────────────

MIN_PRINTABLE_RATIO = 0.85   # chunks below this fraction are likely garbled PDF

def is_readable_text(text: str) -> bool:
    """Return True if text is mostly human-readable, not binary garbage."""
    if not text or len(text) < 10:
        return False
    printable = sum(1 for c in text if c.isprintable() or c in '\n\r\t')
    return (printable / len(text)) >= MIN_PRINTABLE_RATIO


# ── Split ─────────────────────────────────────────────────────────────────────

def split_documents(docs: list[Document]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", " ", ""],
    )
    all_chunks = splitter.split_documents(docs)
    # Drop chunks that are garbled (e.g. from corrupted PDFs)
    clean = [c for c in all_chunks if is_readable_text(c.page_content)]
    dropped = len(all_chunks) - len(clean)
    if dropped:
        print(f"  Dropped {dropped} garbled chunk(s) (corrupted PDF content)")
    return clean

def batch_documents(documents: list[Document], batch_size: int):
    for start in range(0, len(documents), batch_size):
        yield documents[start:start + batch_size]


def store_documents_in_batches(vectorstore, documents: list[Document], batch_size: int) -> None:
    total_batches = (len(documents) + batch_size - 1) // batch_size

    for batch_number, batch in enumerate(
        batch_documents(documents, batch_size), start=1
    ):
        print(
            f"  Embedding and storing batch {batch_number}/{total_batches} "
            f"({len(batch)} chunks)..."
        )
        vectorstore.add_documents(batch)


# ── Embed + store ─────────────────────────────────────────────────────────────

def build_vectorstore(chunks: list[Document]) -> None:
    print(f"\n  Embedding {len(chunks)} chunks with {EMBEDDING_MODEL}...")
    print(f"  This may take a few minutes depending on your document count.\n")

    embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)

    # Delete the old collection if it exists so we get a clean rebuild.
    existing = Chroma(
        collection_name=COLLECTION,
        embedding_function=embeddings,
        persist_directory=str(CHROMA_DIR),
    )
    existing.delete_collection()

    # Create a fresh collection, then add manageable batches.
    vectorstore = Chroma(
        collection_name=COLLECTION,
        embedding_function=embeddings,
        persist_directory=str(CHROMA_DIR),
    )
    store_documents_in_batches(vectorstore, chunks, BATCH_SIZE)

# ── Main ──────────────────────────────────────────────────────────────────────

def print_report(report: IndexReport) -> None:
    print("\n── Index Report ──────────────────────────────────────────")
    print(f"  Files loaded  : {len(report.loaded)}")
    print(f"  Chunks created: {report.chunks}")
    print(f"  Files skipped : {len(report.skipped)}")
    print(f"  Files failed  : {len(report.failed)}")

    if report.failed:
        print("\n  Failed files (check these manually):")
        for path, err in report.failed:
            print(f"    ✗ {path.name}: {err}")

    # Show skipped summary by reason (not every file — could be hundreds)
    if report.skipped:
        from collections import Counter
        reasons = Counter(reason for _, reason in report.skipped)
        print("\n  Skipped breakdown:")
        for reason, count in reasons.most_common():
            print(f"    {count:>4}  {reason}")


def main() -> None:
    print("\n── Step 1: Scan ──────────────────────────────────────────")
    report = IndexReport()
    docs = scan(SCAN_DIRS, report)

    if not docs:
        print("\nNo documents found to index. Check that ~/Documents/PD "
              "contains .txt, .md, or .pdf files.")
        sys.exit(1)

    print(f"\n  Loaded {len(docs)} file(s) successfully.")

    print("\n── Step 2: Split ─────────────────────────────────────────")
    chunks = split_documents(docs)
    report.chunks = len(chunks)
    print(f"  {len(docs)} document(s) → {len(chunks)} chunk(s)")

    print("\n── Step 3: Embed + Store ─────────────────────────────────")
    build_vectorstore(chunks)
    print(f"  ✓ {len(chunks)} chunks stored in collection '{COLLECTION}'")

    print_report(report)
    print(f"\n  Run  python cli.py  to query your documents.\n")


if __name__ == "__main__":
    main()
