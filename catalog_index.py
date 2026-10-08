"""Build a local semantic catalogue with one generated card per document."""

import sys
import time
from collections import Counter
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings, OllamaLLM

from index import (
    BATCH_SIZE,
    CHROMA_DIR,
    EMBEDDING_MODEL,
    SCAN_DIRS,
    IndexReport,
    scan,
    store_documents_in_batches,
)


DIRECT_CARD_MAX_CHARS = 12_000
SECTION_MAX_CHARS = 6_000
SECTION_NOTE_MAX_CHARS = 1_200
SECTION_NOTES_PER_REDUCTION = 6
SUMMARY_VERSION = 1


def document_details(document: Document) -> tuple[str, str]:
    path = document.metadata["source"]
    return path, Path(path).name


def final_card_prompt(path: str, filename: str, material: str) -> str:
    return f"""Create a 250-400 word final document card for semantic search.

Filename: {filename}
Absolute path: {path}

The card must include a topic/title, detailed summary, key concepts, and
likely search terms. Use the material below to describe the document, but do
not reproduce its raw contents verbatim.

Material:
{material}

Final document card:"""


def section_note_prompt(section: str, number: int) -> str:
    return f"""Create concise section notes for a later document summary.
Capture topics, facts, and likely search terms; do not quote the section.

Section {number}:
{section}

Section notes:"""


def reduce_notes_prompt(notes: str) -> str:
    return f"""Combine bounded notes into one concise note for a later document card.
Retain the main topics, facts, and likely search terms. Do not quote the notes.

Bounded notes:
{notes}

Combined note:"""


def bounded_note(note: str) -> str:
    return note.strip()[:SECTION_NOTE_MAX_CHARS]


def reduce_notes(notes: list[str], llm) -> str:
    """Recursively reduce notes so the final model prompt remains bounded."""
    while len(notes) > 1:
        reduced = []
        for start in range(0, len(notes), SECTION_NOTES_PER_REDUCTION):
            group = notes[start:start + SECTION_NOTES_PER_REDUCTION]
            reduced.append(bounded_note(llm.invoke(reduce_notes_prompt("\n\n".join(group)))))
        notes = reduced
    return notes[0]


def build_document_card(document: Document, llm) -> str:
    """Generate a single searchable card without placing raw source in Chroma."""
    path, filename = document_details(document)
    text = document.page_content

    if len(text) <= DIRECT_CARD_MAX_CHARS:
        return llm.invoke(final_card_prompt(path, filename, text)).strip()

    notes = []
    for start in range(0, len(text), SECTION_MAX_CHARS):
        section = text[start:start + SECTION_MAX_CHARS]
        number = start // SECTION_MAX_CHARS + 1
        notes.append(bounded_note(llm.invoke(section_note_prompt(section, number))))

    return llm.invoke(final_card_prompt(path, filename, reduce_notes(notes, llm))).strip()


def build_catalog_documents(
    documents: list[Document], llm, report: IndexReport, clock=time.monotonic
) -> list[Document]:
    """Return one card document per source that the local model can summarize."""
    cards = []
    started_at = clock()
    for number, document in enumerate(documents, start=1):
        path, filename = document_details(document)
        elapsed_seconds = clock() - started_at
        print(
            f"  Card {number}/{len(documents)}: {filename} ({elapsed_seconds:.1f}s)",
            flush=True,
        )
        try:
            card = build_document_card(document, llm)
        except Exception as exc:
            report.failed.append((Path(path), str(exc)))
            continue

        cards.append(
            Document(
                page_content=card,
                metadata={
                    "path": path,
                    "filename": filename,
                    "suffix": document.metadata["suffix"],
                    "summary_version": SUMMARY_VERSION,
                },
            )
        )
    return cards


def delete_collection(collection_name: str, embeddings, chroma_factory) -> None:
    try:
        chroma_factory(
            collection_name=collection_name,
            embedding_function=embeddings,
            persist_directory=str(CHROMA_DIR),
        ).delete_collection()
    except ValueError:
        pass


def build_catalog_vectorstore(cards: list[Document], embeddings, chroma_factory=Chroma) -> None:
    """Replace both phase-1 collections with a fresh document catalogue."""
    delete_collection("mac_documents", embeddings, chroma_factory)
    delete_collection("document_catalog", embeddings, chroma_factory)
    vectorstore = chroma_factory(
        collection_name="document_catalog",
        embedding_function=embeddings,
        persist_directory=str(CHROMA_DIR),
    )
    store_documents_in_batches(vectorstore, cards, BATCH_SIZE)


def print_catalog_report(report: IndexReport, card_count: int) -> None:
    print("\n── Catalogue Report ──────────────────────────────────────")
    print(f"  Files loaded : {len(report.loaded)}")
    print(f"  Cards stored : {card_count}")
    print(f"  Files skipped: {len(report.skipped)}")
    print(f"  Files failed : {len(report.failed)}")

    if report.failed:
        print("\n  Failed files (check these manually):")
        for path, error in report.failed:
            print(f"    ✗ {path.name}: {error}")

    if report.skipped:
        print("\n  Skipped breakdown:")
        for reason, count in Counter(reason for _, reason in report.skipped).most_common():
            print(f"    {count:>4}  {reason}")


def main() -> None:
    print("\n── Step 1: Scan ──────────────────────────────────────────")
    report = IndexReport()
    documents = scan(SCAN_DIRS, report)
    if not documents:
        print("\nNo readable documents found in ~/Documents or ~/Desktop.")
        sys.exit(1)

    print(f"\n  Loaded {len(documents)} file(s) successfully.")
    print("\n── Step 2: Create document cards ─────────────────────────")
    cards = build_catalog_documents(documents, OllamaLLM(model="llama3.2:3b"), report)
    print(f"  Created {len(cards)} document card(s).")

    if not cards:
        print_catalog_report(report, 0)
        print("\nNo document cards could be created; the existing catalogue was left unchanged.")
        sys.exit(1)

    print("\n── Step 3: Embed + Store ─────────────────────────────────")
    build_catalog_vectorstore(cards, OllamaEmbeddings(model=EMBEDDING_MODEL))
    print("  ✓ Cards stored in collection 'document_catalog'")

    print_catalog_report(report, len(cards))
    print('\n  Run  python finder.py "search text"  to find documents.\n')


if __name__ == "__main__":
    main()
