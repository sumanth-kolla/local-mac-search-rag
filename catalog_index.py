"""Build a local semantic catalogue with one generated card per document."""

from pathlib import Path

from langchain_core.documents import Document

from index import IndexReport


DIRECT_CARD_MAX_CHARS = 12_000
SECTION_MAX_CHARS = 6_000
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
        notes.append(llm.invoke(section_note_prompt(section, number)).strip())

    return llm.invoke(final_card_prompt(path, filename, "\n\n".join(notes))).strip()


def build_catalog_documents(
    documents: list[Document], llm, report: IndexReport
) -> list[Document]:
    """Return one card document per source that the local model can summarize."""
    cards = []
    for document in documents:
        path, filename = document_details(document)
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
