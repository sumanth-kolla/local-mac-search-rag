"""Find local documents by searching generated catalogue cards."""

import argparse
from pathlib import Path

import chromadb
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings


CHROMA_DIR = Path(__file__).parent / "chroma_db"
COLLECTION = "document_catalog"
EMBEDDING_MODEL = "nomic-embed-text"
TOP_K = 5
LOW_CONFIDENCE_THRESHOLD = 0.50
EXIT_WORDS = {"quit", "exit", "q", "bye"}


class CatalogUnavailable(Exception):
    """Raised when the local document catalogue has not been built."""


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Find documents on this Mac.")
    parser.add_argument("query", nargs="*", help="Words to search for")
    return parser.parse_args(argv)


def load_catalog() -> Chroma:
    if not CHROMA_DIR.exists():
        raise CatalogUnavailable()

    try:
        chromadb.PersistentClient(path=str(CHROMA_DIR)).get_collection(COLLECTION)
        return Chroma(
            collection_name=COLLECTION,
            embedding_function=OllamaEmbeddings(model=EMBEDDING_MODEL),
            persist_directory=str(CHROMA_DIR),
        )
    except (ValueError, chromadb.errors.ChromaError) as exc:
        raise CatalogUnavailable() from exc


def search_catalog(query: str, vectorstore, limit: int = TOP_K) -> list[tuple[object, float]]:
    if not query.strip():
        return []

    matches = vectorstore.similarity_search_with_relevance_scores(query, k=limit)
    ordered = sorted(matches, key=lambda match: match[1], reverse=True)
    seen_paths = set()
    unique_matches = []
    for document, score in ordered:
        path = document.metadata["path"]
        if path in seen_paths:
            continue
        seen_paths.add(path)
        unique_matches.append((document, score))
        if len(unique_matches) == limit:
            break
    return unique_matches


def preview_card(text: str, max_length: int = 240) -> str:
    cleaned = "".join(
        character if character.isprintable() else " " for character in text[:max_length]
    ).strip()
    return " ".join(cleaned.split())


def format_results(query: str, matches: list[tuple[object, float]]) -> str:
    if not matches:
        return f'No matching documents found for "{query}".'

    lines = [f'\nMatches for "{query}":']
    if matches[0][1] < LOW_CONFIDENCE_THRESHOLD:
        lines.append("Low-confidence matches — try a more specific search.")

    for rank, (document, score) in enumerate(matches, start=1):
        lines.extend([
            f"\n{rank}. Relevance: {score:.2f}",
            f"   Path: {document.metadata['path']}",
            f"   Why it matched: {preview_card(document.page_content)}",
        ])
    return "\n".join(lines)


def print_catalog_required() -> None:
    print("No local document catalogue is available.")
    print("Run  python catalog_index.py  first, then try your search again.")


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    try:
        vectorstore = load_catalog()
    except CatalogUnavailable:
        print_catalog_required()
        return

    one_shot_query = " ".join(args.query).strip()
    if args.query:
        if not one_shot_query:
            print("Enter one or more search words.")
            return
        print(format_results(one_shot_query, search_catalog(one_shot_query, vectorstore)))
        return

    print("Local document finder. Type a search, or 'quit' to exit.")
    while True:
        try:
            query = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            return

        if not query:
            continue
        if query.lower() in EXIT_WORDS:
            print("Goodbye.")
            return
        print(format_results(query, search_catalog(query, vectorstore)))


if __name__ == "__main__":
    main()
