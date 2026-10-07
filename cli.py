"""
Milestone 6 — Interactive CLI.

Wraps the full RAG pipeline (load vectorstore → retrieve → augment → generate)
in an interactive question loop. Type a question, get a cited answer. Repeat.

Run with: python cli.py
Exit with: quit  |  exit  |  Ctrl-C

IMPORTANT: Ollama must be running (ollama serve).
"""

import sys
from pathlib import Path

from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings, OllamaLLM

# ── Settings ──────────────────────────────────────────────────────────────────

CHROMA_DIR      = Path(__file__).parent / "chroma_db"
COLLECTION      = "mac_documents"   # built by index.py
EMBEDDING_MODEL = "nomic-embed-text"
CHAT_MODEL      = "llama3.2:3b"
TOP_K           = 3

PROMPT_TEMPLATE = """\
You are a helpful assistant. Answer the question using ONLY the context \
provided below. If the answer cannot be found in the context, respond \
with exactly: "I don't know — the documents don't cover this."

Context:
{context}

Question: {question}

Answer:"""

# ── Helpers ───────────────────────────────────────────────────────────────────

def load_vectorstore() -> Chroma:
    embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)
    return Chroma(
        collection_name=COLLECTION,
        embedding_function=embeddings,
        persist_directory=str(CHROMA_DIR),
    )


def answer(question: str, vectorstore: Chroma, llm: OllamaLLM) -> None:
    # Retrieve
    retriever = vectorstore.as_retriever(search_kwargs={"k": TOP_K})
    chunks = retriever.invoke(question)

    # Build context
    context_parts = []
    for i, chunk in enumerate(chunks, start=1):
        source = Path(chunk.metadata["source"]).name
        context_parts.append(f"[{i}] (source: {source})\n{chunk.page_content}")
    context = "\n\n".join(context_parts)

    # Generate
    prompt = PROMPT_TEMPLATE.format(context=context, question=question)
    response = llm.invoke(prompt)

    # Print answer
    print(f"\nAnswer: {response.strip()}")

    # Print citations
    print("\nSources:")
    seen = []
    for i, chunk in enumerate(chunks, start=1):
        source = Path(chunk.metadata["source"]).name
        # Show source only if it's actually useful (not repeated noise)
        note = "" if source not in seen else "  (same file)"
        print(f"  [{i}] {source}{note}")
        seen.append(source)
    print()


# ── Main loop ─────────────────────────────────────────────────────────────────

BANNER = """
╔══════════════════════════════════════════╗
║   LocalMacSearchRAG  •  llama3.2:3b    ║
║   Corpus: ~/Documents  ~/Desktop        ║
╚══════════════════════════════════════════╝
Type a question, or 'quit' to exit.
"""

EXIT_WORDS = {"quit", "exit", "q", "bye"}


def main() -> None:
    print(BANNER)

    # Fail fast if the database doesn't exist yet
    if not CHROMA_DIR.exists():
        print("ERROR: chroma_db/ not found.")
        print("Run  python embed_and_store.py  first to build the index.")
        sys.exit(1)

    print("Loading index...", end=" ", flush=True)
    vectorstore = load_vectorstore()
    llm = OllamaLLM(model=CHAT_MODEL)
    print("ready.\n")

    while True:
        try:
            question = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break

        if not question:
            continue
        if question.lower() in EXIT_WORDS:
            print("Goodbye.")
            break

        answer(question, vectorstore, llm)


if __name__ == "__main__":
    main()
