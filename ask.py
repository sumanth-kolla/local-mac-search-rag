"""
Milestone 5 — Generate grounded, cited answers.

Full RAG loop:
  1. Load the ChromaDB vectorstore built in milestone 4
  2. Embed the question with nomic-embed-text
  3. Retrieve the k most relevant chunks
  4. Build a prompt: system instructions + context chunks + question
  5. Send to llama3.2:3b and stream the answer
  6. Print citations (source file + chunk preview)

Run with: python ask.py
IMPORTANT: Ollama must be running (ollama serve).
"""

from pathlib import Path

from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings, OllamaLLM

# ── Settings ──────────────────────────────────────────────────────────────────

CHROMA_DIR      = Path(__file__).parent / "chroma_db"
COLLECTION      = "sample_corpus"
EMBEDDING_MODEL = "nomic-embed-text"
CHAT_MODEL      = "llama3.2:3b"
TOP_K           = 3   # number of chunks to retrieve per question

# ── Prompt template ───────────────────────────────────────────────────────────
#
# This is the "Augment" step: we slot the retrieved context and the user's
# question into a template before sending anything to the LLM.
# The instruction "ONLY the context below" is what prevents hallucination.

PROMPT_TEMPLATE = """\
You are a helpful assistant. Answer the question using ONLY the context \
provided below. If the answer cannot be found in the context, respond \
with exactly: "I don't know — the documents don't cover this."

Context:
{context}

Question: {question}

Answer:"""

# ── Load vectorstore ──────────────────────────────────────────────────────────

def load_vectorstore() -> Chroma:
    embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)
    return Chroma(
        collection_name=COLLECTION,
        embedding_function=embeddings,
        persist_directory=str(CHROMA_DIR),
    )

# ── RAG pipeline ──────────────────────────────────────────────────────────────

def ask(question: str, vectorstore: Chroma) -> None:
    # 1. Retrieve relevant chunks
    retriever = vectorstore.as_retriever(search_kwargs={"k": TOP_K})
    chunks = retriever.invoke(question)

    # 2. Build context string — number each chunk so the LLM can reference them
    context_parts = []
    for i, chunk in enumerate(chunks, start=1):
        source = Path(chunk.metadata["source"]).name
        context_parts.append(f"[{i}] (source: {source})\n{chunk.page_content}")
    context = "\n\n".join(context_parts)

    # 3. Fill in the prompt template
    prompt = PROMPT_TEMPLATE.format(context=context, question=question)

    # 4. Send to LLM and print the answer
    llm = OllamaLLM(model=CHAT_MODEL)
    print(f"\nQ: {question}")
    print("─" * 60)
    print(llm.invoke(prompt))

    # 5. Print citations
    print("\n── Sources ──────────────────────────────────────────────")
    for i, chunk in enumerate(chunks, start=1):
        source = Path(chunk.metadata["source"]).name
        preview = chunk.page_content[:80].replace("\n", " ")
        print(f"  [{i}] {source}: {preview}...")
    print()

# ── Main ──────────────────────────────────────────────────────────────────────

TEST_QUESTIONS = [
    "what drinks are made with espresso?",
    "how long does light take to travel from the Sun to Earth?",
    "which apple varieties exist?",
    "what is the weather like on Mars?",   # not in our docs — should say I don't know
]

def main():
    print("Loading vectorstore...")
    vectorstore = load_vectorstore()
    print(f"✓ Connected to ChromaDB collection '{COLLECTION}'\n")
    print("=" * 60)

    for question in TEST_QUESTIONS:
        ask(question, vectorstore)
        print("=" * 60)


if __name__ == "__main__":
    main()
