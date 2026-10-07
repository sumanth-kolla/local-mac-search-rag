# LocalMacSearchRAG — Project Context

## Goal

Build a small, local-first RAG application that searches supported content in the Mac `Documents` and `Desktop` folders. The real goal is learning: each step must be small enough to understand, run, inspect, and reproduce without assistance.

Project folder name: `local-mac-search-rag`.
Actual local project path: `/Users/sumanthkolla/codebase/local-mac-search-rag`.

## Collaboration Style

- The learner performs each setup action and code edit.
- The assistant explains the next small step, verifies reported output, and updates this file after each milestone.
- Do not batch-build the app. Verify each layer before adding the next one.
- Use test-first development for production code: write a focused failing test, observe the expected failure, implement the minimum code, then rerun it.

## Agreed v1 Scope

- Language and libraries: Python, LangChain building blocks, ChromaDB, Ollama, Streamlit.
- Sources: `~/Documents` and `~/Desktop` only.
- Initial supported formats: `.txt`, `.md`, and text-based `.pdf`.
- Privacy: all processing and persistent vector data stay on the Mac; source files are never modified or uploaded.
- Indexing: an explicit full rebuild started by the user. No background watcher or incremental updates in v1.
- Results: grounded answers with citations showing the source file path and page/chunk context where possible.
- Exclusions: OCR, images, scanned PDFs, office documents, mail/browser data, credentials, and cloud metadata.
- Interfaces: CLI first; Streamlit browser UI later, reusing exactly the same RAG service layer.

## Intended Architecture

1. Scan permitted folders and report skipped files.
2. Load text and retain source metadata.
3. Split documents into chunks.
4. Generate local embeddings with Ollama and persist chunks in Chroma.
5. Retrieve relevant chunks for a question.
6. Ask a local Ollama chat model using only retrieved context.
7. Display a cited answer through the CLI, then Streamlit.

## Model Defaults

- Embeddings: `nomic-embed-text` (configurable).
- Answers: `llama3.2:3b` initially (configurable); it is the fast 3B local baseline for first RAG experiments.
- Both model stages run locally in v1. A cloud LLM is a later, optional comparison exercise; it is not part of the initial build.

## Learning Milestones

1. Python project and Ollama setup; validate local embedding and chat calls.
2. Load a tiny known sample corpus.
3. Split and inspect chunks.
4. Store and retrieve chunks with Chroma.
5. Generate grounded, cited answers.
6. Add CLI workflows.
7. Index real folders with skip reporting.
8. Add Streamlit.
9. Experiment with chunking, retrieval settings, and models.

## Current Status

- Date: 2026-10-04
- Machine: Apple-silicon MacBook Air with 16 GB memory.
- Git repository: initialized in `/Users/sumanthkolla/codebase/local-mac-search-rag`.
- Python: 3.14.6 via Homebrew (`/opt/homebrew/bin/python3`). Python 3.13 is not installed; 3.14 proved compatible with all dependencies.
- Virtual environment: created at `.venv/`; activated with `source .venv/bin/activate`.
- Ollama: installed (`0.35.1`), running, APIs verified.
- Embedding model: `nomic-embed-text:latest` (274 MB) — returns 768-dimensional vectors.
- Chat model: `llama3.2:3b` (2.0 GB) — verified with `POST /api/chat`.
- Architecture decision: fully local for v1 — embeddings, ChromaDB, retrieval, and answer generation all on-device.
- Installed packages (all in `.venv`):
  - `chromadb==1.5.9` — installed first to verify Python 3.14 compatibility; succeeded without any build errors.
  - `langchain==1.4.3`, `langchain-community==0.4.2`, `langchain-ollama==1.1.0`, `langchain-text-splitters==1.1.3`
  - `pypdf==6.19.0`
- Project skeleton created: `src/mac_rag/__init__.py`, `tests/__init__.py`, `pyproject.toml`, `smoke_test.py`.
- Smoke test (`python smoke_test.py`): all 6 imports OK — environment is ready.
- Current milestone: 2 — **complete**.
- Loader: `load_sample.py` reads `.txt` and `.md` files using Python's built-in `open()` and wraps content in `langchain_core.documents.Document` objects directly — no `langchain-community` dependency needed for plain text.
- Deprecation note: `langchain-community` is being sunset; avoided it for file loading by using `langchain_core.documents.Document` directly.
- Sample corpus: 3 files in `sample_data/` (apple.txt 316 chars, coffee.txt 469 chars, solar_system.md 494 chars); all load correctly with source metadata.
- Milestone 4 complete: `embed_and_store.py` embeds 5 chunks with `nomic-embed-text`, stores in ChromaDB (`chroma_db/`). Retrieval verified for 3 queries.
- Milestone 5 complete: `ask.py` implements full RAG loop — retrieves top-3 chunks, builds grounded prompt, sends to `llama3.2:3b`, prints cited answer. All 4 test questions answered correctly, including Mars weather returning "I don't know" (hallucination prevention verified).
- `langchain-chroma==1.1.0` added as standalone integration package.
- `.gitignore` added covering `.venv/`, `__pycache__/`, `chroma_db/`, `.DS_Store`.
- Next milestone: 6 — interactive CLI so the user can type any question and get a cited answer in a loop.

## Verification Checklist

- Known sample text is retrieved for a matching query.
- Answers include usable citations.
- No-evidence questions do not invent answers.
- Bad or unsupported files are reported but do not abort an indexing run.
- CLI and Streamlit produce equivalent cited results.
