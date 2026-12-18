# local-mac-search-rag

A local-first semantic document finder for macOS. Search by topic ("tax documents", "lease renewal") and get back the most likely file paths, relevance scores, and a short note on why each one matched.

Everything runs on your own machine. Embeddings, summaries, and the vector store are all local, and no document content leaves the Mac.

## How it works

```
                 indexing (once per new or changed file)
 ~/Documents/PD ──► read .txt / .md / .pdf ──► llama3.2:3b writes a "document card"
                                                (topic, summary, key concepts, search terms)
                                                         │
                                                         ▼
                                     nomic-embed-text ──► ChromaDB (document_catalog)
                                                         ▲
                 search (no LLM call)                    │
 "tax documents" ──► nomic-embed-text ──► top-5 nearest cards ──► paths + scores
```

- **Document cards, not raw chunks.** Each file is summarized into one card, prefixed with its filename and folder path, and only the card is embedded. This keeps the index small and means searches match on what a document is about, not on stray sentences.
- **Incremental sync.** Each record stores a SHA-256 content hash. Reindexing skips unchanged files, regenerates changed ones, and removes deleted ones. On a 146-file folder, a second run reported `Indexed: 0  Unchanged: 146  Removed: 0`, with no LLM or embedding calls.
- **Long files** are first reduced to section notes, so the local model never gets an oversized prompt.
- **Fast search.** A query costs one embedding plus a Chroma lookup. Results below a `0.50` relevance score are still shown but labeled low confidence.
- **Robust indexing.** Hidden, empty, oversized, encrypted, corrupted, or unsummarizable files are skipped and reported without aborting the run. `Ctrl-C` stops cleanly before the store is replaced.

## Stack

Python 3.14 · LangChain · Ollama (`llama3.2:3b`, `nomic-embed-text`) · ChromaDB · pypdf · unittest

## Getting started

Requirements: macOS (Apple silicon recommended), Python 3.14+, and [Ollama](https://ollama.com).

```bash
ollama pull llama3.2:3b
ollama pull nomic-embed-text
ollama serve

python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

Build the catalogue from `~/Documents/PD`, then search:

```bash
python catalog_index.py              # build or incrementally sync the index
python finder.py "tax documents"     # one-off search
python finder.py                     # interactive mode
```

## Tests

```bash
python -m unittest discover -s tests -v
```

The suite (23 tests) uses fake LLM and vector-store boundaries, so it never reads personal files, starts Ollama, or writes a persistent database.

## Project layout

| Path | Purpose |
|---|---|
| `catalog_index.py` | Scans the source folder, builds document cards, syncs ChromaDB |
| `finder.py` | Embeds a query and returns ranked file paths |
| `index.py` | Shared loading, splitting, and PDF helpers |
| `cli.py`, `ask.py` | Earlier chunk-based RAG question answering with citations |
| `visualize.py` | 3D scatter plot of stored embeddings |
| `examples/` | Step-by-step learning scripts (load, split, smoke test) using `sample_data/` |
| `PROJECT_CONTEXT.md` | Detailed design notes and source rules |

## Roadmap

- Phase 2: raw-chunk search for exact details buried inside documents
- Configurable source folders instead of a single fixed folder
