# LocalMacSearchRAG — Project Context

## Goal

Build a small, local-first semantic document finder for the Mac. A person
searches for a topic and receives likely document paths, relevance scores, and
short explanations of why they matched. The learning goal remains primary:
make every layer small enough to inspect, run, and recreate independently.

Project folder: `/Users/sumanthkolla/codebase/local-mac-search-rag`.

## Current Phase-1 Architecture

1. `catalog_index.py` scans `~/Documents/PD` recursively for `.txt`, `.md`,
   and text-based `.pdf` files.
2. Each readable source becomes one locally generated document card containing
   its filename, absolute path, topic, detailed summary, key concepts, and
   likely search terms. Before embedding, the stored card is deterministically
   prefixed with its filename and folder path, so those search terms never
   depend on the LLM including them.
3. Long files are reduced to section notes before the final card, so the local
   model is not sent an oversized prompt.
4. Chroma stores only those cards in the `document_catalog` collection; it
   does not store raw document content in this phase. Each record also stores
   a content hash and modification timestamp. The content hash is the cache
   comparison key; unchanged files reuse their existing card and embedding.
   The current card format is version 2, which deterministically includes the
   filename and folder path in the embedding text.
5. `finder.py` embeds the user's query with `nomic-embed-text` and retrieves
   matching cards. It makes no LLM call while searching.

Phase 1 is for finding documents by topic, filename, or folder path. Exact
buried-detail search using raw chunks is intentionally deferred to phase 2.

## Commands

Activate the existing environment first:

```bash
source .venv/bin/activate
```

Build or rebuild the catalogue explicitly:

```bash
python catalog_index.py
```

During card creation, the terminal prints `Card current/total: filename (elapsed)`
before each local-model call. If a run needs to be stopped, `Ctrl-C` interrupts
the current model request before Chroma is replaced; rerun the command to start
the catalogue build again.

Search once from the command line:

```bash
python finder.py "tax documents"
```

Or start the interactive finder:

```bash
python finder.py
```

The finder returns up to five unique paths. It still shows closest matches
when the best relevance score is below `0.50`, but labels them low confidence.
If the catalogue is missing, run `python catalog_index.py` first.

## Local Models and Privacy

- Embeddings: `nomic-embed-text` (768 dimensions) through local Ollama.
- Card generation: `llama3.2:3b` through local Ollama during indexing only.
- Vector store: local ChromaDB in `chroma_db/`.
- Source files are read but never modified or uploaded. The stored catalogue
  contains generated cards and file metadata, not raw source content.

Ollama must be running for indexing and searching:

```bash
ollama serve
```

## Source Rules

- Folder: `~/Documents/PD` and all its subfolders only.
- Formats: `.txt`, `.md`, and text-based `.pdf`.
- Hidden, unsupported, oversized, empty, corrupted, encrypted, and
  unsuccessfully summarized files are skipped or reported without aborting
  the rest of an index run.
- The first catalogue build intentionally removes the earlier `mac_documents`
  raw-chunk collection and creates `document_catalog`; later runs synchronize
  only new, changed, and deleted files.

## Verification and Learning Exercise

Automated tests use fake LLM/vector-store boundaries; they do not read
personal files, start Ollama, or create a persistent Chroma database.

```bash
./.venv/bin/python -m unittest discover -s tests -v
```

After the automated suite is green, run this manual learning exercise:

```bash
python catalog_index.py
python finder.py "a topic from a known document"
python finder.py "unrelated topic"
```

The first finder query should place a known path near the top. The unrelated
query may still return close paths, but should display the low-confidence
warning when its best score is below the threshold. Observe that indexing calls
the local chat model once per file to make cards, whereas each finder search
uses only embeddings plus Chroma retrieval.

## Verified Local Run

- The catalogue was built from `~/Documents/PD`, and finder searches returned
  usable file-path results.
- A second unchanged indexing run loaded 146 files and reported:

  ```text
  Indexed: 0  Unchanged: 146  Removed: 0
  ```

  This confirms the local content-hash cache skipped all LLM card generation
  and embedding work for unchanged files.

## Setup Facts

- Mac: Apple-silicon MacBook Air with 16 GB memory.
- Python: 3.14.6 in `.venv`.
- Ollama: verified with `nomic-embed-text` and `llama3.2:3b` installed.
- Git: repository initialized on `main`.

## Compact-Chat Handoff

- Date: 2026-10-08.
- Current Git commit: `1283332` on `main`, synchronized with `origin/main`.
- Last automated verification: 23 tests passed with
  `./.venv/bin/python -m unittest discover -s tests -v`.
- The real `PD` catalogue has 146 unchanged files on the verified second run.
- If the current Chroma records predate card format version 2, the next index
  run will refresh them once so filename and folder-path text becomes part of
  their embeddings; later unchanged runs resume cache reuse.
