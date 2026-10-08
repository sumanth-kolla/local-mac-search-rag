# Local Document Catalogue Design

## Goal

Turn LocalMacSearchRAG into a local semantic document finder. A person enters
search text and receives ranked document paths, relevance scores, and a short
explanation of why each file matched. It does not generate an answer from the
documents in phase 1.

## Phase 1 Scope

- Continue scanning `~/Documents` and `~/Desktop` for `.txt`, `.md`, and
  text-based `.pdf` files.
- Build one searchable catalogue record per readable file.
- Generate one structured, 250--400 word document card locally with
  `llama3.2:3b`.
- Embed the final card with `nomic-embed-text` and store it locally in Chroma.
- Search by document topic, filename, or folder path.
- Return up to five unique files, with rank, normalized relevance score,
  absolute path, and a short card excerpt.
- Support both `python finder.py "search text"` and an interactive prompt when
  no search text is supplied.

## Catalogue Record

The embedded text is a document card containing:

1. The filename and absolute path, so those are semantically searchable.
2. A topic/title, detailed summary, key concepts, and likely search terms.

Chroma metadata retains the absolute `path`, `filename`, `suffix`, and a
`summary_version`. The vector collection is named `document_catalog`.

## Indexing Flow

1. Reuse the existing scanner and extraction rules, including skip and failure
   reporting.
2. For a short document, ask the local model for its card directly.
3. For a long document, produce short notes from bounded sections, then ask
   the model to combine those notes into the final card. This avoids exceeding
   the local model's context window.
4. During an explicit catalogue rebuild, delete the old `mac_documents` chunk
   collection and create a fresh `document_catalog` collection. The old raw
   chunk index is intentionally not retained in phase 1.
5. A corrupt, encrypted, unreadable, or unsuccessfully summarized file is
   recorded in the report and does not stop the remaining files from indexing.

## Search Behavior

Searching embeds only the user query and retrieves document cards; it makes no
LLM call. Results are ordered by normalized relevance score. If the best score
is below the initial configurable threshold of `0.50`, the finder displays a
low-confidence warning but still shows the closest paths.

An absent or unavailable catalogue produces an actionable instruction to run
the catalogue indexer first.

## Boundaries

- Everything remains local: source files are not modified or uploaded.
- The Chroma database stores generated summaries/cards, not raw file content.
- Exact, buried-detail retrieval is deliberately deferred to phase 2, where a
  raw chunk index can be introduced alongside this catalogue.

## Verification

- Automated tests use fake embeddings and fake LLM calls; tests do not read
  the user's documents or require Ollama.
- Tests cover one card per source file, metadata retention, long-document
  summarization, unique ordered results, both CLI modes, low-confidence output,
  and continued indexing after individual failures.
- Manual verification uses a known local document topic and an unrelated query.
