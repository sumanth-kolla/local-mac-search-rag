# Local Document Catalogue Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the phase-1 raw-chunk question-answering workflow with a fully local semantic document finder that returns the most relevant document paths.

**Architecture:** `catalog_index.py` will reuse the established file scanner, create one LLM-generated document card per readable source, and embed cards in a new `document_catalog` Chroma collection. `finder.py` will embed only the user query and retrieve cards—there is no LLM call at search time. The legacy raw-chunk collection is removed only by an explicit catalogue rebuild.

**Tech Stack:** Python 3.14, LangChain core/Chroma/Ollama integrations, ChromaDB, local Ollama (`llama3.2:3b`, `nomic-embed-text`), `unittest`.

**Spec:** `docs/superpowers/specs/2026-10-07-document-catalogue-design.md`

## Global Constraints

- Scan only `~/Documents` and `~/Desktop`, retaining existing `.txt`, `.md`, and text-based `.pdf` handling and report behavior.
- Keep source content local; write generated cards, not raw source text, to Chroma.
- Generate 250--400 word cards with local `llama3.2:3b`; embed cards with local `nomic-embed-text`.
- Store one record per readable file in `document_catalog`, with `path`, `filename`, `suffix`, and `summary_version` metadata.
- Return at most five unique files; show low confidence below the initial configurable score `0.50`, but still show closest results.
- Automated tests must use fakes—never the user's documents, Ollama, or a real Chroma database.
- Phase 1 finds topical documents only; raw-chunk/exact-detail retrieval is deferred.

## Review Focus

- An encrypted, corrupt, or model-failing file is reported and does not prevent later files from being indexed; covered in Task 2.
- A long document is summarized in bounded portions before its final card is created; covered in Task 1.
- Duplicate retrieval records for a path collapse to one ordered result; covered in Task 3.
- An unbuilt or unavailable catalogue tells the user exactly how to build it; covered in Task 3.
- An empty or whitespace-only one-shot query is rejected without a retrieval call; covered in Task 3.

---

## File Structure

- Create `catalog_index.py`: build and persist one local document card per source file.
- Create `finder.py`: query `document_catalog` via one-shot and interactive CLI workflows.
- Create `tests/test_catalog_index.py`: card creation, long-document reduction, failure isolation, and catalogue metadata tests.
- Create `tests/test_finder.py`: retrieval ordering/uniqueness, output, low-confidence, and CLI-mode tests.
- Modify `visualize.py`: point the visualization at document cards and their `path` metadata.
- Modify `tests/test_visualize.py`: pin the document-card metadata contract.
- Modify `PROJECT_CONTEXT.md`: replace obsolete answer-RAG status and next steps with the catalogue design and commands.

### Task 1: Build deterministic document-card creation

**Files:**
- Create: `catalog_index.py`
- Test: `tests/test_catalog_index.py`

**Interfaces:**
- Consumes: `index.scan(folders, report) -> list[Document]`, `index.IndexReport`, and scanner metadata keys `source` and `suffix`.
- Produces: `build_document_card(document: Document, llm) -> str` and `build_catalog_documents(documents: list[Document], llm, report: IndexReport) -> list[Document]`.

- [ ] **Step 1: Write failing card-creation tests in `tests/test_catalog_index.py`**

```python
def test_build_catalog_documents_creates_one_card_with_required_metadata():
    cards = build_catalog_documents([source_document], RecordingLLM(), IndexReport())
    self.assertEqual(len(cards), 1)
    self.assertEqual(cards[0].metadata["path"], "/Users/me/Documents/tax-notes.md")
    self.assertEqual(cards[0].metadata["filename"], "tax-notes.md")
    self.assertEqual(cards[0].metadata["summary_version"], 1)
```

Add a test whose input exceeds `DIRECT_CARD_MAX_CHARS` and asserts the fake LLM receives section-note prompts followed by one final-card prompt.

- [ ] **Step 2: Run the focused tests to verify they fail**

Run: `./.venv/bin/python -m unittest tests/test_catalog_index.py -v`

Expected: FAIL because `catalog_index` and its functions do not exist.

- [ ] **Step 3: Implement card construction in `catalog_index.py`**

Define `DIRECT_CARD_MAX_CHARS = 12_000`, `SECTION_MAX_CHARS = 6_000`, and `SUMMARY_VERSION = 1`. `build_document_card` must call `llm.invoke(prompt)` once for short text; for longer text, split into bounded sections, invoke the model for a compact note per section, then invoke it once more to synthesize the 250--400 word final card. Prompts must require filename, absolute path, topic, detailed summary, key concepts, and likely search terms; they must not write the raw source into the card.

`build_catalog_documents` must preserve source information as `path`, `filename`, and `suffix`, store only the final card in `page_content`, and return exactly one `Document` per successful source.

- [ ] **Step 4: Run the focused tests to verify they pass**

Run: `./.venv/bin/python -m unittest tests/test_catalog_index.py -v`

Expected: PASS.

- [ ] **Step 5: Commit the tested card builder**

```bash
git add catalog_index.py tests/test_catalog_index.py
git commit -m "feat: build local document cards"
```

### Task 2: Rebuild and report the local catalogue safely

**Files:**
- Modify: `catalog_index.py`
- Modify: `tests/test_catalog_index.py`

**Interfaces:**
- Consumes: `build_catalog_documents(...) -> list[Document]` from Task 1 and existing `index.batch_documents(...)` / `index.store_documents_in_batches(...)`.
- Produces: `build_catalog_vectorstore(cards: list[Document], embeddings, chroma_factory=Chroma) -> None` and `main() -> None` for `python catalog_index.py`.

- [ ] **Step 1: Add failing failure-isolation and persistence tests**

```python
def test_card_failure_is_recorded_and_later_files_are_kept():
    report = IndexReport()
    cards = build_catalog_documents([bad_source, good_source], FailingOnceLLM(), report)
    self.assertEqual([card.metadata["filename"] for card in cards], ["good.md"])
    self.assertEqual(report.failed[0][0], Path("/tmp/bad.md"))
```

Add a fake Chroma factory test that verifies the explicit rebuild deletes both `mac_documents` and `document_catalog`, then sends document cards to `add_documents` in the existing bounded batches.

- [ ] **Step 2: Run the focused tests to verify they fail**

Run: `./.venv/bin/python -m unittest tests/test_catalog_index.py -v`

Expected: FAIL because persistence/rebuild behavior is not implemented.

- [ ] **Step 3: Implement explicit catalogue rebuild and CLI report**

`build_catalog_vectorstore` must construct local Chroma instances with `CHROMA_DIR` and `document_catalog`, delete the old `mac_documents` collection and any prior `document_catalog` collection, create the fresh catalogue, then add cards through the existing batching helper. Treat an absent old collection as normal.

`main` must scan with the existing `IndexReport`, build cards, persist only successful cards, print card counts and the report, and exit non-zero only when no readable document is available. It must keep going after a per-file generation failure and finish with `Run  python finder.py "search text"  to find documents.`

- [ ] **Step 4: Run the focused tests to verify they pass**

Run: `./.venv/bin/python -m unittest tests/test_catalog_index.py -v`

Expected: PASS.

- [ ] **Step 5: Commit the tested catalogue rebuild**

```bash
git add catalog_index.py tests/test_catalog_index.py
git commit -m "feat: add local document catalogue indexer"
```

### Task 3: Add the path-finder CLI

**Files:**
- Create: `finder.py`
- Create: `tests/test_finder.py`

**Interfaces:**
- Consumes: `document_catalog` entries whose `Document.metadata` includes `path`, `filename`, `suffix`, and `summary_version`.
- Produces: `parse_args(argv: list[str] | None = None) -> argparse.Namespace`, `search_catalog(query: str, vectorstore, limit: int = 5) -> list[tuple[Document, float]]`, `format_results(query: str, matches: list[tuple[Document, float]]) -> str`, and `main() -> None`.

- [ ] **Step 1: Write failing finder tests in `tests/test_finder.py`**

```python
def test_search_catalog_returns_unique_paths_in_score_order():
    matches = search_catalog("tax documents", FakeStore(duplicate_path_results))
    self.assertEqual([doc.metadata["path"] for doc, _ in matches], ["/docs/tax.pdf", "/docs/benefits.pdf"])

def test_format_results_warns_when_best_score_is_below_threshold():
    output = format_results("insurance", [(low_score_card, 0.42)])
    self.assertIn("Low-confidence matches", output)
    self.assertIn("/docs/insurance.pdf", output)
```

Also test `parse_args(["tax", "documents"])` for one-shot mode, `parse_args([])` for interactive mode, and a blank query that avoids calling the fake store.
Add a `main` test that patches `input` with one query followed by `quit`, and a catalogue-loading test that simulates a missing `document_catalog` and asserts the output directs the user to `python catalog_index.py`.

- [ ] **Step 2: Run the focused tests to verify they fail**

Run: `./.venv/bin/python -m unittest tests/test_finder.py -v`

Expected: FAIL because `finder` does not exist.

- [ ] **Step 3: Implement retrieval-only finder behavior**

Define `COLLECTION = "document_catalog"`, `TOP_K = 5`, and `LOW_CONFIDENCE_THRESHOLD = 0.50`. `search_catalog` must call `similarity_search_with_relevance_scores`, preserve descending relevance ordering, deduplicate by absolute `path`, and return no more than `limit` records. It must make no `OllamaLLM` import or call.

`format_results` must print rank, normalized score returned by Chroma, absolute path, and a short safe excerpt from the card; add the low-confidence heading only if the best returned score is below the threshold. `main` must support `python finder.py "search text"`, prompt repeatedly when no query is supplied, and report `python catalog_index.py` when the collection cannot be loaded.

- [ ] **Step 4: Run the focused tests to verify they pass**

Run: `./.venv/bin/python -m unittest tests/test_finder.py -v`

Expected: PASS.

- [ ] **Step 5: Commit the tested finder**

```bash
git add finder.py tests/test_finder.py
git commit -m "feat: add semantic document finder"
```

### Task 4: Align supporting visualization and project context

**Files:**
- Modify: `visualize.py`
- Modify: `tests/test_visualize.py`
- Modify: `PROJECT_CONTEXT.md`

**Interfaces:**
- Consumes: the Task 2 `document_catalog` collection and its `path` metadata.
- Produces: a visualization that labels one point per document card and current newcomer context for the changed workflow.

- [ ] **Step 1: Add a failing visualization metadata test**

```python
def test_source_label_uses_catalogue_path_metadata():
    self.assertEqual(source_name({"path": "/docs/tax.pdf"}), "tax.pdf")
```

- [ ] **Step 2: Run the focused visualization test to verify it fails**

Run: `./.venv/bin/python -m unittest tests/test_visualize.py -v`

Expected: FAIL because `source_name` does not exist.

- [ ] **Step 3: Update visualization and project context**

Set the visualization collection to `document_catalog`, label points as document cards rather than chunks, and use a small `source_name(metadata: dict) -> str` helper that reads `path` metadata. Preserve `clean_preview` behavior.

Rewrite the stale portions of `PROJECT_CONTEXT.md` to explain the finder goal, catalogue-card flow, explicit `python catalog_index.py` rebuild, both `finder.py` modes, phase-1 limitations, models, local-only privacy, and the `unittest discover` verification command. Do not describe the finder as producing grounded LLM answers.

- [ ] **Step 4: Run the supporting tests to verify they pass**

Run: `./.venv/bin/python -m unittest tests/test_visualize.py -v`

Expected: PASS.

- [ ] **Step 5: Commit the aligned docs and visualization**

```bash
git add visualize.py tests/test_visualize.py PROJECT_CONTEXT.md
git commit -m "docs: document catalogue workflow"
```

### Task 5: Verify the integrated workflow without touching personal documents in tests

**Files:**
- Modify: `PROJECT_CONTEXT.md`

**Interfaces:**
- Consumes: all prior tasks.
- Produces: repeatable automated and manual verification instructions.

- [ ] **Step 1: Run the complete automated suite**

Run: `./.venv/bin/python -m unittest discover -s tests -v`

Expected: PASS; tests must not require Ollama, read `~/Documents`, or create a persistent Chroma database.

- [ ] **Step 2: Run static change checks**

Run: `git diff --check && git status --short`

Expected: no whitespace errors; only intended changes are present before the final commit.

- [ ] **Step 3: Document the manual learning exercise in `PROJECT_CONTEXT.md`**

Add the two commands below and explain that catalogue rebuilding uses the local LLM once per file, while a finder query uses only local embeddings and Chroma retrieval:

```bash
python catalog_index.py
python finder.py "a topic from a known document"
python finder.py "unrelated topic"
```

The expected observations are a known path near the top for the first query, and a visible low-confidence warning (when applicable) for the unrelated query.

- [ ] **Step 4: Commit final verification documentation**

```bash
git add PROJECT_CONTEXT.md
git commit -m "docs: add catalogue verification exercise"
```
