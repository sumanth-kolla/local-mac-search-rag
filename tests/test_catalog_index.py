import io
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from langchain_core.documents import Document

from catalog_index import (
    BATCH_SIZE,
    DIRECT_CARD_MAX_CHARS,
    IndexReport,
    SECTION_MAX_CHARS,
    SECTION_NOTE_MAX_CHARS,
    SECTION_NOTES_PER_REDUCTION,
    SUMMARY_VERSION,
    build_catalog_documents,
    build_catalog_vectorstore,
    build_document_card,
    existing_catalog_by_path,
    main,
    source_fingerprint,
    sync_catalog_documents,
)


class RecordingLLM:
    def __init__(self):
        self.prompts = []

    def invoke(self, prompt):
        self.prompts.append(prompt)
        return "A locally generated document card."


class FailingOnceLLM(RecordingLLM):
    def invoke(self, prompt):
        if not self.prompts:
            self.prompts.append(prompt)
            raise RuntimeError("model unavailable")
        return super().invoke(prompt)


class AlwaysFailingLLM:
    def invoke(self, _prompt):
        raise RuntimeError("model unavailable")


class ExpandingSectionNoteLLM(RecordingLLM):
    def invoke(self, prompt):
        self.prompts.append(prompt)
        if "Section notes:" in prompt:
            return "n" * (SECTION_NOTE_MAX_CHARS * 2)
        if "Final document card:" in prompt:
            return "final card"
        return "reduced note"


class RecordingChroma:
    instances = []

    def __init__(self, collection_name, **_kwargs):
        self.collection_name = collection_name
        self.deleted = False
        self.batches = []
        self.__class__.instances.append(self)

    def delete_collection(self):
        self.deleted = True

    def add_documents(self, documents):
        self.batches.append(documents)


class RecordingCatalog:
    def __init__(self, ids, metadatas):
        self.ids = ids
        self.metadatas = metadatas
        self.added = []
        self.deleted = []

    def get(self, include):
        return {"ids": self.ids, "metadatas": self.metadatas}

    def add_documents(self, documents, ids):
        self.added.append((documents, ids))

    def delete(self, ids):
        self.deleted.extend(ids)


class DocumentCardTests(unittest.TestCase):
    def test_build_catalog_documents_creates_one_card_with_required_metadata(self):
        source = Document(
            page_content="Tax records and annual deductions.",
            metadata={
                "source": "/Users/me/Documents/tax-notes.md",
                "suffix": ".md",
            },
        )

        cards = build_catalog_documents([source], RecordingLLM(), IndexReport())

        self.assertEqual(len(cards), 1)
        self.assertIn("File name: tax-notes.md", cards[0].page_content)
        self.assertIn("Folder path: /Users/me/Documents", cards[0].page_content)
        self.assertIn("A locally generated document card.", cards[0].page_content)
        self.assertEqual(cards[0].metadata["path"], "/Users/me/Documents/tax-notes.md")
        self.assertEqual(cards[0].metadata["filename"], "tax-notes.md")
        self.assertEqual(cards[0].metadata["suffix"], ".md")
        self.assertEqual(cards[0].metadata["summary_version"], SUMMARY_VERSION)

    def test_card_creation_prints_position_filename_and_elapsed_time(self):
        source = Document(
            page_content="Tax records and annual deductions.",
            metadata={
                "source": "/Users/me/Documents/tax-notes.md",
                "suffix": ".md",
            },
        )
        output = io.StringIO()
        timestamps = iter([10.0, 12.5])

        with redirect_stdout(output):
            build_catalog_documents(
                [source],
                RecordingLLM(),
                IndexReport(),
                clock=lambda: next(timestamps),
            )

        self.assertIn("Card 1/1: tax-notes.md (2.5s)", output.getvalue())

    def test_long_document_uses_section_notes_before_final_card(self):
        source = Document(
            page_content="x" * (DIRECT_CARD_MAX_CHARS + 1),
            metadata={
                "source": "/Users/me/Documents/long-notes.txt",
                "suffix": ".txt",
            },
        )
        llm = RecordingLLM()

        card = build_document_card(source, llm)

        self.assertEqual(card, "A locally generated document card.")
        self.assertGreaterEqual(len(llm.prompts), 3)
        self.assertIn("section notes", llm.prompts[0].lower())
        self.assertIn("final document card", llm.prompts[-1].lower())

    def test_long_document_reduces_expanded_notes_in_bounded_groups(self):
        source = Document(
            page_content="x" * (SECTION_MAX_CHARS * (SECTION_NOTES_PER_REDUCTION + 1)),
            metadata={"source": "/tmp/large.txt", "suffix": ".txt"},
        )
        llm = ExpandingSectionNoteLLM()

        build_document_card(source, llm)

        reduction_prompts = [
            prompt for prompt in llm.prompts if "Combine bounded notes" in prompt
        ]
        self.assertTrue(reduction_prompts)
        self.assertTrue(all(
            len(prompt) <= SECTION_NOTE_MAX_CHARS * SECTION_NOTES_PER_REDUCTION + 1_000
            for prompt in reduction_prompts
        ))

    def test_card_failure_is_recorded_and_later_files_are_kept(self):
        bad_source = Document(
            page_content="bad source",
            metadata={"source": "/tmp/bad.md", "suffix": ".md"},
        )
        good_source = Document(
            page_content="good source",
            metadata={"source": "/tmp/good.md", "suffix": ".md"},
        )
        report = IndexReport()

        cards = build_catalog_documents([bad_source, good_source], FailingOnceLLM(), report)

        self.assertEqual([card.metadata["filename"] for card in cards], ["good.md"])
        self.assertEqual(report.failed[0][0], Path("/tmp/bad.md"))

    def test_catalogue_rebuild_deletes_old_collections_and_batches_cards(self):
        RecordingChroma.instances = []
        cards = [
            Document(page_content=f"card {number}", metadata={"path": f"/tmp/{number}.md"})
            for number in range(BATCH_SIZE + 1)
        ]

        build_catalog_vectorstore(cards, embeddings=object(), chroma_factory=RecordingChroma)

        self.assertEqual(
            [store.collection_name for store in RecordingChroma.instances],
            ["mac_documents", "document_catalog", "document_catalog"],
        )
        self.assertTrue(RecordingChroma.instances[0].deleted)
        self.assertTrue(RecordingChroma.instances[1].deleted)
        self.assertEqual(
            [len(batch) for batch in RecordingChroma.instances[2].batches],
            [BATCH_SIZE, 1],
        )

    def test_main_exits_without_replacing_catalogue_when_all_cards_fail(self):
        source = Document(
            page_content="unavailable model source",
            metadata={"source": "/tmp/unavailable.md", "suffix": ".md"},
        )
        output = io.StringIO()

        with patch("catalog_index.scan", return_value=[source]), \
             patch("catalog_index.Chroma", return_value=RecordingCatalog([], [])), \
             patch("catalog_index.OllamaLLM", return_value=AlwaysFailingLLM()), \
             patch("catalog_index.build_catalog_vectorstore") as store_cards, \
             redirect_stdout(output), \
             self.assertRaises(SystemExit) as exit_error:
            main()

        self.assertEqual(exit_error.exception.code, 1)
        store_cards.assert_not_called()
        self.assertIn("No document cards could be created", output.getvalue())

    def test_existing_catalogue_is_keyed_by_path_with_its_chroma_id(self):
        catalog = RecordingCatalog(
            ["record-1"],
            [{"path": "/tmp/unchanged.md", "content_hash": "abc", "summary_version": SUMMARY_VERSION}],
        )

        existing = existing_catalog_by_path(catalog)

        self.assertEqual(existing["/tmp/unchanged.md"]["id"], "record-1")

    def test_sync_reuses_unchanged_card_and_indexes_only_new_file(self):
        unchanged = Document(
            page_content="same content",
            metadata={"source": "/tmp/unchanged.md", "suffix": ".md"},
        )
        new = Document(
            page_content="new content",
            metadata={"source": "/tmp/new.md", "suffix": ".md"},
        )
        catalog = RecordingCatalog(
            ["old-record", "deleted-record"],
            [
                {
                    "path": "/tmp/unchanged.md",
                    "content_hash": source_fingerprint(unchanged),
                    "summary_version": SUMMARY_VERSION,
                },
                {"path": "/tmp/deleted.md", "content_hash": "old", "summary_version": SUMMARY_VERSION},
            ],
        )
        llm = RecordingLLM()

        summary = sync_catalog_documents(
            [unchanged, new], llm, IndexReport(), catalog
        )

        self.assertEqual(summary.unchanged, 1)
        self.assertEqual(summary.indexed, 1)
        self.assertEqual(len(llm.prompts), 1)
        self.assertEqual(catalog.added[0][0][0].metadata["path"], "/tmp/new.md")
        self.assertEqual(catalog.deleted, ["deleted-record"])


if __name__ == "__main__":
    unittest.main()
