import unittest
from pathlib import Path

from langchain_core.documents import Document

from catalog_index import (
    BATCH_SIZE,
    DIRECT_CARD_MAX_CHARS,
    IndexReport,
    build_catalog_documents,
    build_catalog_vectorstore,
    build_document_card,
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
        self.assertEqual(cards[0].page_content, "A locally generated document card.")
        self.assertEqual(cards[0].metadata["path"], "/Users/me/Documents/tax-notes.md")
        self.assertEqual(cards[0].metadata["filename"], "tax-notes.md")
        self.assertEqual(cards[0].metadata["suffix"], ".md")
        self.assertEqual(cards[0].metadata["summary_version"], 1)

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


if __name__ == "__main__":
    unittest.main()
