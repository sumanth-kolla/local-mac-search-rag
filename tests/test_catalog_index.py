import unittest

from langchain_core.documents import Document

from catalog_index import (
    DIRECT_CARD_MAX_CHARS,
    IndexReport,
    build_catalog_documents,
    build_document_card,
)


class RecordingLLM:
    def __init__(self):
        self.prompts = []

    def invoke(self, prompt):
        self.prompts.append(prompt)
        return "A locally generated document card."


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


if __name__ == "__main__":
    unittest.main()
