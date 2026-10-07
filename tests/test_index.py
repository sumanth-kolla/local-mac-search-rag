import unittest

from langchain_core.documents import Document
# pyrefly: ignore [missing-import]
from index import batch_documents, store_documents_in_batches

class RecordingStore:
    def __init__(self):
        self.batches = []

    def add_documents(self, documents):
        self.batches.append(documents)


class StoreDocumentsInBatchesTests(unittest.TestCase):
    def test_adds_each_batch_to_the_vector_store(self):
        documents = [
            Document(page_content=f"chunk {number}")
            for number in range(5)
        ]
        store = RecordingStore()

        store_documents_in_batches(store, documents, batch_size=2)

        self.assertEqual(
            [[doc.page_content for doc in batch] for batch in store.batches],
            [
                ["chunk 0", "chunk 1"],
                ["chunk 2", "chunk 3"],
                ["chunk 4"],
            ],
        )

class BatchDocumentsTests(unittest.TestCase):
    def test_splits_documents_into_fixed_size_batches(self):
        documents = [
            Document(page_content=f"chunk {number}")
            for number in range(5)
        ]

        batches = list(batch_documents(documents, batch_size=2))

        self.assertEqual(
            [[document.page_content for document in batch] for batch in batches],
            [
                ["chunk 0", "chunk 1"],
                ["chunk 2", "chunk 3"],
                ["chunk 4"],
            ],
        )


if __name__ == "__main__":
    unittest.main()
