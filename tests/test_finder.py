import io
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import chromadb
from langchain_core.documents import Document

from finder import (
    CatalogUnavailable,
    format_results,
    load_catalog,
    main,
    parse_args,
    search_catalog,
)


class FakeStore:
    def __init__(self, results):
        self.results = results
        self.queries = []

    def similarity_search_with_relevance_scores(self, query, k):
        self.queries.append((query, k))
        return self.results


def card(path, text):
    return Document(page_content=text, metadata={"path": path})


class FinderTests(unittest.TestCase):
    def test_search_catalog_returns_unique_paths_in_score_order(self):
        store = FakeStore([
            (card("/docs/benefits.pdf", "Benefits overview"), 0.73),
            (card("/docs/tax.pdf", "Tax records"), 0.93),
            (card("/docs/tax.pdf", "Duplicate tax card"), 0.88),
        ])

        matches = search_catalog("tax documents", store)

        self.assertEqual(
            [document.metadata["path"] for document, _ in matches],
            ["/docs/tax.pdf", "/docs/benefits.pdf"],
        )
        self.assertEqual(store.queries, [("tax documents", 5)])

    def test_blank_search_does_not_query_vectorstore(self):
        store = FakeStore([])

        self.assertEqual(search_catalog("   ", store), [])
        self.assertEqual(store.queries, [])

    def test_format_results_warns_when_best_score_is_below_threshold(self):
        output = format_results(
            "insurance",
            [(card("/docs/insurance.pdf", "Insurance coverage information"), 0.42)],
        )

        self.assertIn("Low-confidence matches", output)
        self.assertIn("/docs/insurance.pdf", output)
        self.assertIn("0.42", output)
        self.assertIn("Insurance coverage information", output)

    def test_parse_args_supports_one_shot_and_interactive_modes(self):
        self.assertEqual(parse_args(["tax", "documents"]).query, ["tax", "documents"])
        self.assertEqual(parse_args([]).query, [])

    def test_interactive_main_searches_once_then_quits(self):
        store = FakeStore([(card("/docs/tax.pdf", "Tax records"), 0.93)])
        output = io.StringIO()

        with patch("finder.load_catalog", return_value=store), \
             patch("builtins.input", side_effect=["tax records", "quit"]), \
             redirect_stdout(output):
            main([])

        self.assertEqual(store.queries, [("tax records", 5)])
        self.assertIn("/docs/tax.pdf", output.getvalue())

    def test_missing_catalogue_tells_user_how_to_build_it(self):
        output = io.StringIO()

        with patch("finder.load_catalog", side_effect=CatalogUnavailable()), redirect_stdout(output):
            main(["tax"])

        self.assertIn("python catalog_index.py", output.getvalue())

    def test_damaged_catalogue_is_reported_as_unavailable(self):
        with patch("finder.CHROMA_DIR", Path(".")), \
             patch(
                 "finder.chromadb.PersistentClient",
                 side_effect=chromadb.errors.InternalError("database damaged"),
             ):
            with self.assertRaises(CatalogUnavailable):
                load_catalog()


if __name__ == "__main__":
    unittest.main()
