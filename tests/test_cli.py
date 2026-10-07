import unittest

from langchain_core.documents import Document

from cli import format_debug_info, parse_args


class CliDebugTests(unittest.TestCase):
    def test_debug_flag_is_off_by_default(self):
        self.assertFalse(parse_args([]).debug)

    def test_debug_flag_is_enabled_when_requested(self):
        self.assertTrue(parse_args(["--debug"]).debug)

    def test_debug_info_shows_retrieved_text_and_prompt(self):
        chunks = [
            Document(
                page_content="The project uses local embeddings.",
                metadata={"source": "/private/notes.txt"},
            )
        ]
        prompt = "Context: local embeddings\nQuestion: What is used?"

        debug_info = format_debug_info(chunks, prompt)

        self.assertIn("notes.txt", debug_info)
        self.assertIn("The project uses local embeddings.", debug_info)
        self.assertIn(prompt, debug_info)


if __name__ == "__main__":
    unittest.main()
