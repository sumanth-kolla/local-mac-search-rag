import unittest

from visualize import clean_preview, source_name


class CleanPreviewTests(unittest.TestCase):
    def test_preserves_dollar_signs_and_removes_control_characters(self):
        text = "Price is $25\x00\nnext line"

        self.assertEqual(clean_preview(text, max_length=50), "Price is $25 next line")

    def test_source_label_uses_catalogue_path_metadata(self):
        self.assertEqual(source_name({"path": "/docs/tax.pdf"}), "tax.pdf")


if __name__ == "__main__":
    unittest.main()
