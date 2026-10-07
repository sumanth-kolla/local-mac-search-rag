import unittest

from visualize import clean_preview


class CleanPreviewTests(unittest.TestCase):
    def test_preserves_dollar_signs_and_removes_control_characters(self):
        text = "Price is $25\x00\nnext line"

        self.assertEqual(clean_preview(text, max_length=50), "Price is $25 next line")


if __name__ == "__main__":
    unittest.main()
