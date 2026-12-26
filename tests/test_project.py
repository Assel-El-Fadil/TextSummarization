import unittest

from textsummarizationnn.data import normalize
from textsummarizationnn.models import lead3


class DataTests(unittest.TestCase):
    def test_normalization(self):
        rows = [{"id": "1", "article": "A story.", "highlights": "A summary."},
                {"id": "2", "article": "A story.", "highlights": "Duplicate."},
                {"id": "3", "article": "", "highlights": "Missing."}]
        records, removed = normalize(rows, "article", "highlights", "cnn_dailymail")
        self.assertEqual(len(records), 2)
        self.assertEqual(removed, {"empty": 1})

    def test_lead3_empty_and_short_text(self):
        self.assertEqual(lead3("  "), "")
        try:
            import nltk
            nltk.data.find("tokenizers/punkt_tab/english/")
        except LookupError:
            self.skipTest("NLTK punkt_tab data has not been downloaded")
        self.assertEqual(lead3("First. Second!"), "First. Second!")

    def test_lead3_keeps_first_three_sentences(self):
        try:
            import nltk
            nltk.data.find("tokenizers/punkt_tab/english/")
        except LookupError:
            self.skipTest("NLTK punkt_tab data has not been downloaded")
        self.assertEqual(lead3("First. Second. Third. Fourth."), "First. Second. Third.")


if __name__ == "__main__":
    unittest.main()
