"""Small regression tests for the packaged ONNX inference path."""
import unittest

from dataset import LABELS
from offline import Router


class OfflineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.router = Router()

    def test_empty(self):
        for bad in ("", "  ", None):
            with self.assertRaises(ValueError):
                self.router.classify(bad)

    def test_trial(self):
        text = "Can I try the denim coat in my apartment before I pay?"
        first = self.router.classify(text)
        self.assertEqual(first, self.router.classify(text))
        self.assertEqual(first["intent"], "home_trial")
        self.assertIn(first["runner_up"], LABELS)
        self.assertNotEqual(first["intent"], first["runner_up"])
        self.assertGreaterEqual(first["margin"], 0)
        self.assertFalse(first["truncated"])

    def test_wordpiece_limit(self):
        self.assertFalse(self.router.classify("shirt " * 46)["truncated"])
        self.assertTrue(self.router.classify("shirt " * 47)["truncated"])


if __name__ == "__main__":
    unittest.main()
