"""DTW tempo check (isl/tempo.py)."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
from isl.tempo import tempo_ratio, tempo_status  # noqa: E402
from test_retime import seq  # noqa: E402


class TestTempo(unittest.TestCase):
    def test_ratio_follows_speed(self):
        X, M = seq(40)
        tpl = {"X": X, "M": M}
        for n, lo, hi in ((20, 0.4, 0.6), (40, 0.95, 1.05), (80, 1.8, 2.2)):
            r, _ = tempo_ratio(*seq(n), tpl, (5, 34))
            self.assertTrue(lo <= r <= hi, (n, r))

    def test_status(self):
        self.assertEqual(tempo_status(0.4), "too_fast")
        self.assertEqual(tempo_status(1.0), "ok")
        self.assertEqual(tempo_status(2.0), "too_slow")
        self.assertEqual(tempo_status(None), "unknown")


if __name__ == "__main__":
    unittest.main()
