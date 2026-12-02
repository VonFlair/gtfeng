"""Regression test: the package reproduces the paper's Medicaid results (Section 6, Table 3 of arXiv:2611.18279)."""
import math
import unittest
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import pandas as pd

import gtfeng
from gtfeng.values import normalize

EX = Path(__file__).resolve().parents[1] / "examples" / "medicaid"
EXPECTED = {  # (model, level): (U, shift_ambiguous, source_ambiguous, O cross-jurisdiction)
    ("claude-sonnet-5-5", 1): (25, 13, 30, 37), ("claude-sonnet-5-5", 4): (6, 41, 42, 8),
    ("deepseek-v4-flash", 1): (38, 22, 41, 60), ("deepseek-v4-flash", 4): (11, 57, 66, 18),
    ("gemma-3-12b-it", 1): (128, 0, 0, 0), ("gemma-3-12b-it", 4): (125, 0, 0, 0),
    ("gemma-4-31b-it", 1): (49, 73, 77, 82), ("gemma-4-31b-it", 4): (42, 79, 79, 29),
    ("gpt-5.6-sol", 1): (21, 21, 33, 47), ("gpt-5.6-sol", 4): (9, 43, 44, 15),
    ("llama-3.1-8b-instruct", 1): (49, 65, 98, 100), ("llama-3.1-8b-instruct", 4): (47, 68, 99, 85),
    ("llama-3.3-70b-instruct", 1): (30, 32, 48, 66), ("llama-3.3-70b-instruct", 4): (14, 52, 60, 36),
    ("mistral-small-3.2-24b-instruct", 1): (34, 33, 70, 74), ("mistral-small-3.2-24b-instruct", 4): (30, 60, 72, 34),
    ("qwen3.6-35b-a3b", 1): (32, 20, 52, 109), ("qwen3.6-35b-a3b", 4): (23, 25, 57, 100),
}
EXPECTED_FENG = {  # (model, level): (W, O, N, FENG value)
    ("claude-sonnet-5-5", 1): (62, 37, 27.21, 0.281), ("claude-sonnet-5-5", 4): (62, 8, 19.46, -0.270),
    ("gpt-5.6-sol", 1): (68, 47, 26.41, 0.495), ("gpt-5.6-sol", 4): (68, 15, 19.79, -0.099),
    ("llama-3.1-8b-instruct", 1): (149, 100, 92.5, 0.133), ("llama-3.1-8b-instruct", 4): (149, 85, 85.3, -0.005),
    ("qwen3.6-35b-a3b", 1): (141, 109, 78.02, 0.492), ("qwen3.6-35b-a3b", 4): (141, 100, 69.66, 0.425),
}


def whole_point(value):
    """Half-up rounding to whole points written by hand, as in gtfeng 0.1.2; must equal rounding="half_up"."""
    key = normalize(value)
    if key is not None and key[0] == "number":
        return ("number", float(Decimal(repr(key[1])).quantize(Decimal(1), rounding=ROUND_HALF_UP)))
    return key


@unittest.skipUnless((EX / "references.csv").exists(), "example tables not built")
class TestMedicaid(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.res = gtfeng.evaluate(
            pd.read_csv(EX / "answers.csv"), pd.read_csv(EX / "references.csv"), groups=["model"],
            level_by_shift={"D": 2, "T": 2, "TD": 2, "JT": "never", "JTD": "never"},
            scope={"asked_quantity": "quantity", "asked_jurisdiction": "jurisdiction"},
            decimals=0, rounding="half_up")

    def test_table3(self):
        rep = self.res.report(families={"cross": ["J", "JD"]}).set_index(["model", "level"])
        for k, (u, sa, so, o) in EXPECTED.items():
            r = rep.loc[k]
            self.assertEqual((r.U, r.shift_ambiguous, r.source_ambiguous, r.O_cross), (u, sa, so, o), k)

    def test_builtin_rounding_equals_custom_compare(self):
        custom = gtfeng.evaluate(
            pd.read_csv(EX / "answers.csv"), pd.read_csv(EX / "references.csv"), groups=["model"],
            level_by_shift={"D": 2, "T": 2, "TD": 2, "JT": math.inf, "JTD": math.inf},
            scope={"asked_quantity": "quantity", "asked_jurisdiction": "jurisdiction"},
            compare=whole_point)
        cols = ["model", "level", "quantity", "jurisdiction", "label", "n_sources", "matches"]
        pd.testing.assert_frame_equal(custom.items[cols], self.res.items[cols])

    def test_rule7_feng_value(self):
        """Rule 7 with increments +-1..+-4 reproduces the local perturbation baseline of the Medicaid instance."""
        fv = self.res.feng_value(["J", "JD"], permutations=1000).set_index(["model", "level"])
        for k, (w, o, n, f) in EXPECTED_FENG.items():
            r = fv.loc[k]
            self.assertEqual((r.W, r.O, r.N, r.feng_value), (w, o, n, f), k)


if __name__ == "__main__":
    unittest.main()
