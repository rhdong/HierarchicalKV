"""CPU checks of the report gates with synthetic timing samples."""

import csv
from pathlib import Path
import tempfile
import unittest

from compare import CELLS, FIELDS, compare


class ComparisonTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for arm in ("master", "pr"):
            for seed in range(42, 45):
                faster = arm == "pr"
                rows = []
                for key in sorted(CELLS):
                    unique = key[-1] == "unique"
                    rows.append(
                        (
                            seed,
                            *key,
                            (1 << 20) * key[2] // 100,
                            458752,
                            458752 if unique else 400000,
                            7168,
                            seed,
                            1,
                            2 if faster else 4,
                            8,
                        )
                    )
                stem = self.root / f"{arm}-{seed}"
                with stem.with_suffix(".stdout").open("w") as f:
                    w = csv.writer(f)
                    w.writerow(FIELDS)
                    w.writerows(rows)
                stem.with_suffix(".stderr").write_text("PASS 120 cells\n")
                stem.with_suffix(".exit").write_text("0\n")

    def summarize(self):
        return list(compare(self.root, range(42, 45)))

    def test_all(self):
        rows = self.summarize()
        self.assertEqual(len(rows), 120)
        for r in rows:
            self.assertEqual(r[5], 3)
            self.assertAlmostEqual(r[8], 2.0)

    def test_mismatched_trace(self):
        path = self.root / "pr-42.stdout"
        path.write_text(path.read_text().replace(",7168,42,", ",7168,999,", 1))
        with self.assertRaisesRegex(ValueError, "unmatched input"):
            self.summarize()

    def test_missing_cell(self):
        path = self.root / "pr-42.stdout"
        path.write_text("\n".join(path.read_text().splitlines()[:-1]))
        with self.assertRaisesRegex(ValueError, "incomplete matrix"):
            self.summarize()

    def test_failure(self):
        (self.root / "master-44.exit").write_text("124\n")
        with self.assertRaisesRegex(ValueError, "failed"):
            self.summarize()


if __name__ == "__main__":
    unittest.main()
