"""CPU-only negative controls for the paired replay gates."""

import json
from pathlib import Path
import tempfile
import unittest

from check_results import check_set
from prepare import apply
from run_admission import check_api, parse, stage_rows
from run_common import check_summary
from run_service import check_native, check_traces


class ReplayTests(unittest.TestCase):
    def test_preimage_required(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            header = root / "include/merlin/group_lock.cuh"
            header.parent.mkdir(parents=True)
            header.write_text("wrong core\n")
            with self.assertRaises(ValueError):
                apply(root, "ae2/fifo.patch")
            self.assertEqual(header.read_text(), "wrong core\n")

    def test_independent_seeds(self):
        rows = [{"seed": s} for s in range(42, 47)]
        check_set({"x": rows}, {"x"})
        rows[4] = rows[0]
        with self.assertRaises(ValueError):
            check_set({"x": rows}, {"x"})

    def test_trace_identity(self):
        rows = {
            (b, w, s, "single"): {"main_trace_sha256": str(s)}
            for b in (384, 512)
            for w in ("uniform", "zipf", "shift")
            for s in range(42, 47)
        }
        check_traces(rows)
        for b in (384, 512):
            rows[b, "zipf", 42, "single"] = rows[b, "zipf", 43, "single"]
            with self.assertRaises(AssertionError):
                check_traces(rows)

    def test_incomplete_sanitizer(self):
        ok = "========= ERROR SUMMARY: 0 errors\n"
        check_summary(ok)
        for text in [
            "",
            ok + ok,
            ok + "Internal Sanitizer Error",
            ok + "========= ERROR SUMMARY: 2 errors",
        ]:
            with self.assertRaises(RuntimeError):
                check_summary(text)

    def test_protection(self):
        row = dict(
            seed=42,
            gpu_uuid="sample",
            admitted=64,
            evicted=64,
            protected_hits=64,
            low_score_rejected_requests=577,
            scores=True,
            full_bitwise_returns=True,
            masks=True,
            resident_unique=True,
        )
        row["pass"] = True
        check_native(json.dumps(row), 42, "sample", protection=True)
        for k in (
            "masks",
            "scores",
            "resident_unique",
            "evicted",
            "full_bitwise_returns",
        ):
            with self.assertRaises(AssertionError):
                check_native(json.dumps({**row, k: 0}), 42, "sample", protection=True)

    def test_full_api_read_count(self):
        row = (
            "AE2,triple_group,paper_read,batch=256,threads=20,read_batches=512,"
            "checked_full_return=131072,hits_full_return=1024,errors=0"
        )
        check_api(row, "complete_vectors=PASS", "read")
        with self.assertRaises(AssertionError):
            check_api(row.replace("131072", "131071"), "complete_vectors=PASS", "read")

    def test_worker_and_stage_integrity(self):
        lines = ["STATE,128,128,0"]
        intervals = []
        for i, role in enumerate([0] * 8 + [1, 2]):
            lines.append(
                f"WORKER,{i},{role},0.1,0,h{i},{4 if role == 0 else 0},0,"
                + ",".join(["2"] * 200)
            )
            intervals.extend(
                f"DIAG,{i},{role},{n},2,0.5,0.5,0.5,0.5" for n in range(200)
            )
        lines.append("triple,read,10,2000,0,0.00002")
        text = "\n".join(lines)
        _, r = parse(text, 1, 10, "read", "legacy")
        self.assertEqual(r["p99"], 2)
        with self.assertRaises(AssertionError):
            parse(text.replace("128,128", "128,127"), 1, 10, "read", "legacy")

        def analyze(records):
            return list(stage_rows("\n".join(records), text, 1, "read", "legacy"))

        self.assertEqual(len(analyze(intervals)), 3)
        for bad in [
            intervals[:-1],
            intervals[:-1] + [intervals[0]],
            [intervals[0].replace("0.5", "0.0")] + intervals[1:],
        ]:
            with self.assertRaises(AssertionError):
                analyze(bad)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("enable Python assertions")
    unittest.main()
