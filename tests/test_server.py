"""Small CPU-only tests for server reporting, including failure paths."""

import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server_suite"))
import matrix as mx
import aggregate_results as ag


class Server(unittest.TestCase):
    def test_grouping(self):
        rows = []
        for j in mx.jobs("kway"):
            if j["kway"] != 4 or j["objective"] != "km1":
                continue
            sp = j["method"] == mx.SS
            rows.append(
                dict(
                    j,
                    cut_size=150 if sp else 100,
                    connectivity=180 if sp else 200,
                    t_total=1,
                    wall_seconds=1 if sp else 2,
                )
            )
        summary, pairs, _ = ag.summarize(rows)
        self.assertEqual(len(summary), 24)
        self.assertEqual(len(pairs), 1)
        self.assertEqual(pairs[0]["designs"], 12)
        self.assertAlmostEqual(pairs[0]["mean_objective_improvement_pct"], 10)
        self.assertAlmostEqual(pairs[0]["geomean_wall_speedup"], 2)
        self.assertLess(pairs[0]["wilcoxon_two_sided_p"], 0.05)
        with self.assertRaisesRegex(ValueError, "unmatched trials"):
            ag.summarize(rows[:-1])

    def test_checkpoint(self):
        j = next(mx.jobs("smoke"))
        with TemporaryDirectory(dir=".") as tmp, patch.object(mx, "OUT", Path(tmp)):
            p = mx.artifact(j)
            p.parent.mkdir(parents=True)
            p.write_bytes(b"original")
            r = dict(
                j, status="ok", verified=True, feasible_hyspec=True, solution_sha256=mx.digest(p)
            )
            self.assertTrue(mx.complete(j, r))
            self.assertFalse(mx.complete(j, dict(r, status="timeout")))
            self.assertFalse(mx.complete(j, dict(r, feasible_hyspec=False)))
            p.write_bytes(b"modified")
            self.assertFalse(mx.complete(j, r))
