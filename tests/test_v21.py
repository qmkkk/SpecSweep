import io
import sys
from pathlib import Path
import unittest
import numpy as np
import torch
from src.affine_sweep import AffineSweep, optimize_affine_sweep
from src.hypergraph import Hypergraph, _large_plain
from src.verifier import _compact, parse_hgr, verify_partition
from server_suite.matrix import jobs, MANIFEST
from collections import Counter


class V21(unittest.TestCase):
    def test_lazy(self):
        rng = np.random.default_rng(31)
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        X = torch.tensor(rng.integers(-2, 3, (100, 8)), device=dev, dtype=torch.float32)
        u = torch.tensor(rng.integers(-2, 3, (21, 8)), device=dev, dtype=torch.float32)
        u[1] = -u[0]
        ids = [15, 1, 20, 3, 0, 6, 12]
        for weighted in (False, True):
            v = rng.integers(1, 17, 100) if weighted else np.ones(100, np.int64)
            w = rng.integers(1, 11, 100) if weighted else np.ones(100, np.int64)
            g = Hypergraph(v, w, np.arange(0, 501, 5), rng.integers(100, size=500, dtype=np.int32))
            s = AffineSweep.from_graph(g, X, 0.05, chunk=6)
            cuts, t, y = s(u, partitions=True)
            scores = s(u, partitions=False)
            self.assertEqual(len(scores), 2)
            self.assertTrue(torch.equal(cuts, scores[0]) and torch.equal(t, scores[1]))
            self.assertTrue(torch.equal(y[ids], s.selected(u, t, ids)))
            self.assertEqual(s.selected(u, t, []).shape, (0, 100))

            def opt(lazy):
                return optimize_affine_sweep(
                    g, X, 0.05, lazy=lazy, pop=8, gens=3, chunk=6, warm_random=12
                )

            a, sa = opt(False)
            b, sb = opt(True)
            self.assertEqual(sa, sb)
            self.assertEqual([x for x, _ in a], [x for x, _ in b])
            for (_, p), (_, q) in zip(a, b):
                np.testing.assert_array_equal(p, q)

    def test_compact(self):
        text = "3 5\n% comment\n1 2 4\n\n1 5\n3 3\n"
        ref = parse_hgr(io.StringIO(text))
        compact = _compact(io.StringIO(text))
        self.assertEqual(ref.statistics(), compact.statistics())
        y = [0, 0, 1, 1, 1]
        self.assertEqual(verify_partition(ref, y, 2, 0.1), verify_partition(compact, y, 2, 0.1))
        g = _large_plain(io.BytesIO(text.split("\n", 1)[1].encode()), 3, 5)
        self.assertEqual(g.e_ptr.dtype, np.int64)
        np.testing.assert_array_equal(g.e_cells, [0, 1, 3, 0, 4, 2, 2])

    def test_matrix(self):
        rows = list(jobs("all"))
        self.assertEqual(len(MANIFEST), 30)
        self.assertEqual(len({j["run_id"] for j in rows}), len(rows))
        self.assertEqual(
            Counter(j["phase"] for j in rows),
            dict(
                smoke=6,
                titan23_main=660,
                titan23_ablation=528,
                lhg_scale=144,
                kway=432,
                weighted=216,
                sensitivity=384,
            ),
        )
        for j in rows:
            if j["kway"] > 2:
                self.assertEqual(
                    (j["dims"], j["irls_rounds"], j["balance_mode"]), (24, 1, "kahypar")
                )
