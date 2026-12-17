import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from src.hypergraph import load_hgr
from src.verifier import read_hgr, verify_partition
from src.fm_refine import refine
from src.kway import refine_kway, measure, split_interval, induced
from src.specsweep import run
from src.spectral import reweight
from src.affine_sweep import optimize_affine_sweep
import numpy as np
import torch


class V2(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory(dir=".")
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "toy.hgr"
        rng = np.random.default_rng(10)
        with self.path.open("w") as f:
            print(80, 64, 11, file=f)
            for i in range(80):
                print(rng.integers(1, 11), *rng.choice(64, 5, replace=False) + 1, file=f)
            for i in range(64):
                print(1 + i % 4, file=f)
        self.g = load_hgr(self.path)
        self.ref = read_hgr(self.path)

    def test_activation(self):
        # Moving 1 or 2 alone costs one. Moving both improves by four.
        self.path.write_text("3 6 1\n4 1 4 5 6\n5 1 2\n10 4 5 6\n")
        g = load_hgr(self.path)
        cut, y = refine(g, [0, 0, 0, 1, 1, 1], 0.34, max_passes=1)
        self.assertEqual(cut, 0)
        self.assertEqual(y[1], 1)

    def test_frequency(self):
        g = self.g
        y = np.zeros(g.n, np.uint8)
        z = y.copy()
        z[g.e_cells[0]] = 1
        w = reweight(g, [(5, y), (10, z)], beta=6)
        self.assertAlmostEqual(w[0], g.e_weights[0] / g.degree[0] / (0.08 + 1 / (1 + np.exp(6))))

    def test_nested(self):
        X = torch.randn(64, 16, generator=torch.Generator().manual_seed(42))
        pool, stats = optimize_affine_sweep(self.g, X, 0.05, gens=3, pop=8, balance_mode="kahypar")
        self.assertGreater(stats["feasible_samples"], 0)
        for cut, y in pool:
            report = verify_partition(self.ref, y, 2, 0.05)
            self.assertEqual(report["cutsize"], cut)
            self.assertTrue(report["kahypar"]["feasible"])

    def test_dynamic_kway(self):
        for k in [2, 4, 8, 16]:
            for objective in ["km1", "cut"]:
                y = np.arange(64) // (64 // k)
                value, z = refine_kway(self.g, y, k, 0.05, objective)
                rep = verify_partition(self.ref, z, k, 0.05)
                self.assertTrue(rep["hyspecpro_tritonpart"]["feasible"])
                self.assertEqual(value, rep["cutsize" if objective == "cut" else "connectivity"])
                self.assertLessEqual(value, measure(self.g, y, k, objective))

    def test_tree(self):
        self.assertEqual(split_interval(100, 3, (30, 36)), (30, 36))
        for k in [2, 3, 4, 8, 16]:
            for mode in ["kahypar", "hyspec"]:
                for objective in ["cut", "km1"]:
                    info, y = run(
                        self.path,
                        kway=k,
                        k=6,
                        eps=0.10,
                        objective=objective,
                        balance_mode=mode,
                        gens=1,
                        pop=6,
                        restarts=1,
                        top=2,
                        warm_random=4,
                        irls_rounds=1,
                        subspaces=(4, 6),
                    )
                    check = verify_partition(self.ref, y, k, 0.10)
                    self.assertTrue(info["feasible_" + mode])
                    self.assertEqual(info["cut_size"], check["cutsize"])
                    self.assertEqual(info["connectivity"], check["connectivity"])
                    if k > 2:
                        for variant, before, after, best in info["tree_history"]:
                            self.assertLessEqual(after, before)
                            self.assertLessEqual(best, after)

    def test_monotone(self):
        values = []
        for mode in ("affine", "affine_fm", "full"):
            r, _ = run(self.path, k=8, mode=mode, gens=2, pop=6, top=4)
            values.append(r["cut_size"])
        self.assertEqual(values, sorted(values, reverse=True))
