import unittest
from dataclasses import replace
from time import perf_counter
from src.hypergraph import load_hgr
from src.spectral import solve
from src.affine_sweep import AffineSweep
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh
import numpy as np
import torch
from src.fm_refine import parallel_fm
from src.verifier import read_hgr, verify_partition
from scipy.linalg import subspace_angles

IBM = "benchmarks/ispd98/ibm01.hgr"
from server_suite.matrix import raw_path

SPARC = str(raw_path("sparcT1_core"))


class CoreTests(unittest.TestCase):
    def test_1_spectral(self):
        g = load_hgr(IBM)
        k = 8
        t = perf_counter()
        x, l, r = solve(g, k, backend="scipy", tol=1e-8)
        reduced = perf_counter() - t
        t = perf_counter()
        # Assemble independently of the reduced normalization code.
        a = sp.csr_matrix((1.0 / g.degree[g.pin_nets], (g.pin_cells, g.pin_nets)), shape=(g.n, g.m))
        adj = sp.bmat([[None, a], [a.T, None]], format="csr")
        scale = sp.diags(1.0 / np.sqrt(adj.sum(1).A1))
        L = sp.eye(g.n + g.m, format="csr") - scale @ adj @ scale
        vals, z = eigsh(
            L, k=k + 1, which="SA", tol=1e-9, v0=np.random.default_rng(42).normal(size=L.shape[0])
        )
        explicit = perf_counter() - t
        angle = subspace_angles(x, z[: g.n, 1:]).max()
        err = abs(vals[1:] - l).max()
        print(
            f"ibm01 eigen error={err} angle={angle} residual={r} reduced={reduced}s explicit={explicit}s speedup={explicit/reduced}x"
        )
        self.assertLess(max(angle, err), 1e-4)

    def test_2_sweep_and_fm(self):
        for path, weighted in [(IBM, False), (IBM, True), (SPARC, False)]:
            g, ref = load_hgr(path), read_hgr(path)
            rng = np.random.default_rng(42)
            if weighted:
                g.v_weights = rng.integers(1, 10, g.n)
                g.e_weights = rng.integers(1, 8, g.m)
                ref = replace(
                    ref,
                    vertex_weights=tuple(g.v_weights.tolist()),
                    edge_weights=tuple(g.e_weights.tolist()),
                )
            torch.manual_seed(42)
            X = torch.randn(g.n, 8, device="cuda")
            U = torch.randn(20 if path == IBM else 8, 8, device="cuda")
            f = AffineSweep.from_graph(g, X, 0.02)
            cuts, t, ys = [a.cpu().numpy() for a in f(U, True)]
            pool = list(zip(cuts, ys))
            for i, (cut, y) in enumerate(pool):
                result = verify_partition(ref, y, 2, 0.02)
                self.assertEqual(result["cutsize"], cut)
                self.assertTrue(result["hyspecpro_tritonpart"]["feasible"])
                self.assertEqual((y == 0).sum(), t[i])
                # Independent sorted endpoint histogram on CPU.
                if path == IBM:
                    score = (U[i : i + 1] * U[i, U[i].abs().argmax()].sign()) @ X.T
                    order = score.cpu().numpy().ravel().argsort(kind="stable")
                    if U[i, U[i].abs().argmax()] < 0:
                        order = order[::-1]
                    self.assertTrue(np.all(y[order[: t[i]]] == 0))
                    pins = order.argsort()[g.pin_cells]
                    l = np.minimum.reduceat(pins, g.e_ptr[:-1])
                    r = np.maximum.reduceat(pins, g.e_ptr[:-1])
                    d = np.bincount(l, g.e_weights, g.n) - np.bincount(r, g.e_weights, g.n)
                    w = g.v_weights[order].cumsum()
                    lo, hi = g.bounds(0.02)
                    self.assertEqual(d.cumsum()[(lo <= w) & (w <= hi)].min(), cut)
            improved = parallel_fm(g, pool[:8], 0.02)
            for cut, y in improved:
                result = verify_partition(ref, y, 2, 0.02)
                self.assertEqual(result["cutsize"], cut)
                self.assertTrue(result["hyspecpro_tritonpart"]["feasible"])
            self.assertLessEqual(improved[0][0], min(cuts[:8]))
            print(path, weighted, len(pool), "sweep and", len(improved), "FM exact")


if __name__ == "__main__":
    unittest.main()
