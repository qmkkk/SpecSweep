import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
import lzma
from src.hypergraph import load_hgr, bounds, np
from src.affine_sweep import AffineSweep, INF, torch, reconstruct
from src.fm_refine import refine
from src.verifier import verify_partition, parse_hgr
from src.spectral import reweight


class EdgeTests(unittest.TestCase):
    def test_formats_and_rollback(self):
        rng = np.random.default_rng(123)
        with TemporaryDirectory(dir=".") as temp:
            path = Path(temp) / "toy.hgr.xz"
            for fmt in (0, 1, 10, 11):
                for example in range(25):
                    lines = ["% example", f"20 16 {fmt}", ""]
                    for i in range(20):
                        pins = rng.integers(1, 17, size=rng.integers(1, 9))
                        prefix = str(rng.integers(1, 50)) + " " if fmt % 2 else ""
                        lines.append(prefix + " ".join(map(str, pins)))
                    if fmt >= 10:
                        lines.extend(map(str, rng.integers(1, 6, size=16)))
                    path.write_bytes(lzma.compress("\n".join(lines).encode(), preset=0))
                    g, ref = load_hgr(path), parse_hgr(lines)
                    np.testing.assert_array_equal(g.v_weights, ref.vertex_weights)
                    np.testing.assert_array_equal(g.e_weights, ref.edge_weights)
                    y = np.arange(16) % 2
                    result = verify_partition(ref, y, 2, 0.3)
                    self.assertTrue(result["hyspecpro_tritonpart"]["feasible"])
                    cut, z = refine(g, y, 0.3, expand=bool(example % 2))
                    check = verify_partition(ref, z, 2, 0.3)
                    self.assertTrue(check["hyspecpro_tritonpart"]["feasible"])
                    self.assertEqual(check["cutsize"], cut)
                    self.assertLessEqual(cut, result["cutsize"])
                    self.assertTrue((reweight(g, [(cut, z)]) > 0).all())

    def test_interval_and_empty_prefix(self):
        self.assertEqual(bounds(100, 0.02), (48, 52))
        self.assertEqual(bounds(100, 0.02, convention="kahypar"), (49, 51))
        self.assertEqual(bounds(101, 0.02, 4, "kahypar"), (23, 26))
        x = torch.tensor([[-1.0], [0.0], [0.0], [1.0]])
        v = torch.tensor([1, 1, 2, 6])
        sweep = AffineSweep(x, torch.arange(4), torch.zeros(4), v, torch.tensor([3]), (5, 5))
        cuts, t = sweep(torch.tensor([[1.0], [-1.0]]))
        self.assertEqual(cuts.tolist(), [INF, INF])
        self.assertEqual(t.tolist(), [0, 0])
        with self.assertRaises(ValueError):
            reconstruct(torch.arange(4), t[0])
        sweep.lo, sweep.hi = 4, 6
        c, t, z = sweep(torch.tensor([[1.0], [-1.0]]), True)
        self.assertEqual(c.tolist(), [3, 3])
        self.assertEqual(t.tolist(), [3, 1])
        self.assertTrue(torch.equal(z[0], 1 - z[1]))
