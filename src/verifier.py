"""Independent integer hMETIS verifier. Only NumPy and the standard library."""

import argparse
from dataclasses import dataclass
from fractions import Fraction
from io import StringIO
import json
import lzma
from math import ceil, floor
from numbers import Integral
from pathlib import Path
import unittest

import numpy as np


@dataclass(frozen=True)
class Hypergraph:
    edges: tuple[tuple[int, ...], ...]  # zero-based vertex indices
    edge_weights: tuple[int, ...]
    vertex_weights: tuple[int, ...]

    def statistics(self):
        degrees = list(map(len, self.edges))
        return {
            "V": len(self.vertex_weights),
            "E": len(degrees),
            "TotalDeg": sum(degrees),
            "Sum_deg_ge_100": sum(d for d in degrees if d >= 100),
        }


def _records(lines):
    for line_no, line in enumerate(lines, 1):
        line = line.strip()
        if not line or line.startswith("%"):
            continue
        try:
            row = list(map(int, line.split()))
        except ValueError as exc:
            raise ValueError(f"line {line_no}: expected integers") from exc
        yield line_no, row


def parse_hgr(lines):
    """Read a text stream with one constraint and one-based pin IDs."""
    records = _records(lines)
    _, header = next(records, (0, []))
    if len(header) not in (2, 3):
        raise ValueError("expected header: number_of_edges number_of_vertices [fmt]")
    m, n = header[:2]
    fmt = header[2] if len(header) == 3 else 0
    if m < 0 or n < 1 or fmt not in (0, 1, 10, 11):
        raise ValueError(f"invalid size or unsupported format in {header}")
    edges, weights = [], []
    for i in range(m):
        line, pins = next(records, (0, None))
        if pins is None:
            raise ValueError(f"missing edge {i + 1} of {m}")
        weight = pins.pop(0) if fmt % 2 else 1
        if weight < 0 or not pins or min(pins) < 1 or max(pins) > n:
            raise ValueError(f"line {line}: invalid edge weight or pins")
        edges.append(tuple(v - 1 for v in pins))
        weights.append(weight)
    vertices = [1] * n
    if fmt >= 10:
        for i in range(n):
            line, row = next(records, (0, None))
            if row is None:
                raise ValueError(f"missing vertex weight {i + 1} of {n}")
            if len(row) != 1 or row[0] < 0:
                raise ValueError(f"line {line}: expected one nonnegative vertex weight")
            vertices[i] = row[0]
    extra = next(records, None)
    if extra is not None:
        raise ValueError(f"line {extra[0]}: unexpected extra record")
    return Hypergraph(tuple(edges), tuple(weights), tuple(vertices))


def read_hgr(path):
    """Read a plain .hgr or compressed .hgr.xz file."""
    opener = lzma.open if Path(path).suffix == ".xz" else open
    with opener(path, "rt", encoding="utf-8-sig") as stream:
        first = stream.readline().split()
        stream.seek(0)
        if len(first) == 2 and first[0].isdigit() and int(first[0]) >= 250_000:
            return _compact(stream)
        return parse_hgr(stream)


def verify_partition(graph, y, K, eps, require_non_empty=False):
    """Raise ValueError for malformed inputs. Return both balance tests and non-emptiness for valid y."""
    if isinstance(K, bool) or not isinstance(K, Integral) or K < 1:
        raise ValueError("K must be a positive integer")
    K = int(K)
    eps = Fraction(str(eps))  # Interpret 0.02 as exactly 1/50.
    if eps < 0:
        raise ValueError("eps must be nonnegative")
    n = len(graph.vertex_weights)
    if np.ma.is_masked(y):
        raise ValueError("missing partition label")
    # Object conversion preserves mixed lists such as [0, True] for validation.
    labels = np.asarray(y, dtype=object)
    if labels.shape != (n,):
        raise ValueError(f"expected partition shape ({n},), got {labels.shape}")
    block_weights = [0] * K
    block_counts = [0] * K
    assignment = []
    for i, (label, weight) in enumerate(zip(labels, graph.vertex_weights)):
        if isinstance(label, bool) or not isinstance(label, Integral) or not 0 <= int(label) < K:
            raise ValueError(f"vertex {i + 1}: expected integer in [0, {K - 1}]")
        block = int(label)
        assignment.append(block)
        block_weights[block] += weight
        block_counts[block] += 1

    cutsize = connectivity = 0
    for pins, weight in zip(graph.edges, graph.edge_weights):
        span = len({assignment[v] for v in pins})
        if span > 1:
            cutsize += weight
            connectivity += weight * (span - 1)

    total = sum(block_weights)
    lower = total * (Fraction(1, K) - eps)
    upper = total * (Fraction(1, K) + eps)
    limit = ceil((1 + eps) * total / K)
    non_empty = all(c > 0 for c in block_counts)
    hp_ok = all(lower <= w <= upper for w in block_weights)
    ka_ok = all(w <= limit for w in block_weights)
    return {
        "K": K,
        "eps_exact": str(eps),
        "cutsize": cutsize,
        "connectivity": connectivity,
        "block_weights": block_weights,
        "block_counts": block_counts,
        "all_blocks_non_empty": non_empty,
        "total_weight": total,
        "hyspecpro_tritonpart": {
            "lower_exact": str(lower),
            "upper_exact": str(upper),
            "min_integer": ceil(lower),
            "max_integer": floor(upper),
            "feasible": (hp_ok and non_empty) if require_non_empty else hp_ok,
            "feasible_non_empty": hp_ok and non_empty,
        },
        "kahypar": {
            "max_integer": limit,
            "feasible": (ka_ok and non_empty) if require_non_empty else ka_ok,
            "feasible_non_empty": ka_ok and non_empty,
        },
    }


# Liang, Feng & Ren, arXiv:2607.00055, Table 1, p. 4.
# V, E, TotalDeg, Sum_deg_ge_100. The paper spells segmentation "segmemtation".
TABLE_1 = {
    "sparcT1_core": (91976, 92827, 503922, 138351),
    "neuron": (92290, 125305, 453181, 127232),
    "stereo_vision": (94050, 127085, 414259, 91078),
    "des90": (111221, 139557, 771009, 96847),
    "SLAM_spheric": (113115, 142408, 637880, 37343),
    "cholesky_mc": (113250, 144948, 622678, 201216),
    "segmentation": (138295, 179051, 801427, 43795),
    "bitonic_mesh": (192064, 235328, 1364768, 186557),
    "dart": (202354, 223301, 1133096, 254433),
    "openCV": (217453, 284108, 1273473, 305429),
    "stap_qrd": (240240, 290123, 1260458, 391561),
    "minres": (261359, 320540, 1309022, 250992),
    "cholesky_bdti": (266422, 342688, 1410151, 446869),
    "denoise": (275638, 356848, 1610717, 118249),
    "sparcT2_core": (300109, 302663, 1615849, 501749),
    "gsm_switch": (493260, 507821, 2712782, 1213869),
    "mes_noc": (547544, 577664, 3187553, 936686),
    "LU230": (574372, 669477, 2996579, 1123810),
    "LU_Network": (635456, 726999, 3331887, 801400),
    "sparcT1_chip2": (820886, 821274, 4031921, 1317794),
    "directrf": (931275, 1374742, 4812506, 1007163),
    "bitcoin_miner": (1089284, 1448151, 4557197, 907382),
}


class VerifierTests(unittest.TestCase):
    def check_case(self, text, labels, k, eps, cut, km1, weights, feasible):
        result = verify_partition(parse_hgr(StringIO(text)), labels, k, eps)
        self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), result)
        self.assertEqual((result["cutsize"], result["connectivity"]), (cut, km1))
        self.assertEqual(result["block_weights"], weights)
        self.assertEqual(result["total_weight"], sum(weights))
        hp, ka = result["hyspecpro_tritonpart"], result["kahypar"]
        self.assertEqual((hp["feasible"], ka["feasible"]), feasible)
        return hp, ka

    def test_unweighted(self):
        self.check_case(
            " % header\n3 4\n1 2\n\n2 3 4\n% note\n3 4\n",
            np.array([0, 0, 1, 1], dtype=np.uint8),
            2,
            0.02,
            1,
            1,
            [2, 2],
            (True, True),
        )

    def test_edge_weighted(self):
        hp, ka = self.check_case(
            "3 3 1\n7 1 2\n3 1 3\n5 2 3", [0, 0, 1], 2, 0, 8, 8, [2, 1], (False, True)
        )
        self.assertEqual(
            (hp["lower_exact"], hp["upper_exact"], ka["max_integer"]), ("3/2", "3/2", 2)
        )

    def test_vertex_weighted_boundary(self):
        hp, ka = self.check_case(
            "1 2 10\n1 2\n48\n% weight\n52", [0, 1], 2, 0.02, 1, 1, [48, 52], (True, False)
        )
        self.assertEqual((hp["min_integer"], hp["max_integer"], ka["max_integer"]), (48, 52, 51))

    def test_both_four_way(self):
        self.check_case(
            "3 5 11\n3 1 2 3 4 5\n5 2 3 4\n7 1 5\n1\n2\n3\n3\n1",
            [0, 1, 2, 3, 0],
            4,
            "0.20",
            8,
            19,
            [2, 2, 3, 3],
            (True, True),
        )

    def test_large_weights_and_empty_block(self):
        w = 2**64 + 1
        self.check_case(f"1 2 11\n{w} 1 2\n{w}\n{w}", [0, 2], 3, 0, w, w, [w, 0, w], (False, False))

    def test_empty_block_infeasible_under_kahypar(self):
        g = parse_hgr(StringIO("1 4\n1 2 3 4"))
        res = verify_partition(g, [0, 1, 2, 2], 4, 0.02)
        self.assertFalse(res["all_blocks_non_empty"])
        self.assertEqual(res["block_counts"], [1, 1, 2, 0])
        self.assertTrue(res["kahypar"]["feasible"])
        self.assertFalse(res["kahypar"]["feasible_non_empty"])
        strict = verify_partition(g, [0, 1, 2, 2], 4, 0.02, require_non_empty=True)
        self.assertFalse(strict["kahypar"]["feasible"])
        self.assertFalse(strict["hyspecpro_tritonpart"]["feasible"])

    def test_invalid_partition(self):
        graph = parse_hgr(StringIO("1 2 0\n1 2"))
        for y in (
            [0],
            [0, 1, 2],
            [[0], [1]],
            [0, None],
            [0, np.nan],
            [0, 1.0],
            [-1, 0],
            [0, 2],
            [True, 1],
            np.ma.array([0, 1], mask=[0, 1]),
        ):
            with self.subTest(y=y), self.assertRaises(ValueError):
                verify_partition(graph, y, 2, 0.02)
        for k, eps in ((0, 0), (2.0, 0), (2, -1), (2, np.inf)):
            with self.assertRaises(ValueError):
                verify_partition(graph, [0, 1], k, eps)

    def test_invalid_graph(self):
        for text in (
            "",
            "1 2 2\n1",
            "1 2\n0",
            "1 2\n3",
            "1 2 1\n7",
            "1 2\n1\n2",
            "1 2 10\n1 2\n1",
            "2 2\n1 2",
            "1 2 1\n-2 1",
        ):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_hgr(StringIO(text))


def self_test(include_upstream=False):
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(VerifierTests)
    if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
        raise SystemExit(1)
    root = Path(__file__).resolve().parents[1]
    titan = root / "benchmarks/titan23"
    required = {"sparcT1_core", "neuron", "stereo_vision", "segmentation", "dart", "openCV"}
    if not titan.exists():
        titan = root / "benchmarks/titan23_full"
    paths = {p.stem: p for p in titan.glob("*.hgr")}
    missing = required - paths.keys()
    if missing:
        raise ValueError(f"missing Titan23 files: {sorted(missing)}")
    if include_upstream:
        archives = root / "upstream/HySpecPro/benchmarks/Titan23_benchmark"
        for name in TABLE_1:
            paths.setdefault(name, archives / (name + ".hgr.xz"))
    results = {}
    for name, path in paths.items():
        stats = read_hgr(path).statistics()
        expected = TABLE_1.get(name)
        if tuple(stats.values()) != expected:
            raise ValueError(f"{name}: measured {stats}, Table 1 expected {expected}")
        results[name] = dict(stats, table_1_match=True, file=path.relative_to(root).as_posix())
    ibm = {}
    for path in sorted((root / "benchmarks/ispd98").glob("*.hgr")):
        ibm[path.stem] = read_hgr(path).statistics()
    return {
        "self_test": "PASS",
        "unit_tests": suite.countTestCases(),
        "titan23": results,
        "ispd98": ibm,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graph", nargs="?", help="input .hgr or .hgr.xz")
    parser.add_argument("partition", nargs="?", help="one integer block ID per vertex line")
    parser.add_argument("-k", "--blocks", type=int)
    parser.add_argument("--eps", default="0.02")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument(
        "--include-upstream",
        action="store_true",
        help="also test the remaining Table 1 designs from Git LFS",
    )
    args = parser.parse_args()
    try:
        if args.self_test:
            result = self_test(args.include_upstream)
        elif args.graph:
            graph = read_hgr(args.graph)
            result = graph.statistics()
            if args.partition:
                if args.blocks is None:
                    parser.error("partition verification requires -k")
                with open(args.partition, encoding="utf-8-sig") as stream:
                    labels = [int(line) for line in stream]
                result.update(verify_partition(graph, labels, args.blocks, args.eps))
        else:
            parser.error("provide a graph or --self-test")
    except (OSError, ValueError, lzma.LZMAError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))


class _Edges:
    def __init__(self, pins, ptr):
        self.pins, self.ptr = pins, ptr

    def __len__(self):
        return len(self.ptr) - 1

    def __iter__(self):
        pins = memoryview(self.pins)
        for i in range(len(self)):
            yield pins[self.ptr[i] : self.ptr[i + 1]]


def _compact(stream):
    from array import array

    rows = _records(stream)
    _, (m, n) = next(rows)
    pins, ptr = array("i"), array("q", [0])
    for number, row in rows:
        if min(row) < 1 or max(row) > n:
            raise ValueError(f"line {number}: invalid pins")
        pins.extend(v - 1 for v in row)
        ptr.append(len(pins))
    if len(ptr) != m + 1:
        raise ValueError("edge count mismatch")
    return Hypergraph(_Edges(pins, ptr), (1,) * m, (1,) * n)


if __name__ == "__main__":
    main()
