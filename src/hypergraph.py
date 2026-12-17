"""Positive integer, single-constraint hMETIS input."""

from dataclasses import dataclass
from fractions import Fraction
from math import ceil, floor
import lzma
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix


def bounds(total, eps, k=2, convention="hyspec", mode=None):
    convention = mode or convention
    total = int(total)
    e = Fraction(str(eps))
    if e < 0 or k < 2:
        raise ValueError("invalid balance parameters")
    if convention == "kahypar":
        upper = ceil((1 + e) * total / k)
        return max(0, total - (k - 1) * upper), upper
    if convention != "hyspec":
        raise ValueError(convention)
    return ceil(total * (Fraction(1, k) - e)), floor(total * (Fraction(1, k) + e))


@dataclass
class Hypergraph:
    v_weights: np.ndarray
    e_weights: np.ndarray
    e_ptr: np.ndarray
    e_cells: np.ndarray

    def __post_init__(self):
        self.n, self.m = len(self.v_weights), len(self.e_weights)
        if max(self.n, self.m, len(self.e_cells)) >= 2**31:
            raise ValueError("pin/vertex/net indices exceed supported range")
        self.pin_cells = self.e_cells
        self.degree = np.diff(self.e_ptr)
        if (
            self.m == 0
            or self.degree.min() < 1
            or self.e_ptr[-1] != len(self.e_cells)
            or self.e_cells.min() < 0
            or self.e_cells.max() >= self.n
        ):
            raise ValueError("empty net or invalid vertex IDs")
        for w in (self.v_weights, self.e_weights):
            if w.min() <= 0 or int(w.max()) * len(w) >= 2**63 - 1:
                raise ValueError("positive int64-safe weights required")
        self.pin_nets = np.repeat(np.arange(self.m, dtype=np.int32), self.degree)
        a = self.incidence(np.ones(len(self.e_cells), np.int8))
        b = a.T.tocsr()
        self.v_ptr, self.v_nets = b.indptr.astype(np.int64, copy=False), b.indices
        # Repeated incidences affect spectral degrees but not cut membership.
        a.sum_duplicates()
        if a.nnz != len(self.e_cells):
            b = a.T.tocsr()
        self.fm_csr = (a.indptr, a.indices, b.indptr, b.indices)

    def incidence(self, data=None):
        if data is None:
            data = np.ones(len(self.e_cells), dtype=np.float64)
        return csr_matrix((data, self.e_cells.copy(), self.e_ptr.copy()), shape=(self.m, self.n))

    def bounds(self, eps, **kw):
        return bounds(self.v_weights.sum(), eps, **kw)


def load_hgr(path):
    opener = lzma.open if Path(path).suffix == ".xz" else open
    with opener(path, "rb") as f:
        first = f.readline().split()
        if len(first) == 2 and first[0].isdigit() and int(first[0]) >= 250_000:
            return _large_plain(f, int(first[0]), int(first[1]))
        f.seek(0)
        rows = [s for s in f.read().splitlines() if s.strip() and not s.lstrip().startswith(b"%")]
    m, n, *fmt = map(int, rows[0].split())
    code = fmt[0] if fmt else 0
    if len(fmt) > 1 or code not in (0, 1, 10, 11) or len(rows) != 1 + m + (n if code >= 10 else 0):
        raise ValueError("invalid hgr format or record count")
    edges = rows[1 : m + 1]
    if code % 2:
        pairs = [s.split(None, 1) for s in edges]
        ew = np.array([int(w) for w, _ in pairs], np.int64)
        edges = [s for _, s in pairs]
    else:
        ew = np.ones(m, np.int64)
    vw = np.array([int(s) for s in rows[m + 1 :]], np.int64) if code >= 10 else np.ones(n, np.int64)
    ptr = np.empty(m + 1, np.int64)
    ptr[0] = 0
    np.cumsum([len(s.split()) for s in edges], out=ptr[1:])
    if ptr[-1] >= 2**31:
        raise ValueError("pin overflow")
    cells = np.fromstring(b" ".join(edges).decode("ascii"), sep=" ", dtype=np.int32) - 1
    return Hypergraph(vw, ew, ptr, cells)


def _large_plain(f, m, n):
    # Keep text and integer conversion bounded even for the 283M-pin HV15R.
    from array import array

    buf = array("i")
    ptr = np.zeros(m + 1, np.int64)
    pos = 0
    while True:
        batch = f.readlines(1 << 20)
        if not batch:
            break
        lines = [s for s in batch if s.strip() and not s.lstrip().startswith(b"%")]
        if not lines:
            continue
        degrees = [len(s.split()) for s in lines]
        data = np.fromstring(b" ".join(lines).decode("ascii"), sep=" ", dtype=np.int64)
        if sum(degrees) != len(data) or data.min() < 1 or data.max() > n or pos + len(lines) > m:
            raise ValueError("invalid large input")
        if len(buf) + len(data) >= 2**31:
            raise ValueError("pin overflow")
        ptr[pos + 1 : pos + 1 + len(lines)] = len(buf) + np.cumsum(degrees, dtype=np.int64)
        pos += len(lines)
        buf.frombytes((data - 1).astype(np.int32).tobytes())
    if pos != m or buf.itemsize != 4:
        raise ValueError("invalid pin representation")
    return Hypergraph(np.ones(n, np.int64), np.ones(m, np.int64), ptr, np.frombuffer(buf, np.int32))
