"""Matrix-free cell-side solver for the normalized bipartite Laplacian."""

import sys
import numpy as np
import torch
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator, eigsh


def normalized(g, weights=None):
    w = g.e_weights / g.degree if weights is None else weights
    if len(g.pin_cells) > 50_000_000:
        d = np.zeros(g.n)
        data = np.empty(len(g.pin_cells), np.float32)
        scale = np.sqrt(w / g.degree)
        for i in range(0, len(data), 4_000_000):
            sl = slice(i, i + 4_000_000)
            d += np.bincount(g.pin_cells[sl], w[g.pin_nets[sl]], minlength=g.n)
        inv = np.divide(1, np.sqrt(d), out=np.zeros_like(d), where=d > 0)
        for i in range(0, len(data), 4_000_000):
            sl = slice(i, i + 4_000_000)
            data[sl] = scale[g.pin_nets[sl]] * inv[g.pin_cells[sl]]
        a = g.incidence(data)
        a.sum_duplicates()
        return a.T.tocsr(), np.sqrt(d / d.sum())
    d = np.bincount(g.pin_cells, w[g.pin_nets], minlength=g.n)
    inv = np.zeros_like(d)
    np.divide(1, np.sqrt(d), where=d > 0, out=inv)
    a = g.incidence(np.sqrt(w / g.degree)[g.pin_nets] * inv[g.pin_cells])
    a.sum_duplicates()
    return a.T.tocsr(), np.sqrt(d / d.sum())


def reweight(g, pool, alpha=0.08, gamma=1.0, beta=6.0, quality=None):
    if alpha <= 0 or gamma < 0 or beta < 0 or not pool:
        raise ValueError("invalid reweighting parameters")
    freq = np.zeros(g.m)
    cuts = np.array([c for c, _ in pool], float)
    coeff = (
        np.exp(-beta * (cuts - cuts.min()) / max(1.0, cuts.min()))
        if quality is None
        else np.asarray(quality, float)
    )
    if len(coeff) != len(pool) or coeff.min() < 0 or not coeff.sum():
        raise ValueError("invalid quality weights")
    for (_, y), q in zip(pool, coeff / coeff.sum()):
        pins = y[g.e_cells]
        freq += q * (
            np.maximum.reduceat(pins, g.e_ptr[:-1]) != np.minimum.reduceat(pins, g.e_ptr[:-1])
        )
    return (g.e_weights / g.degree) / (alpha + gamma * freq.clip(0, 1))


def sparse_gpu(a, dtype=torch.float32):
    return torch.sparse_csr_tensor(
        a.indptr, a.indices, a.data, dtype=dtype, size=a.shape, device="cuda"
    )


def block_krylov(a, trivial, k, seed, X_init, tol):
    """Restarted Chebyshev-filtered block Krylov with Rayleigh-Ritz extraction."""
    n = a.shape[0]
    width = min(n, ((k + 16) // 16) * 16 + 16)
    b, bt = sparse_gpu(a), sparse_gpu(a.T.tocsr())

    def op(x):
        return b @ (bt @ x)

    def gpu(x):
        return torch.as_tensor(np.ascontiguousarray(x), device="cuda", dtype=b.dtype)

    def small_product(x, y):
        # Tall products in FP32, accumulate the small tiles in FP64.
        rows = 2048
        stop = len(x) // rows * rows
        a, b = (v[:stop].reshape(-1, rows, width) for v in (x, y))
        result = torch.bmm(a.transpose(1, 2), b).sum(0, dtype=torch.float64)
        if stop < len(x):
            result += (x[stop:].T @ y[stop:]).double()
        return result.cpu().numpy()

    def ortho(x):
        gram = small_product(x, x)
        l = np.linalg.cholesky(gram + np.eye(width) * 1e-8)
        return x @ gpu(np.linalg.inv(l.T))

    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, width)).astype("f") / np.float32(np.sqrt(n))
    x[:, 0] = trivial
    if X_init is not None:
        x[:, 1 : k + 1] = X_init[:, :k]
    x = ortho(gpu(x))
    constant = gpu(trivial)
    best = np.inf
    for it in range(28):
        # Lock the analytic Perron vector even when a component has a
        # very small spectral gap. Cholesky QR preserves the first column.
        x[:, 0] = constant
        x = ortho(x)
        z = op(x)
        h = small_product(x, z)
        h[:, 0] = 0
        h[0, :] = 0
        h[0, 0] = 1.01
        vals, q = np.linalg.eigh((h + h.T) / 2)
        vals[-1] = 1.0
        q = gpu(q[:, ::-1])
        x = x @ q
        resid = torch.linalg.vector_norm(
            (z @ q)[:, : k + 1] - x[:, : k + 1] * gpu(vals[::-1][: k + 1]), dim=0
        )
        error = resid.max().item()
        if error < best:
            best, saved, saved_lam = error, x[:, : k + 1].contiguous(), vals[::-1][: k + 1].copy()
        if best < tol * 0.75:
            break
        # Map unwanted spectrum [0, cutoff] to [-1,1]. Limit amplification
        # at one to keep the block numerically independent before QR.
        cutoff = np.clip(vals[min(3, width - 1)], 0.5, 0.99999)
        steps = min(70, max(2, int(5 / np.arccosh(2 / cutoff - 1))))
        old = x
        x = op(x).mul_(2 / cutoff).sub_(old)
        for _ in range(steps - 1):
            old, x = x, op(x).mul_(4 / cutoff).add_(x, alpha=-2).sub_(old)
        x = ortho(ortho(x))
    if not np.isfinite(best) or best > 1e-2:
        raise RuntimeError(f"CUDA solve diverged: {best}")
    return saved.cpu().numpy(), saved_lam, float(best)


def solve(g, k=36, weights=None, X_init=None, backend="cuda", seed=42, tol=5e-4):
    a, trivial = normalized(g, weights)
    at = a.T.tocsr() if backend == "scipy" else None

    def op(x):
        return a @ (at @ x)

    if backend == "cuda":
        if g.n <= 128:
            # Tiny recursive leaves fit a full Rayleigh-Ritz extraction.
            b = sparse_gpu(a)
            h = (b @ sparse_gpu(a.T.tocsr()).to_dense()).double().cpu().numpy()
            vals, x = np.linalg.eigh((h + h.T) * 0.5)
            vals = vals[::-1][1 : k + 1]
            x = x[:, ::-1][:, 1 : k + 1].copy()
            return (
                x,
                1 - np.sqrt(vals.clip(0, 1)),
                float(np.linalg.norm(h @ x - x * vals, axis=0).max()),
            )
        try:
            x, vals, residual = block_krylov(a, trivial, k, seed, X_init, tol)
        except RuntimeError as exc:
            if "diverged" not in str(exc):
                raise
            print(f"{exc}, retrying with ARPACK", flush=True, file=sys.stderr)
            return solve(g, k, weights, X_init, "scipy", seed, tol)
        return x[:, 1:].copy(), 1 - np.sqrt(vals[1:].clip(0, 1)), residual
    elif backend == "scipy":
        rng = np.random.default_rng(seed)
        v = rng.standard_normal(g.n)
        if X_init is not None:
            v = X_init @ rng.normal(size=X_init.shape[1]) + trivial + 1e-4 * v
        vals, x = eigsh(
            LinearOperator((g.n, g.n), matvec=op, dtype=float),
            k=k + 1,
            which="LA",
            tol=tol * 0.01,
            v0=v,
        )
        vals, x = vals[::-1], x[:, ::-1]
    else:
        raise ValueError(backend)
    residual = np.linalg.norm(op(x) - x * vals, axis=0).max()
    if not np.isfinite(residual) or residual >= tol:
        raise RuntimeError(f"{backend} residual {residual} >= {tol}")
    return x[:, 1:].copy(), 1 - np.sqrt(vals[1:].clip(0, 1)), float(residual)


def initial_basis(g, k, backend, seed, tol=5e-4):
    # Reuse a byte-identical initial basis across independent CLI modes.
    # CUDA sparse reduction order can rotate clustered eigenvectors.
    from pathlib import Path
    import hashlib, tempfile, os

    if os.environ.get("SPECSWEEP_NO_CACHE") == "1":
        return solve(g, k, backend=backend, seed=seed, tol=tol)
    root = Path(__file__).resolve().parents[1] / ".cache" / "basis_v2"
    root.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(repr((g.n, g.m, k, backend, seed, tol, torch.__version__)).encode())
    key.update(Path(__file__).read_bytes())
    for a in (g.e_ptr, g.e_cells, g.v_weights, g.e_weights):
        key.update(np.ascontiguousarray(a))
    path = root / (key.hexdigest() + ".npz")
    if path.exists():
        with np.load(path, allow_pickle=False) as z:
            return z["x"], z["vals"], float(z["res"])
    x, vals, res = solve(g, k, backend=backend, seed=seed, tol=tol)
    with tempfile.NamedTemporaryFile(dir=root, delete=False) as tmp:
        np.savez(tmp, x=x, vals=vals, res=res)
    os.replace(tmp.name, path)
    return x, vals, res
