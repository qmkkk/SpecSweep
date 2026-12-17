"""Recursive exact balance intervals and direct multi-destination FM."""

import heapq
import numpy as np
import torch
from numba import njit
from .hypergraph import Hypergraph
from .affine_sweep import optimize_affine_sweep, diverse
from .spectral import solve, reweight, initial_basis
from .fm_refine import parallel_fm


def split_interval(total, k, limits):
    lo, hi = limits
    left = k // 2
    right = k - left
    return max(left * lo, total - right * hi), min(left * hi, total - right * lo)


def induced(g, ids, objective):
    # Distinct pins. Under cut, a net already paid for must disappear.
    # For km1, every additional split of a fragment costs another edge weight.
    ep, ec, _, _ = g.fm_csr
    mapping = np.full(g.n, -1, np.int32)
    mapping[ids] = np.arange(len(ids), dtype=np.int32)
    local = mapping[ec]
    inside = local >= 0
    count = np.add.reduceat(inside.astype(np.int32), ep[:-1])
    keep = count >= 2
    if objective == "cut":
        keep &= count == np.diff(ep)
    if not keep.any():
        return None
    ptr = np.r_[0, np.cumsum(count[keep])].astype(np.int32)
    cells = local[inside & np.repeat(keep, np.diff(ep))]
    return Hypergraph(g.v_weights[ids], g.e_weights[keep], ptr, cells)


@njit(inline="always")
def _contribution(span, a, b, km1):
    change = int(a == 1) - int(b == 0)
    return change if km1 else int(span > 1) - int(span - change > 1)


@njit(cache=True)
def _activate(u, y, vp, ve, counts, span, ew, km1, gain, queues, k):
    src = int(y[u])
    for dst in range(k):
        if dst == src:
            continue
        value = 0
        for j in range(vp[u], vp[u + 1]):
            e = ve[j]
            value += ew[e] * _contribution(span[e], counts[e, src], counts[e, dst], km1)
        gain[u, dst] = value
        heapq.heappush(queues[src * k + dst], (-value, np.int64(u)))


@njit(cache=True, nogil=True)
def _direct(ep, ec, vp, ve, vw, ew, y, k, lo, hi, km1, budget):
    """One pass. Each ordered pair has a heap with lazy stale-gain deletion."""
    n, m = len(y), len(ew)
    counts = np.zeros((m, k), np.int32)
    span = np.zeros(m, np.int32)
    state = np.zeros(n, np.uint8)
    weights = np.zeros(k, np.int64)
    gain = np.zeros((n, k), np.int64)
    queues = [[(np.int64(0), np.int64(-1))] for _ in range(k * k)]
    for q in queues:
        q.pop()
    value = 0
    for e in range(m):
        for j in range(ep[e], ep[e + 1]):
            s = y[ec[j]]
            if counts[e, s] == 0:
                span[e] += 1
            counts[e, s] += 1
        if span[e] > 1:
            value += ew[e] * ((span[e] - 1) if km1 else 1)
            for j in range(ep[e], ep[e + 1]):
                state[ec[j]] = 1
    for u in range(n):
        weights[y[u]] += vw[u]
        if state[u]:
            _activate(u, y, vp, ve, counts, span, ew, km1, gain, queues, k)
    initial = best = value
    saved = steps = 0
    history = np.empty((n, 2), np.int64)
    while steps < n and steps - saved < budget:
        pick = dest = source = -1
        maximum = 0
        for s in range(k):
            if weights[s] <= lo[s]:
                continue
            for d in range(k):
                room = min(weights[s] - lo[s], hi[d] - weights[d])
                if d == s or room <= 0:
                    continue
                q = queues[s * k + d]
                held = [(np.int64(0), np.int64(-1))]
                held.pop()
                while len(q):
                    neg, u = q[0]
                    if state[u] != 1 or -neg != gain[u, d]:
                        heapq.heappop(q)
                        continue
                    if pick >= 0 and -neg < maximum:
                        break
                    if vw[u] > room:
                        held.append(heapq.heappop(q))
                        continue
                    if (
                        pick < 0
                        or -neg > maximum
                        or weights[s] - weights[d] > weights[source] - weights[dest]
                    ):
                        maximum, pick, dest, source = -neg, u, d, s
                    break
                for item in held:
                    heapq.heappush(q, item)
        if pick < 0:
            break
        history[steps, 0], history[steps, 1] = pick, source
        steps += 1
        state[pick] = 2
        weights[source] -= vw[pick]
        weights[dest] += vw[pick]
        value -= maximum
        y[pick] = dest
        for j in range(vp[pick], vp[pick + 1]):
            e = ve[j]
            a, b = counts[e, source], counts[e, dest]
            old = span[e]
            counts[e, source] -= 1
            counts[e, dest] += 1
            span[e] += int(b == 0) - int(a == 1)
            if a > 2 and b > 1:
                continue
            if not km1 and old > 2 and span[e] > 2:
                continue
            for p in range(ep[e], ep[e + 1]):
                u = ec[p]
                if state[u] == 2:
                    continue
                if state[u] == 0:
                    if ep[e + 1] - ep[e] <= 2000:
                        state[u] = 1
                        _activate(u, y, vp, ve, counts, span, ew, km1, gain, queues, k)
                    continue
                s = y[u]
                ns = counts[e, s]
                os = ns + int(s == source) - int(s == dest)
                for d in range(k):
                    if d == s:
                        continue
                    nd = counts[e, d]
                    od = nd + int(d == source) - int(d == dest)
                    delta = _contribution(span[e], ns, nd, km1) - _contribution(old, os, od, km1)
                    if delta:
                        gain[u, d] += ew[e] * delta
                        heapq.heappush(queues[s * k + d], (-gain[u, d], np.int64(u)))
        if value < best:
            best, saved = value, steps
    for j in range(saved, steps):
        y[history[j, 0]] = history[j, 1]
    return initial, best


def refine_kway(
    g,
    y,
    k,
    eps,
    objective="cut",
    balance_mode="hyspec",
    max_passes=12,
    max_bad_moves=None,
    interval=None,
):
    y = np.asarray(y)
    if objective not in ("cut", "km1") or k < 2 or max_passes < 1:
        raise ValueError("invalid direct FM configuration")
    if y.shape != (g.n,) or y.dtype.kind not in "iu" or y.min() < 0 or y.max() >= k:
        raise ValueError("invalid partition")
    y = y.astype(np.int32)
    lo, hi = g.bounds(eps, k=k, mode=balance_mode)
    lo, hi = np.full(k, lo, np.int64), np.full(k, hi, np.int64)
    if interval is not None:
        if k != 2:
            raise ValueError("left interval is binary only")
        total = g.v_weights.sum()
        lo[0], hi[0] = interval
        lo[1], hi[1] = total - hi[0], total - lo[0]
    if not all(lo[s] <= g.v_weights[y == s].sum() <= hi[s] for s in range(k)):
        raise ValueError("infeasible direct FM seed")
    for _ in range(max_passes):
        start, end = _direct(
            *g.fm_csr,
            g.v_weights,
            g.e_weights,
            y,
            k,
            lo,
            hi,
            objective == "km1",
            max_bad_moves or max(400, g.n // 150)
        )
        if end == start:
            break
    return int(end), y


def _packing(weights, k, limits):
    """Fallback for empty graphs or indivisible weights. Group equal weights."""
    lo, hi = limits
    order = np.argsort(-weights, kind="stable")
    y = np.empty(len(weights), np.int32)
    loads = np.zeros(k, np.int64)
    for i in order:
        block = loads.argmin()
        y[i] = block
        loads[block] += weights[i]
    if min(loads) >= lo and max(loads) <= hi:
        return y
    from scipy.optimize import milp, LinearConstraint
    import scipy.sparse as sp

    values, inverse, count = np.unique(weights, return_inverse=True, return_counts=True)
    n = len(values)
    sums = sp.kron(sp.eye(k), values[None, :])
    counts = sp.hstack([sp.eye(n)] * k)
    sol = milp(
        np.zeros(k * n),
        integrality=1,
        constraints=[
            LinearConstraint(sums, lo, hi),
            LinearConstraint(counts, count, count),
            LinearConstraint(sp.kron(sp.eye(k), np.ones((1, n))), 1, np.inf),
        ],
    )
    if not sol.success:
        raise ValueError("no feasible integer packing: " + sol.message)
    layout = np.rint(sol.x).astype(int).reshape(k, n)
    sorted_ids = np.argsort(inverse)
    start = 0
    for j, num in enumerate(count):
        y[sorted_ids[start : start + num]] = np.repeat(np.arange(k), layout[:, j])
        start += num
    return y


def measure(g, y, k, objective):
    if g is None:
        return 0
    if objective == "cut":
        pins = y[g.pin_cells]
        return int(
            g.e_weights[
                np.minimum.reduceat(pins, g.e_ptr[:-1]) != np.maximum.reduceat(pins, g.e_ptr[:-1])
            ].sum()
        )
    value = 0
    for block in range(k):
        value += int(
            g.e_weights[np.logical_or.reduceat(y[g.pin_cells] == block, g.e_ptr[:-1])].sum()
        )
    return value - int(g.e_weights.sum())


def recursive_partition(
    g,
    k,
    eps,
    objective="cut",
    balance_mode="hyspec",
    seed=42,
    mode="full",
    rounds=2,
    dimension=36,
    backend="cuda",
    alpha=0.08,
    gamma=1.0,
    beta=6.0,
    top=12,
    workers=8,
    **search
):
    """Return recursive labels, exact cost and per-stage statistics."""
    from time import perf_counter

    if (
        k < 2
        or k > g.n
        or objective not in ("cut", "km1")
        or mode not in ("affine", "affine_fm", "affine_irls", "full")
    ):
        raise ValueError("invalid recursive configuration")
    limits = g.bounds(eps, k=k, mode=balance_mode)
    info = dict(
        t_spectral=0.0,
        t_sweep=0.0,
        t_fm=0.0,
        t_irls=0.0,
        residual=0.0,
        samples=0,
        feasible_samples=0,
        packing_fallbacks=0,
        splits=0,
    )

    def stage(key, fun, *args, **kw):
        start = perf_counter()
        result = fun(*args, **kw)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        info[key] += perf_counter() - start
        return result

    def visit(h, weights, parts, base):
        if parts == 1:
            if not limits[0] <= weights.sum() <= limits[1]:
                raise ValueError("invalid leaf weight")
            return np.zeros(len(weights), np.int32), 0
        total = int(weights.sum())
        lo, hi = split_interval(total, parts, limits)
        if lo > hi:
            raise ValueError("empty propagated interval")

        def packing():
            info["packing_fallbacks"] += 1
            z = _packing(weights, parts, limits)
            return z, measure(h, z, parts, objective)

        if h is None or len(weights) <= max(4, parts):
            return packing()
        left = parts // 2
        archive = []
        x = None
        info["splits"] += 1
        for r in range(1 + (rounds if mode in ("full", "affine_irls") else 0)):

            def embed():
                if r == 0:
                    return initial_basis(h, min(dimension, h.n - 1), backend, seed + base)
                w = reweight(h, archive, alpha, gamma, beta)
                return solve(
                    h,
                    min(dimension, h.n - 1),
                    weights=w,
                    X_init=x,
                    backend=backend,
                    seed=seed + base + r,
                )

            x, _, res = stage("t_irls" if r else "t_spectral", embed)
            info["residual"] = max(info["residual"], res)
            try:
                candidates, stats = stage(
                    "t_sweep",
                    optimize_affine_sweep,
                    h,
                    torch.as_tensor(x, dtype=torch.float32, device="cuda"),
                    eps,
                    seed + base + r,
                    top=top,
                    interval=(lo, hi),
                    **search
                )
            except ValueError as exc:
                if "no feasible warm direction" not in str(exc):
                    raise
                if archive:
                    break
                return packing()
            for key in stats:
                info[key] += stats[key]
            if mode in ("full", "affine_fm"):
                candidates = stage(
                    "t_fm", parallel_fm, h, candidates, eps, workers, interval=(lo, hi)
                )
            previous = archive[0][0] if archive else np.inf
            archive = diverse(archive + candidates, top)
            if archive[0][0] >= previous:
                break
        for cost, z in archive:
            l, r = np.flatnonzero(z == 0), np.flatnonzero(z == 1)
            if len(l) < left or len(r) < parts - left:
                continue
            try:
                result = np.empty(h.n, np.int32)
                for ids, p, offset in [(l, left, 0), (r, parts - left, left)]:
                    child = induced(h, ids, objective) if p > 1 else None
                    cy, cc = visit(child, weights[ids], p, base + offset)
                    result[ids] = cy + offset
                    cost += cc
                return result, cost
            except ValueError as exc:
                if "no feasible integer packing" not in str(exc):
                    raise
        return packing()

    y, cost = visit(g, g.v_weights, k, 0)
    if cost != measure(g, y, k, objective):
        raise ArithmeticError("recursive accounting mismatch")
    return y, cost, info
