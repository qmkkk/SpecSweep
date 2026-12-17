"""Exact batched prefix optimization. t counts vertices in block zero."""

import numpy as np
import torch
import cma

INF = torch.iinfo(torch.int64).max


def reconstruct(order, t):
    if not 0 < int(t) < len(order):
        raise ValueError("no feasible prefix")
    y = torch.ones_like(order, dtype=torch.uint8)
    y[order[: int(t)]] = 0
    return y


class AffineSweep:
    def __init__(self, X, pin_cells, pin_nets, v_weights, e_weights, interval, chunk=16):
        self.X = X
        self.cells, self.nets = pin_cells.long(), pin_nets.long()
        self.v, self.w = v_weights.long(), e_weights.long()
        self.unit = bool((self.v == 1).all())
        self.lo, self.hi = interval
        n, m = len(self.v), len(self.w)
        budget = torch.cuda.mem_get_info(X.device)[0] * 0.35 if X.is_cuda else 2**30
        if len(self.cells) > 50_000_000:
            chunk = min(chunk, 2 if budget >= 12 * 2**30 else 1)
        self.chunk = max(1, min(chunk, int(budget / (80 * n + 32 * m + 16 * len(self.cells)))))

    @classmethod
    def from_graph(cls, g, X, eps, chunk=16, balance_mode="hyspec", interval=None):
        return cls(
            X,
            *(
                torch.as_tensor(x, device=X.device)
                for x in (g.pin_cells, g.pin_nets, g.v_weights, g.e_weights)
            ),
            interval if interval is not None else g.bounds(eps, mode=balance_mode),
            chunk,
        )

    def _batch(self, U):
        n, m, b = len(self.v), len(self.w), len(U)
        # Reverse ties as well, so opposite directions give reversed orders.
        sign = U.gather(1, U.abs().argmax(1, keepdim=True)).sign()
        order = torch.argsort((U * sign) @ self.X.T, dim=1, stable=True)
        order = torch.where(sign < 0, order.flip(1), order)
        ranks = torch.empty_like(order)
        ranks.scatter_(1, order, torch.arange(n, device=U.device).expand(b, n))
        pins = ranks.index_select(1, self.cells)
        nets = self.nets.expand(b, -1)
        left = order.new_full((b, m), n)
        right = order.new_zeros((b, m))
        left.scatter_reduce_(1, nets, pins, "amin")
        right.scatter_reduce_(1, nets, pins, "amax")
        delta = torch.zeros_like(order)
        delta.scatter_add_(1, left, self.w.expand(b, -1))
        delta.scatter_add_(1, right, (-self.w).expand(b, -1))
        cuts = delta[:, :-1].cumsum(1)
        if self.unit:
            lo, hi = max(1, self.lo), min(n - 1, self.hi)
            if lo > hi:
                return order.new_full((b,), INF), order.new_zeros(b), order
            best, i = cuts[:, lo - 1 : hi].min(1)
            t = i + lo
        else:
            weight = self.v[order[:, :-1]].cumsum(1)
            best, i = cuts.masked_fill((weight < self.lo) | (weight > self.hi), INF).min(1)
            t = torch.where(best == INF, 0, i + 1)
        return best, t, order

    def selected(self, U, t, ids):
        """Reconstruct selected rows. Replay the exact GEMM block shape for ties."""
        pieces = []
        ids = np.asarray(ids)
        if not len(ids):
            return torch.empty((0, len(self.v)), device=U.device, dtype=torch.uint8)
        for block in np.unique(ids // self.chunk):
            base = int(block) * self.chunk
            rows = np.where(ids // self.chunk == block)[0]
            local = torch.as_tensor(ids[rows] - base, device=U.device)
            u = U[base : base + self.chunk]
            sign = u.gather(1, u.abs().argmax(1, keepdim=True)).sign()
            scores = ((u * sign) @ self.X.T).index_select(0, local)
            order = scores.argsort(dim=1, stable=True)
            order = torch.where(sign.index_select(0, local) < 0, order.flip(1), order)
            right = torch.arange(len(self.v), device=U.device)[None, :] >= t[base + local, None]
            y = torch.empty_like(order, dtype=torch.uint8)
            y.scatter_(1, order, right.byte())
            pieces.append((rows, y))
        if len(pieces) == 1:
            return pieces[0][1]
        perm = np.argsort(np.concatenate([r for r, _ in pieces]))
        return torch.cat([y for _, y in pieces]).index_select(
            0, torch.as_tensor(perm, device=U.device)
        )

    def __call__(self, U, partitions=False):
        outputs = []
        for block in U.split(self.chunk):
            cuts, t, order = self._batch(block)
            result = (cuts, t)
            if partitions:
                right = torch.arange(len(self.v), device=U.device)[None, :] >= t[:, None]
                y = torch.empty_like(order, dtype=torch.uint8)
                y.scatter_(1, order, right.byte())
                result += (y,)
            outputs.append(result)
            del order
        return tuple(torch.cat(x) for x in zip(*outputs))


def diverse(items, limit, fraction=0.002):
    chosen = []
    for item in sorted(items, key=lambda p: p[0]):
        y = item[1]
        threshold = max(1, int(len(y) * fraction))
        for other in chosen:
            d = np.count_nonzero(y != other[1])
            if min(d, len(y) - d) < threshold:
                break
        else:
            chosen.append(item)
            if len(chosen) == limit:
                break
    return chosen


def optimize_affine_sweep(
    g,
    X,
    eps,
    seed=42,
    top=12,
    pop=32,
    gens=18,
    restarts=2,
    chunk=16,
    balance_mode="hyspec",
    interval=None,
    subspaces=(4, 8, 16, 24, 36),
    warm_random=48,
    lazy=True,
    trace=None,
):
    sweep = AffineSweep.from_graph(g, X, eps, chunk, balance_mode, interval)
    s = X.shape[1]
    dims = sorted(set(min(d, s) for d in subspaces if d > 0) | {s})
    axes = np.eye(s)
    i, j = np.triu_indices(min(16, s), 1)
    rng = np.random.default_rng(seed)
    random = [np.pad(rng.standard_normal((warm_random, d)), ((0, 0), (0, s - d))) for d in dims]
    warm = np.vstack([axes, axes[i] + axes[j], axes[i] - axes[j], *random])
    pool = []
    stats = dict(samples=0, feasible_samples=0)

    def evaluate(u):
        nonlocal pool
        unit = u / np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-30)
        directions = torch.as_tensor(unit, device=X.device, dtype=X.dtype)
        if lazy:
            cuts, t = sweep(directions, partitions=False)
        else:
            cuts, t, ys = sweep(directions, partitions=True)
        scores = cuts.cpu().numpy()
        stats["samples"] += len(scores)
        stats["feasible_samples"] += int((scores != INF).sum())
        # Only copy potential archive entries to host, in increasing cut order.
        order = scores.argsort(kind="stable")
        for start in range(0, len(scores), 32):
            ids = order[start : start + 32]
            ids = ids[
                (scores[ids] != INF) & (scores[ids] < (pool[-1][0] if len(pool) >= top else INF))
            ]
            if not len(ids):
                break
            if lazy:
                labels = (
                    torch.cat(
                        [
                            sweep.selected(directions, t, ids[j : j + 8])
                            for j in range(0, len(ids), 8)
                        ]
                    )
                    .cpu()
                    .numpy()
                )
            else:
                labels = ys.index_select(0, torch.as_tensor(ids, device=X.device)).cpu().numpy()
            pool = diverse(
                pool + [(int(scores[k]), y.copy(), unit[k]) for k, y in zip(ids, labels)], top
            )
        return scores, unit

    warm_scores, warm = evaluate(warm)
    if not pool:
        if interval is not None:
            raise ValueError("no feasible warm direction")
        # Even when no sampled order has a feasible prefix, a feasible
        # integer packing can exist. Do not present it as a sweep success.
        from .kway import _packing, measure

        z = _packing(g.v_weights, 2, (sweep.lo, sweep.hi)).astype(np.uint8)
        stats["packing_fallbacks"] = 1
        return [(measure(g, z, 2, "cut"), z)], stats
    best, start = INF, None
    for d in dims:
        local = np.where((warm_scores != INF) & ~np.any(warm[:, d:], axis=1))[0]
        local = local[warm_scores[local].argsort(kind="stable")]
        if len(local) and warm_scores[local[0]] < best:
            best, start = int(warm_scores[local[0]]), warm[local[0]]
        if start is None or d < 2:
            continue
        starts = [start]
        for k in local:
            if len(starts) >= (restarts if d <= 8 else 1):
                break
            if all(abs(warm[k] @ v) < 0.98 for v in starts):
                starts.append(warm[k])
        for r, v in enumerate(starts):
            es = cma.CMAEvolutionStrategy(
                v[:d], 0.18, dict(seed=seed + 100 * d + r, popsize=pop, verbose=-9, verb_log=0)
            )
            value, bad = INF, 0
            for _ in range(gens):
                trials = es.ask()
                scores, u = evaluate(np.pad(np.asarray(trials), ((0, 0), (0, s - d))))
                es.tell(trials, scores.astype(float).tolist())
                winner = scores.argmin()
                val = int(scores[winner])
                if val < best:
                    best, start = val, u[winner]
                bad = 0 if val < value else bad + 1
                value = min(value, val)
                if bad >= 5:
                    break
        if trace is not None:
            trace.append((d, int(best), int(pool[0][0])))
    return [(c, y) for c, y, _ in pool], stats
