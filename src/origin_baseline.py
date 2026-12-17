"""Binary HySpecPro main projection and refinement port, no DGL dependency.
Algorithm source NVlabs/HySpecPro, 1e9db172, Apache-2.0.
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
"""

import torch
import numpy as np
import cma


class Origin:
    def __init__(self, g, eps, device="cuda"):
        if g.e_weights.max() != 1 or g.v_weights.max() != 1:
            raise ValueError("upstream origin only supports unit weights")
        self.g, self.device = g, device
        self.cells, self.nets = (
            torch.as_tensor(x, dtype=torch.long, device=device) for x in (g.pin_cells, g.pin_nets)
        )
        self.degree = torch.as_tensor(g.degree, device=device)[:, None]
        self.lo, self.hi = g.n * (0.5 - eps), g.n * (0.5 + eps)

    def counts(self, y):
        counts = torch.zeros(self.g.m, y.shape[1], device=self.device)
        return counts.scatter_add_(
            0, self.nets[:, None].expand(-1, y.shape[1]), y.float()[self.cells]
        )

    def score(self, y):
        counts = self.counts(y)
        cut = ((counts > 0) & (counts < self.degree)).sum(0).float()
        ones = y.float().sum(0)
        sizes = torch.stack((self.g.n - ones, ones), 1)
        violation = (torch.relu(sizes - self.hi) + torch.relu(self.lo - sizes)).sum(1)
        return cut + 50.0 * violation, violation

    def search(self, X, seed, runs=5, batch=32, generations=50):
        if X.shape[1] < 36:
            raise ValueError("origin needs at least 36 modes")
        stats = dict(samples=0, feasible_samples=0)
        candidates = []
        for r in range(runs):
            for s in (4, 8, 16, 24, 36):
                es = cma.CMAEvolutionStrategy(
                    np.zeros(2 * s),
                    0.3,
                    dict(popsize=3 * batch, seed=seed + 100 * r + s, verbose=-9, verb_log=0),
                )
                incumbent, bad = float("inf"), 0
                best = None
                for _ in range(generations):
                    trials = es.ask()
                    w = torch.as_tensor(np.array(trials), device=X.device, dtype=X.dtype).view(
                        -1, s, 2
                    )
                    precision = torch.backends.cuda.matmul.allow_tf32
                    try:
                        torch.backends.cuda.matmul.allow_tf32 = True
                        y = ((X[:, :s] @ (w[:, :, 1] - w[:, :, 0]).T) > 0).byte()
                    finally:
                        torch.backends.cuda.matmul.allow_tf32 = precision
                    score, viol = self.score(y)
                    stats["samples"] += len(score)
                    stats["feasible_samples"] += int((viol == 0).sum())
                    if best is None:
                        best, labels = score, y
                    else:
                        labels = torch.where((score < best)[None, :], y, labels)
                        best = torch.minimum(best, score)
                    es.tell(trials, score.cpu().tolist())
                    val = score.min().item()
                    bad = bad + 1 if val >= incumbent else 0
                    incumbent = min(val, incumbent)
                    if bad >= 5:
                        break
                candidates.append(labels[:, best.argsort()[:3]])
        ys = torch.cat(candidates, 1)
        scores, _ = self.score(ys)
        order = scores.argsort()[:32]
        stats["pre_fm_score"] = float(scores[order[0]])
        return ys[:, order], stats

    def refine(self, y, max_passes=10, max_iters=1000):
        # cnt0 = degree - cnt1 is exact for binary labels.
        base, _ = self.score(y)
        sizes = (y == 0).sum(0).float()
        cols = torch.arange(y.shape[1], device=y.device)
        for _ in range(max_passes):
            moved = torch.zeros_like(y, dtype=torch.bool)
            for _ in range(max_iters):
                cnt1 = self.counts(y)
                cnt0 = self.degree - cnt1
                cut = (cnt0 > 0) & (cnt1 > 0)
                gains = torch.empty_like(y, dtype=torch.float32)
                for side, c, other in ((0, cnt0, cnt1), (1, cnt1, cnt0)):
                    contribution = (cut & (c == 1)).float() - (other == 0).float()
                    gain = torch.zeros_like(gains)
                    gain.scatter_add_(
                        0, self.cells[:, None].expand(-1, y.shape[1]), contribution[self.nets]
                    )
                    gains = torch.where(y == side, gain, gains)
                gain, idx = gains.masked_fill_(moved, -torch.inf).max(0)
                trying = gain > 0
                if not trying.any():
                    break
                new = sizes + 2 * y[idx, cols].float() - 1
                other = self.g.n - new
                ok = (
                    trying
                    & (new >= self.lo)
                    & (new <= self.hi)
                    & (other >= self.lo)
                    & (other <= self.hi)
                )
                if ok.any():
                    test = y.clone()
                    test[idx, cols] ^= ok.byte()
                    score, _ = self.score(test)
                    accept = ok & (score < base)
                    if accept.any():
                        y[idx, cols] ^= accept.byte()
                        sizes = torch.where(accept, new, sizes)
                        base = torch.where(accept, score, base)
                        moved[idx, cols] |= accept
                        continue
                    moved[idx, cols] |= ok
                else:
                    moved[idx, cols] |= trying
        return y[:, base.argmin()].cpu().numpy(), float(base.min())
