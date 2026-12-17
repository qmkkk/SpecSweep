"""SpecSweep weighted partitioning API and CLI. All reported solutions are verified."""

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import verifier
from src.hypergraph import load_hgr
from src.spectral import solve, reweight, initial_basis
from src.affine_sweep import optimize_affine_sweep, diverse
from src.fm_refine import parallel_fm
from src.origin_baseline import Origin
import numpy as np
import torch

MODES = ("affine", "affine_fm", "affine_irls", "full", "origin")


def timed(func, *args, **kwargs):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t = perf_counter()
    result = func(*args, **kwargs)
    torch.cuda.synchronize()
    return result, perf_counter() - t, torch.cuda.max_memory_allocated() / 2**20


def initial(g, k, backend, seed, cache=False):
    x, _, res = (initial_basis if cache else solve)(g, k, backend=backend, seed=seed, tol=5e-5)
    return torch.as_tensor(x, dtype=torch.float32, device="cuda"), res


def feedback(g, pool, X, alpha, gamma, backend, seed, beta=6.0):
    w = reweight(g, pool, alpha, gamma, beta)
    x, _, res = solve(g, X.shape[1], weights=w, X_init=X.cpu().numpy(), backend=backend, seed=seed)
    return torch.as_tensor(x, device=X.device, dtype=X.dtype), res


class Study:
    """Share the exact initial basis and measured common stages across ablations."""

    def __init__(self, path, k=36, seed=42, backend="cuda", cache=False):
        self.path, self.seed, self.backend = Path(path), seed, backend
        torch.manual_seed(seed)
        torch.backends.cuda.matmul.allow_tf32 = False
        self.g, self.load, _ = timed(load_hgr, path)
        (self.X, self.res), self.spec, self.peak = timed(
            initial, self.g, min(k, self.g.n - 1), backend, seed, cache
        )
        self.ref, self.parse, _ = timed(verifier.read_hgr, path)

    def run_modes(
        self,
        eps,
        modes=MODES,
        rounds=2,
        beta=6.0,
        balance_mode="hyspec",
        alpha=0.08,
        gamma=1.0,
        top=12,
        workers=8,
        origin_runs=5,
        origin_batch=32,
        **search
    ):
        g, X = self.g, self.X
        if rounds < 0 or any(mode not in MODES for mode in modes):
            raise ValueError("invalid mode or round count")
        shared = {}
        for mode in modes:
            costs = dict(
                t_load=self.load,
                t_spectral=self.spec,
                t_sweep=0.0,
                t_fm=0.0,
                t_irls=0.0,
                t_verify=self.parse,
            )
            info = dict(
                design=self.path.name.split(".hgr")[0],
                mode=mode,
                eps=eps,
                balance_mode=balance_mode,
                seed=self.seed,
                residual=self.res,
                peak_vram_mb=self.peak,
                samples=0,
                feasible_samples=0,
            )

            def stage(name, fn, *args, key=None, **kw):
                if key is not None and key in shared:
                    result, t, peak = shared[key]
                else:
                    result, t, peak = timed(fn, *args, **kw)
                    if key is not None:
                        shared[key] = result, t, peak
                costs[name] += t
                info["peak_vram_mb"] = max(info["peak_vram_mb"], peak)
                return result

            if mode == "origin":
                if balance_mode != "hyspec":
                    raise ValueError("origin uses only hyspec balance")
                origin = stage("t_sweep", Origin, g, eps)
                ys, stats = stage("t_sweep", origin.search, X, self.seed, origin_runs, origin_batch)
                info.update(stats)
                before = stage(
                    "t_verify", verifier.verify_partition, self.ref, ys[:, 0].cpu().numpy(), 2, eps
                )
                info.update(
                    pre_fm_cut=before["cutsize"],
                    pre_fm_feasible=before["hyspecpro_tritonpart"]["feasible"],
                )
                y, score = stage("t_fm", origin.refine, ys)
                info["penalized_score"] = score
                estimate = None
            else:
                x = X
                archive = []
                history = []
                incumbents = []
                num = rounds if mode in ("full", "affine_irls") else 0
                for r in range(num + 1):
                    if r:
                        x, res = stage(
                            "t_irls",
                            feedback,
                            g,
                            archive,
                            x,
                            alpha,
                            gamma,
                            self.backend,
                            self.seed + r,
                            beta,
                        )
                        info["residual"] = max(info["residual"], res)
                    pool, stats = stage(
                        "t_sweep",
                        optimize_affine_sweep,
                        g,
                        x,
                        eps,
                        self.seed + r,
                        top=top,
                        balance_mode=balance_mode,
                        key=None if r else "initial",
                        **search
                    )
                    for key, val in stats.items():
                        info[key] = info.get(key, 0) + val
                    raw = pool[0][0]
                    if mode in ("affine_fm", "full"):
                        pool = stage(
                            "t_fm",
                            parallel_fm,
                            g,
                            pool,
                            eps,
                            workers,
                            balance_mode=balance_mode,
                            key=None if r else "fm",
                        )
                    history.append((raw, pool[0][0]))
                    archive = diverse(archive + pool, top)
                    incumbents.append(archive[0][0])
                info["incumbents"] = incumbents
                estimate, y = archive[0]
                info["round_cuts"] = history
            check = stage("t_verify", verifier.verify_partition, self.ref, y, 2, eps)
            hp = check["hyspecpro_tritonpart"]["feasible"]
            if estimate is None and hp and score != check["cutsize"]:
                raise ArithmeticError("origin score does not match independent cut")
            if estimate is not None and (
                estimate != check["cutsize"]
                or not (hp if balance_mode == "hyspec" else check["kahypar"]["feasible"])
            ):
                raise ArithmeticError("cut or balance verification failed")
            info.update(
                cut_size=check["cutsize"],
                connectivity=check["connectivity"],
                feasible_hyspec=hp,
                feasible_kahypar=check["kahypar"]["feasible"],
                block_weights=check["block_weights"],
                max_imbalance=max(
                    abs(w / check["total_weight"] - 0.5) for w in check["block_weights"]
                ),
                t_total=sum(costs.values()),
                **costs
            )
            yield info, y


def run(
    path,
    mode="full",
    eps=0.02,
    seed=42,
    k=36,
    backend="cuda",
    kway=2,
    objective="cut",
    balance_mode="hyspec",
    irls_rounds=None,
    kway_dims=None,
    kway_irls=None,
    **kw
):
    if kway < 2 or objective not in ("cut", "km1") or k < 1:
        raise ValueError("invalid objective or dimensions")
    if irls_rounds is not None:
        kw["rounds"] = irls_rounds
    if kw.get("rounds", 2) < 0:
        raise ValueError("rounds must be nonnegative")
    if kway == 2:
        row, y = next(
            Study(path, k, seed, backend, cache=True).run_modes(
                eps, [mode], balance_mode=balance_mode, **kw
            )
        )
        row.update(kway=2, objective=objective)
        return row, y
    if kway_dims is not None:
        k = kway_dims
    if kway_irls is not None:
        kw["rounds"] = kway_irls
    if k < 1 or kw.get("rounds", 2) < 0:
        raise ValueError("invalid K-way budget")
    from src.kway import recursive_partition, refine_kway

    kw.pop("origin_runs", None)
    kw.pop("origin_batch", None)
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    g = load_hgr(path)
    load = perf_counter() - start
    t = perf_counter()
    ref = verifier.read_hgr(path)
    verify_time = perf_counter() - t
    # Different split choices give different subproblems. Compare complete
    # trees to protect the global incumbent, not just each local split.
    plans = {
        "affine": ["affine"],
        "affine_fm": ["affine", "affine_fm"],
        "affine_irls": ["affine", "affine_irls"],
        "full": ["affine", "affine_fm", "full"],
    }
    if mode not in plans:
        raise ValueError("origin is binary")
    best = np.inf
    times = {}
    history = []
    field = "cutsize" if objective == "cut" else "connectivity"
    for variant in plans[mode]:
        y, cost, stats = recursive_partition(
            g, kway, eps, objective, balance_mode, seed, variant, dimension=k, backend=backend, **kw
        )
        for key, val in stats.items():
            times[key] = (
                max(times.get(key, 0), val) if key == "residual" else times.get(key, 0) + val
            )
        before = cost
        if variant in ("affine_fm", "full"):
            t = perf_counter()
            cost, y = refine_kway(g, y, kway, eps, objective, balance_mode)
            times["t_fm"] += perf_counter() - t
        t = perf_counter()
        check = verifier.verify_partition(ref, y, kway, eps)
        convention = "kahypar" if balance_mode == "kahypar" else "hyspecpro_tritonpart"
        if not check[convention]["feasible"] or check[field] != cost or cost > before:
            raise ArithmeticError("recursive verification failed")
        verify_time += perf_counter() - t
        if cost < best:
            best, winner, report, source = cost, y, check, variant
        history.append([variant, before, cost, best])
    row = dict(
        design=Path(path).name.split(".hgr")[0],
        mode=mode,
        kway=kway,
        objective=objective,
        balance_mode=balance_mode,
        eps=eps,
        seed=seed,
        cut_size=report["cutsize"],
        connectivity=report["connectivity"],
        feasible_hyspec=report["hyspecpro_tritonpart"]["feasible"],
        feasible_kahypar=report["kahypar"]["feasible"],
        block_weights=report["block_weights"],
        max_imbalance=max(
            abs(w / report["total_weight"] - 1 / kway) for w in report["block_weights"]
        ),
        tree_history=history,
        winner=source,
        t_load=load,
        t_verify=verify_time,
        t_total=perf_counter() - start,
        peak_vram_mb=torch.cuda.max_memory_allocated() / 2**20,
        **times
    )
    return row, winner


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path")
    p.add_argument("--mode", choices=MODES, default="full")
    p.add_argument("--backend", choices=("cuda", "scipy"), default="cuda")
    for name, val in dict(
        seed=42,
        k=36,
        eps=0.02,
        alpha=0.08,
        gamma=1.0,
        beta=6.0,
        workers=8,
        top=12,
        gens=18,
        pop=32,
        chunk=16,
        restarts=2,
        origin_runs=5,
        origin_batch=32,
    ).items():
        p.add_argument("--" + name.replace("_", "-"), type=type(val), default=val)
    p.add_argument("--kway-dims", type=int, default=24)
    p.add_argument("--kway-irls", type=int, default=1)
    p.add_argument("--kway", type=int, default=2)
    p.add_argument("--objective", choices=("cut", "km1"), default="cut")
    p.add_argument("--balance-mode", choices=("hyspec", "kahypar"), default="hyspec")
    p.add_argument("--irls-rounds", "--rounds", dest="rounds", type=int, default=2)
    p.add_argument("--output", type=Path)
    args = vars(p.parse_args())
    output = args.pop("output")
    report, y = run(**args)
    if output:
        np.save(output, y)
    print(json.dumps(report, indent=2))
