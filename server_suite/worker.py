"""One fresh process per job. Unavailable stage times are null in the controller."""

import sys, os, json, time, random, runpy, platform
from fractions import Fraction
from math import ceil
from matrix import ROOT, OUT, SS, MT, HY, input_path, artifact, atomic, digest

sys.path.insert(0, str(ROOT))
import numpy as np
from src.verifier import read_hgr, verify_partition

clock = time.perf_counter


def mt(j, path, row):
    import mtkahypar as m

    t = clock()
    ctx = m.initialize(j["threads"])
    c = ctx.context_from_preset(m.PresetType.DEFAULT)
    k = j["kway"]
    e = Fraction(str(j["eps"]))
    hyp = j["balance_mode"] == "hyspec"
    if hyp and k != 2:
        raise ValueError("upper bounds alone cannot enforce K-way lower bounds")
    tolerance = float(k * e if hyp else e)
    c.set_partitioning_parameters(
        k, tolerance, m.Objective.CUT if j["objective"] == "cut" else m.Objective.KM1
    )
    m.set_seed(j["seed"])
    g = ctx.hypergraph_from_file(str(path), c)
    total = g.total_weight()
    upper = int(total * (Fraction(1, k) + e)) if hyp else ceil((1 + e) * total / k)
    c.set_individual_target_block_weights([upper] * k)
    row.update(eps_mtk=tolerance, maximum_block_weight=upper, t_load=clock() - t)
    t = clock()
    part = g.partition(c)
    row["t_partition"] = clock() - t
    row["method_score"] = part.cut() if j["objective"] == "cut" else part.km1()
    return np.asarray(part.get_partition(), dtype=np.int32)


def upstream(j, path, row):
    import torch, cupy

    source = ROOT / "upstream/HySpecPro/HySpecPro.py"
    folder = OUT / "upstream_raw" / j["phase"] / j["run_id"]
    folder.mkdir(parents=True, exist_ok=True)
    # Preserve the exact script, including its internal, unseeded CMA restarts.
    tag = "trial_" + str(os.getpid()) + "_" + str(time.time_ns())
    random.seed(j["seed"])
    np.random.seed(j["seed"])
    torch.manual_seed(j["seed"])
    cupy.random.seed(j["seed"])
    row["seed_scope"] = "wrapper libraries only; upstream CMA can reseed"
    sys.path.insert(0, str(source.parent))
    sys.argv = [
        str(source),
        "--design_root",
        str(path.parent) + "/",
        "--design",
        j["design"],
        "--result_root",
        str(folder) + "/",
        "--tag",
        tag,
        "--KWAY",
        "2",
        "--UB",
        str(j["eps"]),
        "--device",
        "cuda:0",
        "--N_CMA_ITE",
        "1" if j["phase"] == "smoke" else "5",
    ]
    t = clock()
    runpy.run_path(str(source), run_name="__main__")
    torch.cuda.synchronize()
    row.update(
        t_partition=clock() - t,
        peak_vram_mb=torch.cuda.max_memory_allocated() / 2**20,
        vram_scope="torch allocator only; CuPy excluded",
    )
    result = folder / (tag + "_" + j["design"] + "_best_solution.pt")
    return torch.load(result, weights_only=True, map_location="cpu").numpy()


def run(j, row):
    path = input_path(j)
    row["input_sha256"] = digest(path)
    t = clock()
    if j["method"] == SS:
        from src.specsweep import run as solve

        extra = (
            dict(pop=8, gens=2, top=2, restarts=1, warm_random=8) if j["phase"] == "smoke" else {}
        )
        info, y = solve(
            path,
            mode=j["mode"],
            eps=j["eps"],
            k=j["dims"],
            seed=j["seed"],
            kway=j["kway"],
            objective=j["objective"],
            balance_mode=j["balance_mode"],
            irls_rounds=j["irls_rounds"],
            kway_dims=j["dims"],
            kway_irls=j["irls_rounds"],
            alpha=j["alpha"],
            workers=min(8, j["threads"]),
            **extra
        )
        row.update(info)
        row["vram_scope"] = "torch allocator"
        row["t_partition"] = info["t_total"] - info["t_verify"]
    else:
        y = (mt if j["method"] == MT else upstream)(j, path, row)
        row["t_total"] = clock() - t
    t = clock()
    row["status"] = "verification_failed"
    check = verify_partition(read_hgr(path), y, j["kway"], j["eps"])
    key = "cutsize" if j["objective"] == "cut" else "connectivity"
    if "method_score" in row and row["method_score"] != check[key]:
        raise ArithmeticError("Mt-KaHyPar score mismatch")
    if j["method"] == SS and (row["cut_size"], row["connectivity"]) != (
        check["cutsize"],
        check["connectivity"],
    ):
        raise ArithmeticError("SpecSweep score mismatch")
    row["t_replay"] = clock() - t
    if j["method"] != SS:
        row["t_verify"] = row["t_replay"]
        row["t_total"] += row["t_verify"]
    row.update(
        cut_size=check["cutsize"],
        connectivity=check["connectivity"],
        block_weights=check["block_weights"],
        feasible_hyspec=check["hyspecpro_tritonpart"]["feasible"],
        feasible_kahypar=check["kahypar"]["feasible"],
        max_imbalance=max(
            abs(w / check["total_weight"] - 1 / j["kway"]) for w in check["block_weights"]
        ),
    )
    p = artifact(j)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.save(f, y, allow_pickle=False)
    os.replace(tmp, p)
    row.update(
        solution_sha256=digest(p),
        verified=True,
        status="ok" if row["feasible_" + j["balance_mode"]] else "infeasible",
    )


def is_oom(exc):
    return (
        isinstance(exc, MemoryError)
        or type(exc).__name__ == "OutOfMemoryError"
        or "out of memory" in str(exc).lower()
        or "cuda_error_out_of_memory" in str(exc).lower()
    )


if __name__ == "__main__":
    j = json.loads(sys.argv[1])
    from pathlib import Path

    row = dict(status="error", verified=False)
    started = clock()
    try:
        run(j, row)
    except Exception as exc:
        row.update(error=repr(exc), t_total=clock() - started)
        if not is_oom(exc):
            raise
        row.update(status="OOM", verified=False)
        print("OOM", repr(exc), flush=True)
        if "torch" in sys.modules:
            try:
                row["peak_vram_mb"] = sys.modules["torch"].cuda.max_memory_allocated() / 2**20
            except Exception:
                pass
    finally:
        if platform.system() == "Linux":
            import resource

            row["peak_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        else:
            import psutil

            mem = psutil.Process().memory_info()
            row["peak_rss_mb"] = getattr(mem, "peak_wset", mem.rss) / 2**20
        atomic(Path(os.environ["SPECSWEEP_RESPONSE"]), row)
