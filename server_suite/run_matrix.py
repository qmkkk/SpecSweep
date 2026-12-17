"""Serial, restartable GPU/CPU trial supervisor."""

import argparse, json, hashlib, os, platform, signal, subprocess, sys, time, uuid
from pathlib import Path
from matrix import *


def runtime_env(method):
    env = os.environ.copy()
    if method == HY:
        libs = sorted((ROOT / "envs/hyspecpro/lib/python3.10/site-packages/nvidia").glob("*/lib"))
        env["LD_LIBRARY_PATH"] = os.pathsep.join(
            [str(p) for p in libs]
            + ([env["LD_LIBRARY_PATH"]] if env.get("LD_LIBRARY_PATH") else [])
        )
        env["DGLBACKEND"] = "pytorch"
    return env


def command(args, method=None):
    try:
        return subprocess.check_output(
            args,
            stderr=subprocess.DEVNULL,
            cwd=ROOT,
            text=True,
            env=runtime_env(method),
            timeout=30,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def interpreter(method):
    env = "hyspecpro" if method == HY else "specsweep"
    p = ROOT / "envs" / env / "bin/python"
    return str(p) if p.is_file() or method == HY else sys.executable


def available(m):
    if m == SS:
        return True
    return command(
        [
            interpreter(m),
            "-B",
            "-c",
            ("import mtkahypar" if m == MT else "import torch,cupy,dgl,cma") + ";print('ready')",
        ],
        m,
    ).endswith("ready")


def hardware():
    cpu = platform.processor()
    if sys.platform.startswith("linux"):
        cpu = next(
            (
                s.split(":", 1)[1].strip()
                for s in Path("/proc/cpuinfo").read_text().splitlines()
                if s.startswith("model name")
            ),
            cpu,
        )
    code = sorted((ROOT / "src").glob("*.py")) + [
        HERE / x for x in ("worker.py", "matrix.py", "run_matrix.py")
    ]
    revision = hashlib.sha256("".join(digest(p) for p in code).encode()).hexdigest()
    repo = ROOT / "upstream/HySpecPro"
    if (repo / ".git").exists():
        upstream = command(["git", "-C", str(repo), "rev-parse", "HEAD"])
    else:
        import re

        upstream = re.search(
            r"HEAD .*?([0-9a-f]{40})", (ROOT / "docs/upstream_record.md").read_text(encoding="utf8")
        )[1]
    gpu = command(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"])
    return dict(
        gpu_name=gpu or None,
        cpu_model=cpu or None,
        git_commit=command(["git", "rev-parse", "HEAD"]) if (ROOT / ".git").exists() else None,
        upstream_commit=upstream or None,
        code_sha256=revision,
    )


def stop(proc):
    if proc.poll() is not None:
        return
    if os.name == "nt":
        proc.kill()
    else:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            return
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
    proc.wait()


def sample_memory(pid, done, row):
    # Process-level sampling includes the CuPy pool that Torch cannot observe.
    peak = 0
    while not done.is_set():
        try:
            lines = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-compute-apps=pid,used_memory",
                    "--format=csv,noheader,nounits",
                ],
                timeout=2,
                stderr=subprocess.DEVNULL,
                text=True,
            )
        except (OSError, subprocess.SubprocessError):
            break
        for line in lines.splitlines():
            pair = line.split(",")
            if len(pair) == 2 and pair[0].strip() == str(pid) and pair[1].strip().isdigit():
                peak = max(peak, int(pair[1]))
        done.wait(0.5)
    if peak:
        row["sampled_process_vram_mb"] = peak


def launch(j, meta, limit):
    path = runfile(j)
    log = OUT / "logs" / j["phase"] / (j["run_id"] + ".log")
    log.parent.mkdir(parents=True, exist_ok=True)
    response = log.with_suffix("." + uuid.uuid4().hex + ".json")
    temp = OUT / "tmp"
    temp.mkdir(parents=True, exist_ok=True)
    env = dict(
        runtime_env(j["method"]),
        SPECSWEEP_RESPONSE=str(response),
        SPECSWEEP_NO_CACHE="1",
        PYTHONDONTWRITEBYTECODE="1",
        TMPDIR=str(temp),
        MPLCONFIGDIR=str(temp / "mpl"),
        NUMBA_CACHE_DIR=str(temp / "numba"),
        CUPY_CACHE_DIR=str(temp / "cupy"),
        DGLBACKEND="pytorch",
        OPENBLAS_NUM_THREADS="2",
        OMP_NUM_THREADS=str(j["threads"] if j["method"] == MT else 2),
        MKL_NUM_THREADS="2",
    )
    row = dict.fromkeys(
        "cut_size connectivity feasible_hyspec feasible_kahypar max_imbalance t_load t_spectral t_sweep t_fm t_irls t_verify t_total peak_vram_mb peak_rss_mb".split()
    )
    row.update(j, **meta, status="running", verified=False, log=str(log.relative_to(ROOT)))
    atomic(path, row)
    import threading

    monitor = None
    done = threading.Event()
    t = time.monotonic()
    try:
        with log.open("w") as f:
            proc = subprocess.Popen(
                [interpreter(j["method"]), "-B", "-u", str(HERE / "worker.py"), json.dumps(j)],
                cwd=OUT,
                stdout=f,
                stderr=subprocess.STDOUT,
                env=env,
                start_new_session=os.name != "nt",
            )
            try:
                if j["method"] == HY and sys.platform.startswith("linux"):
                    monitor = threading.Thread(
                        target=sample_memory, args=(proc.pid, done, row), daemon=True
                    )
                    monitor.start()
                code = proc.wait(timeout=limit)
            except subprocess.TimeoutExpired:
                stop(proc)
                row.update(status="TIMEOUT", timeout_sec=limit, t_total=time.monotonic() - t)
            except BaseException:
                stop(proc)
                raise
            else:
                if response.exists():
                    row.update(json.loads(response.read_text()))
                if row["status"] == "running" or (code and row["status"] == "ok"):
                    row.update(status="error", verified=False)
                row["exit_code"] = code
    except KeyboardInterrupt:
        row["status"] = "interrupted"
        raise
    except Exception as exc:
        row.update(status="error", error=repr(exc))
    finally:
        row.update(j)
        row["wall_seconds"] = time.monotonic() - t
        done.set()
        if monitor:
            monitor.join()
            if row.get("sampled_process_vram_mb"):
                row["torch_peak_vram_mb"] = row.get("peak_vram_mb")
                row["peak_vram_mb"] = max(
                    row["sampled_process_vram_mb"], row.get("peak_vram_mb") or 0
                )
                row["vram_scope"] = "max(Torch allocator, nvidia-smi process samples every ~0.5s)"
        if j["method"] == HY and log.exists():
            row["upstream_fm_oom_skip"] = "refinement skipped due to CUDA OOM" in log.read_text(
                errors="replace"
            )
            if row["upstream_fm_oom_skip"] and row["status"] == "ok":
                row.update(status="OOM", error="Upstream skipped FM after CUDA OOM")
        atomic(path, row)
        response.unlink(missing_ok=True)
    return row


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--phase", choices=(*PHASES, *ESL_PHASES, "esl_fast", "all"), required=True)
    p.add_argument("--methods", nargs="+")
    p.add_argument("--designs", nargs="+")
    p.add_argument("--seeds", nargs="+", type=int)
    p.add_argument("--eps", type=float)
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--kway-dims", type=int, default=24)
    p.add_argument("--kway-irls", type=int, default=1)
    p.add_argument("--timeout-sec", type=float, default=3600)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    methods = tuple(",".join(a.methods).split(",")) if a.methods else METHODS
    if (
        set(methods) - set(METHODS)
        or min(a.timeout_sec, a.threads, a.kway_dims) <= 0
        or a.kway_irls < 0
    ):
        p.error("invalid configuration")
    if a.phase == "smoke" and not a.methods and not a.dry_run:
        methods = [m for m in methods if available(m)]
    plan = list(jobs(a.phase, methods, a.threads, a.kway_dims, a.kway_irls))
    plan = [
        j
        for j in plan
        if (not a.designs or j["design"] in a.designs)
        and (not a.seeds or j["seed"] in a.seeds)
        and (a.eps is None or j["eps"] == a.eps)
    ]
    if not plan:
        p.error("no jobs match")
    from collections import Counter

    for ph in dict.fromkeys(j["phase"] for j in plan):
        counts = Counter(j["method"] for j in plan if j["phase"] == ph)
        print(ph, sum(counts.values()), dict(counts))
    print("Total", len(plan), dict(Counter(j["method"] for j in plan)), flush=True)
    if a.dry_run:
        return
    meta = hardware()
    # Preserve earlier phase plans when running one phase or adding methods.
    for ph in sorted(set(j["phase"] for j in plan)):
        dest = OUT / "plans" / (ph + ".json")
        old = json.loads(dest.read_text()) if dest.exists() else []
        fresh = [j for j in plan if j["phase"] == ph]
        merged = {j["run_id"]: j for j in old + fresh}
        atomic(dest, list(merged.values()))
    bad = skips = 0
    inputs = {}
    for i, j in enumerate(plan, 1):
        path = runfile(j)
        if a.resume and path.exists():
            try:
                prior = json.loads(path.read_text())
            except ValueError:
                prior = {}
            if complete(j, prior):
                src = input_path(j)
                if src not in inputs:
                    inputs[src] = digest(src)
                if (
                    prior.get("code_sha256") != meta["code_sha256"]
                    or prior.get("input_sha256") != inputs[src]
                    or (
                        j["method"] == HY
                        and prior.get("upstream_commit") != meta["upstream_commit"]
                    )
                ):
                    raise SystemExit(
                        f"Stale checkpoint {path}. Archive the old results before changing code or inputs."
                    )
                skips += 1
                continue
        r = launch(j, meta, a.timeout_sec)
        bad += r["status"] != "ok"
        print(
            i,
            len(plan),
            j["run_id"],
            r["status"],
            r["cut_size"],
            round(r["wall_seconds"], 2),
            flush=True,
        )
    print("jobs", len(plan), "skipped", skips, "non-ok", bad)
    return int(bad > 0)


if __name__ == "__main__":
    sys.exit(main())
