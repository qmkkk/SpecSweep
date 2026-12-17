"""Experiment definitions shared by runner, auditor and estimator. No GPU imports."""

import hashlib, json, os, itertools
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / "server_results"
if os.environ.get("SPECSWEEP_TEST") == "1":
    OUT = ROOT / ".cache" / "matrix_test"
MANIFEST = json.loads((HERE / "manifest.json").read_text())
TITAN = sorted(
    (n for n, v in MANIFEST.items() if v["suite"] == "titan23"), key=lambda n: MANIFEST[n]["V"]
)
LHG = sorted(set(MANIFEST) - set(TITAN))
CORE = "sparcT1_core neuron stereo_vision segmentation dart openCV".split()
REP = CORE + "stap_qrd sparcT2_core gsm_switch LU230 sparcT1_chip2 bitcoin_miner".split()
IBM = [f"ibm{i:02d}" for i in range(1, 7)]
SS, HY, MT = METHODS = ("specsweep", "hyspecpro_upstream", "mtkahypar")
PHASES = (
    "smoke",
    "titan23_main",
    "titan23_ablation",
    "lhg_scale",
    "kway",
    "weighted",
    "sensitivity",
)
ESL_CORE = ("esl_titan23_main", "esl_ablation", "esl_kway", "esl_weighted")
ESL_PHASES = ESL_CORE + ("esl_lhg_fast",)
ESL_REP = "sparcT1_core neuron segmentation dart openCV LU230".split()
ESL_LHG = "Ga41As41H72.mtx StocF-1465.mtx dgreen.mtx circuit5M.mtx".split()
assert len(TITAN) == 22 and len(LHG) == 8 and set(REP) <= set(TITAN)


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for data in iter(lambda: stream.read(4 << 20), b""):
            h.update(data)
    return h.hexdigest()


def atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(f".{os.getpid()}.tmp")
    with temp.open("w", encoding="utf8") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, path)


def raw_path(name):
    if name in IBM:
        return ROOT / "benchmarks/ispd98" / (name + ".hgr")
    p = ROOT / "benchmarks" / (MANIFEST[name]["suite"] + "_full") / (name + ".hgr")
    if not p.exists() and name in CORE:
        return ROOT / "benchmarks/titan23" / (name + ".hgr")
    return p


def input_path(job):
    if job["phase"] in ("weighted", "esl_weighted"):
        return ROOT / "benchmarks/server_weighted" / (job["design"] + ".hgr")
    return raw_path(job["design"])


def jobs(phase, methods=METHODS, threads=16, kway_dims=24, kway_irls=1):
    if phase in ("all", "esl_fast"):
        for ph in PHASES if phase == "all" else ESL_CORE:
            yield from jobs(ph, methods, threads, kway_dims, kway_irls)
        return
    designs, eps, seeds, allowed = {
        "esl_titan23_main": (TITAN, [0.02, 0.20], range(42, 45), METHODS),
        "esl_ablation": (ESL_REP, [0.02, 0.20], range(42, 45), [SS]),
        "esl_kway": (ESL_REP, [0.02], range(42, 45), [SS, MT]),
        "esl_weighted": (IBM, [0.02], range(42, 45), [SS, MT]),
        "esl_lhg_fast": (ESL_LHG, [0.02], [42], METHODS),
        "smoke": ([IBM[0], CORE[0]], [0.02], [42], METHODS),
        "titan23_main": (TITAN, [0.02, 0.2], range(42, 47), METHODS),
        "titan23_ablation": (TITAN, [0.02, 0.2], range(42, 45), [SS]),
        "lhg_scale": (LHG, [0.02, 0.1], range(42, 45), METHODS),
        "kway": (REP, [0.02], range(42, 45), [SS, MT]),
        "weighted": (IBM + CORE, [0.02], range(42, 45), [SS, MT]),
        "sensitivity": (CORE, [0.02], [42], [SS]),
    }[phase]
    ks = {
        "esl_kway": [4, 8],
        "esl_weighted": [2, 4],
        "kway": [4, 8, 16],
        "weighted": [2, 4, 8],
    }.get(phase, [2])
    objectives = ["km1"] if phase == "esl_kway" else ["cut", "km1"] if phase == "kway" else ["cut"]
    modes = (
        ["affine", "affine_fm", "affine_irls", "full"] if phase == "titan23_ablation" else ["full"]
    )
    if phase == "esl_ablation":
        modes = ["affine", "affine_fm", "affine_irls"]
    settings = (
        list(itertools.product(range(4), (8, 16, 24, 36), (0.04, 0.08, 0.16, 0.32)))
        if phase == "sensitivity"
        else [(0, 8, 0.08) if phase == "smoke" else (2, 36, 0.08)]
    )
    for name, e, seed, method, k, obj, mode, (rounds, dims, alpha) in itertools.product(
        designs, eps, seeds, allowed, ks, objectives, modes, settings
    ):
        if method not in methods or (phase == "esl_titan23_main" and method == HY and seed != 42):
            continue
        j = dict(
            phase=phase,
            design=name,
            suite="ispd98" if name in IBM else MANIFEST[name]["suite"],
            method=method,
            mode=mode if method == SS else "upstream" if method == HY else "default",
            kway=k,
            objective=obj,
            eps=e,
            seed=seed,
            balance_mode=(
                "kahypar" if phase in ("weighted", "kway", "esl_kway", "esl_weighted") else "hyspec"
            ),
            irls_rounds=rounds if k == 2 else kway_irls,
            dims=dims if k == 2 else kway_dims,
            alpha=alpha,
            threads=threads,
        )
        j["run_id"] = (
            name
            + "_"
            + method
            + "_"
            + hashlib.sha256(json.dumps(j, sort_keys=True).encode()).hexdigest()[:20]
        )
        yield j


def runfile(j):
    return OUT / "runs" / j["phase"] / (j["run_id"] + ".json")


def artifact(j):
    return OUT / "partitions" / j["phase"] / (j["run_id"] + ".npy")


def complete(j, r):
    return (
        all(r.get(k) == v for k, v in j.items())
        and r.get("status") == "ok"
        and r.get("verified") is True
        and r.get("feasible_" + j["balance_mode"]) is True
        and artifact(j).is_file()
        and digest(artifact(j)) == r.get("solution_sha256")
    )
