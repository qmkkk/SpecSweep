"""Verify raw and compressed payloads and create immutable experiment inputs."""

import sys, lzma, shutil, os, json
from matrix import *

sys.path.insert(0, str(ROOT))
import numpy as np
from src.verifier import read_hgr, TABLE_1


def extract(name, meta):
    src = ROOT / meta["path"]
    dst = ROOT / "benchmarks" / (meta["suite"] + "_full") / (name + ".hgr")
    dst.parent.mkdir(parents=True, exist_ok=True)
    if digest(src) != meta["xz_sha256"]:
        raise ValueError(f"Bad or missing LFS payload: {src}")
    if not dst.exists():
        temp = dst.with_suffix(".part")
        with lzma.open(src) as f, temp.open("wb") as out:
            shutil.copyfileobj(f, out, 4 << 20)
        if digest(temp) != meta["sha256"]:
            raise ValueError(str(temp))
        os.replace(temp, dst)
    elif digest(dst) != meta["sha256"]:
        raise ValueError(f"Existing input differs: {dst}")
    stats = read_hgr(dst).statistics()
    if not all(meta[k] == v for k, v in stats.items()):
        raise ValueError(name)
    if name in TABLE_1 and tuple(stats.values()) != TABLE_1[name]:
        raise ValueError(name)
    print("PASS", name, stats, flush=True)


def weighted(name):
    dst = ROOT / "benchmarks/server_weighted" / (name + ".hgr")
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".part")
    rng = np.random.default_rng(42)
    with raw_path(name).open("rb") as src, tmp.open("wb") as out:
        m, n = map(int, src.readline().split())
        vw = rng.integers(1, 17, size=n)
        ew = rng.integers(1, 11, size=m)
        out.write(f"{m} {n} 11\n".encode())
        for w in ew:
            out.write(f"{w} ".encode() + src.readline().strip() + b"\n")
        np.savetxt(out, vw, fmt="%d")
    g = read_hgr(tmp)
    if not np.array_equal(g.vertex_weights, vw) or not np.array_equal(g.edge_weights, ew):
        raise ValueError(name)
    os.replace(tmp, dst)
    return digest(dst)


if __name__ == "__main__":
    for name, meta in MANIFEST.items():
        extract(name, meta)
    for rel, item in json.loads((ROOT / "docs/benchmark_manifest.json").read_text()).items():
        if digest(raw_path(Path(rel).stem)) != item["sha256"]:
            raise ValueError(rel)
    atomic(OUT / "weights.json", {name: weighted(name) for name in CORE + IBM})
    print("30 unweighted archives and 12 weighted inputs verified")
