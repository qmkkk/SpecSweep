"""Check the submitted matrix and freeze per-design summaries and paired comparisons."""

import argparse, csv, statistics as st
from collections import defaultdict, Counter
from scipy.stats import wilcoxon
from matrix import *

FREEZE = OUT / "frozen"


def write_csv(name, data, fields=None):
    path = FREEZE / name
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(
            f, fieldnames=fields or list(dict.fromkeys(k for r in data for k in r))
        )
        writer.writeheader()
        for r in data:
            writer.writerow(
                {k: json.dumps(v) if isinstance(v, (list, dict)) else v for k, v in r.items()}
            )
    os.replace(tmp, path)


def summarize(rows, partial=False):
    keys = "phase suite design kway objective balance_mode eps dims irls_rounds alpha threads method mode".split()
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in keys)].append(r)
    by_design = []
    for key, g in sorted(groups.items()):
        info = dict(zip(keys, key), n=len(g))
        for metric in (
            "cut_size",
            "connectivity",
            "wall_seconds",
            "t_total",
            "peak_rss_mb",
            "peak_vram_mb",
        ):
            vals = [r[metric] for r in g if r.get(metric) != None]
            if vals:
                info.update(
                    {
                        metric + "_min": min(vals),
                        metric + "_mean": st.mean(vals),
                        metric + "_std": st.stdev(vals) if len(vals) > 1 else None,
                        metric + "_max": max(vals),
                    }
                )
        by_design.append(info)
    # Reuse only matched main-phase full solutions for ablation contrasts.
    for key, group in list(groups.items()):
        if key[0] == "esl_titan23_main" and key[2] in ESL_REP and key[-2:] == (SS, "full"):
            groups[("esl_ablation",) + key[1:]] = [dict(r, phase="esl_ablation") for r in group]
    pairs = defaultdict(list)
    strata = [k for k in keys[:-2] if k != "design"]
    for key, g in groups.items():
        if key[-2:] != (SS, "full"):
            continue
        ref = {r["seed"]: r for r in g}
        for method, mode in [
            (HY, "upstream"),
            (MT, "default"),
            (SS, "affine"),
            (SS, "affine_fm"),
            (SS, "affine_irls"),
        ]:
            base = groups.get(key[:-2] + (method, mode))
            if not base:
                continue
            single = key[0] == "esl_titan23_main" and method == HY
            if key[0] in ESL_CORE:
                if set(ref) != {42, 43, 44} or {r["seed"] for r in base} != (
                    {42} if single else {42, 43, 44}
                ):
                    continue
            elif set(ref) != {r["seed"] for r in base}:
                if partial:
                    continue
                raise ValueError("unmatched trials")
            group = tuple(g[0][k] for k in strata) + (method, mode)
            metric = "cut_size" if g[0]["objective"] == "cut" else "connectivity"
            baseline = st.mean(r[metric] for r in base)
            measured = st.mean(r[metric] for r in g)
            speed = (
                st.mean(r["wall_seconds"] for r in base) / st.mean(r["wall_seconds"] for r in g)
                if single
                else st.geometric_mean(
                    r["wall_seconds"] / ref[r["seed"]]["wall_seconds"] for r in base
                )
            )
            pairs[group].append(
                (baseline - measured, 100 * (1 - measured / baseline) if baseline else None, speed)
            )
    comparisons = []
    for key, data in sorted(pairs.items()):
        diff, pct, speed = zip(*data)
        valid = [x for x in pct if x is not None]
        comparisons.append(
            dict(
                zip(strata + ["baseline", "baseline_mode"], key),
                designs=len(data),
                mean_objective_improvement_pct=st.mean(valid) if valid else None,
                geomean_wall_speedup=st.geometric_mean(speed),
                wilcoxon_two_sided_p=(
                    float(wilcoxon(diff, alternative="two-sided").pvalue) if any(diff) else 1.0
                ),
            )
        )
    return by_design, comparisons, strata


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--require-all", action="store_true")
    p.add_argument("--require-esl", action="store_true")
    p.add_argument("--with-lhg", action="store_true")
    args = p.parse_args()
    FREEZE.mkdir(parents=True, exist_ok=True)
    plans = [
        j for path in sorted((OUT / "plans").glob("*.json")) for j in json.loads(path.read_text())
    ]
    counts = Counter(j["phase"] for j in plans)
    issues = []
    extra = {str(f.relative_to(OUT)) for f in (OUT / "runs").glob("*/*.json")} - {
        str(runfile(j).relative_to(OUT)) for j in plans
    }
    if extra:
        issues.append(["unplanned checkpoints", sorted(extra)])
    if not plans:
        issues.append("no submitted plans")
    if len({j["run_id"] for j in plans}) != len(plans):
        issues.append("duplicate run IDs")
    if args.require_all:

        def identity(j):
            return tuple(
                j[k]
                for k in "phase design eps seed method mode kway objective balance_mode alpha".split()
            ) + ((j["dims"], j["irls_rounds"]) if j["kway"] == 2 else ())

        if Counter(map(identity, jobs("all"))) != Counter(map(identity, plans)):
            issues.append("incomplete full-phase plan")
    if args.require_esl:
        phases = ("smoke",) + ESL_CORE + (("esl_lhg_fast",) if args.with_lhg else ())

        def identity_esl(j):
            return tuple(
                j[k]
                for k in "phase design eps seed method mode kway objective balance_mode alpha dims irls_rounds".split()
            )

        if Counter(identity_esl(j) for j in plans if j["phase"] in phases) != Counter(
            identity_esl(j) for ph in phases for j in jobs(ph)
        ):
            issues.append("incomplete ESL plan")
    rows = []
    statuses = Counter()
    unsuccessful = []
    skips = []
    failures = 0
    hashes = {}
    sources = set()
    for j in plans:
        status = "missing"
        try:
            r = json.loads(runfile(j).read_text())
            status = r["status"].upper()
            if r.get("upstream_fm_oom_skip"):
                skips.append(j["run_id"])
            if r["status"] in ("verification_failed", "infeasible"):
                failures += 1
            if not complete(j, r):
                raise ValueError(r["status"] + " or artifact checksum")
            path = input_path(j)
            if path not in hashes:
                hashes[path] = digest(path)
            if hashes[path] != r["input_sha256"]:
                raise ValueError("input checksum")
            if not all(
                r.get(k) != None for k in ("cut_size", "connectivity", "t_total", "peak_rss_mb")
            ):
                raise ValueError("telemetry")
            sources.add(r["code_sha256"])
            statuses["OK"] += 1
            rows.append(r)
        except (ValueError, KeyError, OSError) as exc:
            if status == "OK":
                status = "INVALID"
            statuses[status] += 1
            unsuccessful.append(dict(j, status=status, reason=str(exc)))
            issues.append([j["run_id"], str(exc)])
    if len({r["upstream_commit"] for r in rows if r["method"] == HY}) > 1:
        issues.append("different upstream commits")
    if len(sources) > 1:
        issues.append("different source hashes in submitted trials")
    report = dict(
        status_counts=dict(statuses),
        oom=statuses["OOM"],
        timeouts=statuses["TIMEOUT"],
        planned=len(plans),
        by_phase=dict(counts),
        verified=len(rows),
        verifier_failures=failures,
        issues=issues,
        complete=not issues,
        code_sha256=sorted(sources),
        upstream_fm_oom_skips=skips,
    )
    write_csv(
        "unsuccessful.csv",
        unsuccessful,
        list(plans[0]) + ["status", "reason"] if plans else ["status", "reason"],
    )
    if plans:
        summary, paired, keys = summarize(rows, partial=True)
        write_csv("verified_runs.csv", rows, None if rows else ["run_id"])
        write_csv("per_benchmark.csv", summary, None if summary else ["phase"])
        write_csv(
            "comparisons.csv",
            paired,
            keys
            + [
                "baseline",
                "baseline_mode",
                "designs",
                "mean_objective_improvement_pct",
                "geomean_wall_speedup",
                "wilcoxon_two_sided_p",
            ],
        )
        report["sha256"] = {p.name: digest(p) for p in FREEZE.glob("*.csv")}
    atomic(FREEZE / "audit_report.json", report)
    print(json.dumps(report, indent=2))
    if issues:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
