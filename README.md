# SpecSweep

**SpecSweep: Exact Weighted Prefix Search for Spectral Partitioning of Large FPGA Netlists**

*Tianyu He, Qixuan Yan, Yunhao Ma, Rundong Zhang, and Xizhi Sun*  
*(Submitted to IEEE Embedded Systems Letters)*

SpecSweep is a single-level GPU-accelerated spectral hypergraph partitioner that decouples balance enforcement from continuous direction search via an exact batched weighted prefix sweep over deterministically ordered projections. It combines:

1. **Exact cell-side spectral reduction** of the bipartite Laplacian with a mixed-precision matrix-free block Krylov solver (FP32 SpMV and Krylov vectors, FP64 tiled Gram accumulation / Cholesky / Rayleigh–Ritz, analytic Perron lock on the CUDA Krylov path).
2. **Exact batched weighted prefix sweep** ($\Phi_\epsilon(u)$) using canonical antipodal tie-breaking and difference-array prefix sums with lazy label reconstruction inside nested-subspace CMA-ES.
3. **Boltzmann cut-consensus spectral reweighting** paired with **parallel dynamic-boundary FM refinement**.
4. **Capacity-aware recursive $K$-way partitioning** (three-tree portfolio with direct $K$-way heap FM and greedy/MILP discrete feasibility recovery) supporting both `cut` and `km1` objectives under non-uniform integer vertex and hyperedge weights.
5. **Independent exact verifier** (`src/verifier.py`) checking objective values, exact integer/rational balance conventions (HySpecPro/TritonPart additive-fraction and KaHyPar multiplicative upper bound), and explicit block non-emptiness using only Python stdlib and NumPy.

---

## Repository Layout

```text
SpecSweep/
├── src/                        # Core solver & independent exact verifier
│   ├── hypergraph.py           # Raw .hgr parser (multiplicity-preserving incidence + support)
│   ├── spectral.py             # Reduced cell-side mixed-precision block Krylov eigensolver
│   ├── affine_sweep.py         # GPU-batched exact weighted prefix sweep & nested CMA-ES
│   ├── fm_refine.py            # Parallel 3-state dynamic-boundary 2-way FM refiner
│   ├── kway.py                 # Capacity-aware recursive K-way portfolio & direct K-way FM
│   ├── specsweep.py            # End-to-end CLI and Python API
│   ├── origin_baseline.py      # Origin-pinned projection baseline helper
│   └── verifier.py             # Standalone exact hMETIS partition verifier
├── server_suite/               # Cold-start benchmark harness & manifest
│   ├── matrix.py               # Full ESL experiment matrix (572 formal runs + 4 smoke)
│   ├── worker.py               # Single-process worker (SpecSweep, HySpecPro, Mt-KaHyPar)
│   ├── run_matrix.py           # Queue runner & VRAM/timing instrumentation
│   ├── prepare.py              # Benchmark decompression and deterministic weighted ISPD98
│   ├── aggregate_results.py    # Frozen CSV & checksum aggregator
│   ├── setup_server.sh         # Ubuntu/CUDA environment setup script
│   └── run_esl_fast.sh         # Reproducible A100 execution driver
├── scripts/
│   ├── a100_matched_dominance.py  # 6,144 direction-tolerance dominance audit on A100
│   └── check_benchmarks.py        # Benchmark integrity verifier
├── tests/                      # Unit & integration test suite
├── results_frozen/             # Frozen NVIDIA A100 summary CSVs, JSONs & SHA-256 audit
├── requirements.txt            # Core Python dependencies
├── THIRD_PARTY_NOTICES.md      # Upstream solver & benchmark attributions
└── LICENSE                     # MIT License
```

---

## Installation

SpecSweep requires Python 3.10+ and a CUDA-capable GPU (experiments were evaluated on an NVIDIA A100-PCIE-40GB with Python 3.12 and PyTorch 2.8+cu128).

```bash
pip install -r requirements.txt
```

To reproduce the `HySpecPro` baseline, clone upstream commit `1e9db172ce26a33be394369c94bedfba913ca41a` into `upstream/HySpecPro` (see `server_suite/README.md` and `server_suite/setup_server.sh`). For `Mt-KaHyPar`, install `mtkahypar==1.7.1`.

---

## Quick Start

### Run SpecSweep on a Hypergraph (`.hgr` or `.hgr.xz`)

```bash
# Unweighted bipartitioning (additive-fraction balance, eps = 2%)
python src/specsweep.py path/to/sparcT1_core.hgr --mode full --eps 0.02 --seed 42 --output out.npy

# 4-way weighted partitioning (connectivity km1, KaHyPar upper bound)
python src/specsweep.py path/to/ibm01.hgr --kway 4 --objective km1 --balance-mode kahypar --eps 0.02 --seed 42 --output out_k4.npy
```

### Python API

```python
from src.specsweep import run

info, labels = run("path/to/sparcT1_core.hgr", mode="full", eps=0.02, seed=42)
print(info["cut_size"], info["feasible_hyspec"], info["t_total"])
```

### Independent Verification

```bash
# Run built-in verifier unit tests
python -m unittest src/verifier.py

# Verify a partition file (one 0-based integer block ID per vertex line)
python src/verifier.py path/to/graph.hgr path/to/part.txt -k 2 --eps 0.02
```

In `verify_partition(graph, y, K, eps, require_non_empty=False)`:
- `hyspecpro_tritonpart["feasible"]` and `kahypar["feasible"]` check the exact rational/integer weight inequalities (and also enforce non-emptiness when `require_non_empty=True`).
- `block_counts`, `all_blocks_non_empty`, and `feasible_non_empty` are always computed and returned explicitly.

---

## Reproducing the A100 Evaluation

See [`server_suite/README.md`](server_suite/README.md) for benchmark placement (Titan23, ISPD98, and SuiteSparse `L_HG`).

```bash
# 1. Prepare uncompressed inputs and deterministic weighted ISPD98 (seed 42)
python server_suite/prepare.py

# 2. Run the full cold-start matrix (SPECSWEEP_NO_CACHE=1)
SPECSWEEP_NO_CACHE=1 bash server_suite/run_esl_fast.sh

# 3. Run the 6,144 matched direction-tolerance dominance audit
python scripts/a100_matched_dominance.py
```

---

## Summary of Frozen A100 Results

All frozen A100 summary tables and SHA-256 digests are included in [`results_frozen/`](results_frozen/). Across 571 independently verified outputs (from 572 scheduled formal benchmark runs, excluding 4 smoke tests; `verifier_failures = 0`, `all_blocks_non_empty = True` for all 571/571 outputs):

| Benchmark Suite | Comparison | SpecSweep Result |
|---|---|---|
| Titan23 (22 designs, $\epsilon=2\%$) | vs. published `hMETIS` / same-A100 `HySpecPro` | **+12.02%** / **+1.89%** mean cut reduction; **2.00×** geomean speedup |
| Titan23 (22 designs, $\epsilon=20\%$) | vs. published `hMETIS` / same-A100 `HySpecPro` | **+24.61%** / **+0.65%** mean cut reduction; **2.11×** geomean speedup |
| Titan23 Peak GPU Memory | Same-metric Torch allocator peak (vs. `HySpecPro`) | **2.18 GiB** vs. **17.67 GiB** (**8.1×** lower; 30.15 GiB process max) |
| Titan23 $K$-Way (`km1`, $\epsilon=2\%$) | vs. 24-thread `Mt-KaHyPar` ($K=4, 8$) | **+18.57%** / **+15.39%** (**+16.98%** avg., 12/12 design–$K$ pairs) |
| Weighted ISPD98 (`cut`, $\epsilon=2\%$) | vs. 24-thread `Mt-KaHyPar` ($K=2, 4$) | **+4.67%** / **+4.01%** (**+4.34%** avg.) |
| SuiteSparse `circuit5M` (5.56M cells) | vs. 24-thread `Mt-KaHyPar` | **9,296** vs. **9,807** (**+5.21%**) in **9.70 GiB** |
| Dominance Audit (6,144 evals) | Exact prefix vs. feasible origin cuts | **3,689 / 3,729 (98.93%)** strict wins, 40 ties, **0** violations |

### Audit & Provenance Note
- The frozen A100 solver runs recorded immutable source digest `ba446b1865e3c293cbacf3efc7a65787cb7cead8439d9e15bf27ae00c9ab074f` (`results_frozen/audit_report.json`).
- All core solver modules (`hypergraph.py`, `spectral.py`, `affine_sweep.py`, `fm_refine.py`, `kway.py`, `specsweep.py`, `origin_baseline.py`) are byte-identical to that frozen A100 snapshot.
- `src/verifier.py` adds explicit `block_counts`, `all_blocks_non_empty`, and `feasible_non_empty` reporting (plus a regression unit test); all 571 archived formal partitions were re-verified against this updated verifier with `0` empty-block, objective, or balance failures.

---

## License

This repository is released under the [MIT License](LICENSE). See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for upstream baselines, datasets, and libraries.
