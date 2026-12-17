# SpecSweep server experiments

Use a fresh Linux x86-64 copy of this project. Use the verified upload bundle with real Git LFS archives, recorded upstream revision and six original IBM graphs. The bootstrap checks extracted Titan23 files directly. Exclude Windows .venv, .cache, envs and **server_results**. The last directory contains local smoke checkpoints, which would mix machines in the server study. Run from the project root. Use a single controller and one visible NVIDIA GPU per results directory.

## IEEE Embedded Systems Letters fast path

On the server, in the upload directory with both the tarball and .sha256 sidecar, run these three lines in the same Bash shell. Use a fresh destination.

~~~bash
sha256sum -c SpecSweep_server_bundle.tar.gz.sha256 && tar -xzf SpecSweep_server_bundle.tar.gz
cd SpecSweep && bash server_suite/setup_server.sh
bash server_suite/run_esl_fast.sh
~~~

Append --with-lhg to the last line for four additional designs. The return files are SpecSweep/server_results_esl_frozen.tar.gz and SpecSweep/SHA256SUMS.txt. The return archive includes plans, logs, trial JSONs, partitions, original upstream outputs, environment snapshots, frozen summaries and generated paper files. A nonzero exit after packaging indicates incomplete coverage. Review the audit, correct the cause and rerun the last command to resume. Never treat a partial freeze as a full study.

| Phase | SpecSweep | Mt-KaHyPar | HySpecPro | Total |
|---|---:|---:|---:|---:|
| esl_titan23_main | 132 | 132 | 44 | 308 |
| esl_ablation | 108 | 0 | 0 | 108 |
| esl_kway | 36 | 36 | 0 | 72 |
| esl_weighted | 36 | 36 | 0 | 72 |
| esl_fast | 312 | 204 | 44 | 560 |
| Optional esl_lhg_fast | 4 | 4 | 4 | 12 |

The shell driver adds six smoke jobs outside these totals. Full comparisons use three trials per design at seeds 42–44. HySpecPro gets one full five-restart run tagged 42 per design and tolerance. Its percentage and Wilcoxon comparison use the difference from the SpecSweep three-trial mean. Its speed ratio compares that single wall time with the arithmetic mean of three SpecSweep wall times. The other baselines use matched seeds. Full ablation controls are joined from the main trials. Only complete seed sets contribute per-design comparisons. Each headline macro requires every design in its cohort. An OOM or TIMEOUT remains in unsuccessful.csv and audit_report.json.

The optional L_HG extension includes circuit5M, whose upstream memory demand may exceed a 24 GB card. Budget estimates of 2.5 hours or 3.5 hours with the extension have not been measured on the rental GPU. The broader matrix below is independent of the ESL preset. Historical scripts that analyze local results require those separate files.

## Start

The host needs Bash, NVIDIA drivers capable of running CUDA 12.8 and 12.4 wheels, nvidia-smi, Python 3 with pip or uv, Git and network access to the package indexes. Both shell scripts use LF. Bootstrap installs Python 3.11 for SpecSweep and Python 3.10 for upstream. If uv is absent, a private uv executable goes under .cache. Supply DGL_WHEELS as a local wheel directory if the DGL host is blocked. The baseline needs the PyTorch 2.4 CUDA 12.4 wheel of DGL 2.4.0. The bootstrap returns nonzero on a failed environment probe. OpenROAD is detected only.

~~~bash
bash server_suite/setup_server.sh
PY=envs/specsweep/bin/python
"$PY" server_suite/run_matrix.py --phase all --dry-run
"$PY" server_suite/run_matrix.py --phase smoke --resume
"$PY" server_suite/aggregate_results.py
~~~

The prep step checks the compressed SHA-256, raw SHA-256, graph statistics and available Table 1 rows. It reuses valid extracted files and stops on an existing checksum mismatch. It also verifies the source manifest of the 12 small files. The 12 weighted inputs use independent NumPy default_rng(42) streams restarted per graph, drawing vertex areas 1–16 first and net criticalities 1–10 second. Both methods read exactly the same type-11 files.

Pilot the two highest capacity risks, then launch the complete serial study. These trial IDs are part of the final plan. Keep thread and quality settings consistent.

~~~bash
"$PY" server_suite/run_matrix.py --phase lhg_scale --designs HV15R.mtx circuit5M.mtx --seeds 42 --eps 0.02 --resume --timeout-sec 7200
bash server_suite/run_all.sh --timeout-sec 7200
~~~

The default timeout is 3,600 seconds. The commands above allow extra time on L_HG. Review the pilot logs and peak memory before continuing. Run a single method with e.g. `--phase smoke --methods specsweep`, or combine method names separated by spaces. Smoke auto-detects optional baseline imports only when methods are omitted. Production requires all listed methods. Use `--threads 16 --kway-dims 24 --kway-irls 1` for the default budgets. A failed or timed-out job is retried on resume. Trial IDs include budgets and threads. Use a new output directory by archiving server_results when changing settings or source. Plans are additive across filters. Do not run concurrent writers.

## Matrix

| Phase | Trials | Design and protocol |
|---|---:|---|
| smoke | 6 | ibm01 and sparcT1_core, three methods, seed 42, 2%. SpecSweep uses eight dimensions, two generations, no feedback. Upstream uses one CMA repetition. |
| titan23_main | 660 | All 22, 2% and 20%, seeds 42–46, three methods |
| titan23_ablation | 528 | All 22, both tolerances, seeds 42–44, affine, affine_fm, affine_irls and full |
| lhg_scale | 144 | All eight, 2% and 10%, seeds 42–44, three methods |
| kway | 432 | 12 Titan23, K=4/8/16, cut and km1, 2%, seeds 42–44, SpecSweep and Mt-KaHyPar |
| weighted | 216 | Six IBM and six core Titan23, K=2/4/8, cut, 2%, seeds 42–44, SpecSweep and Mt-KaHyPar |
| sensitivity | 384 | Six core, 2%, seed 42, full factorial of 0–3 rounds, 8/16/24/36 dimensions and alpha 0.04/0.08/0.16/0.32 |
| Total | 2,370 | Includes smoke. Alpha is inactive at zero rounds. |

The six core designs are sparcT1_core, neuron, stereo_vision, segmentation, dart and openCV. The K-way suite adds stap_qrd, sparcT2_core, gsm_switch, LU230, sparcT1_chip2 and bitcoin_miner. See [matrix.py](matrix.py) for generated identities and [manifest.json](manifest.json) for V/E/P counts.

## Comparability and audit

* Binary unweighted trials use HySpecPro bounds. For K=2, Mt-KaHyPar receives K times epsilon plus identical per-block caps floor(W(1/K+epsilon)). The complementary block enforces the lower bound. Weighted and K-way trials use KaHyPar caps ceil((1+epsilon)W/K). Every final artifact passes an independent check of both conventions. Only the requested one determines run status.
* The upstream environment runs the original HySpecPro.py with its CLI arguments through runpy. All trial outputs are separate. The wrapper seeds Python, NumPy, Torch and CuPy. The original CMA may choose its own seed. Treat these as five trial labels with five upstream CMA repetitions each. GPU reductions and Mt-KaHyPar's default parallel preset may vary even with a fixed seed. Upstream may internally skip FM on OOM. The checkpoint and audit flag this as OOM and exclude degraded trials. Inspect before publishing.
* Each job is a fresh subprocess. Server spectral caching is disabled. CPU/GPU and code provenance accompany the metrics. A missing project Git repository gives a null git_commit and the code SHA-256 still identifies the source. Upstream stage timings unavailable from the original script are null. t_total is method-specific. Use wall_seconds for paired end-to-end time including interpreter startup, input hash and independent replay. RSS uses the process high-water mark. Memory fields with an mb suffix use MiB. SpecSweep records allocated Torch peaks. For upstream, the Linux supervisor also samples the process via nvidia-smi approximately twice per second to include CuPy. Brief spikes can escape sampling.
* The supervisor writes atomic JSON to server_results/runs, captures logs and saves final NumPy partitions plus original upstream .pt files. Resume checks trial parameters, feasibility, artifact hash, solver revision and input hash. Termination stops the Linux process group. Run `envs/specsweep/bin/python server_suite/aggregate_results.py --require-all` for production. Without this flag completeness is relative to the submitted plans. Missing or unexpected jobs, mixed revisions, checksum failures, infeasibility and solver errors block a clean freeze. Use only output matching a complete audit_report.json.
* Frozen CSVs contain verified trial rows, per-design min/mean/sample standard deviation/max, and paired comparisons. Compute percentages on per-design trial means of the requested objective and average equally across designs. Zero denominators are omitted from percentages. Speed is geometric mean baseline wall time divided by SpecSweep wall time. The two-sided Wilcoxon signed-rank test uses one paired mean difference per design, with all ties assigned p=1. No multiple-testing correction is applied. A single-method smoke intentionally produces a header-only comparisons file.

## Capacity planning

Run `python scripts/estimate_server_resources.py` with the local calibration files included. See [Stage 2.1 notes](../docs/stage2_1.md) for timing assumptions, caveats and the rental recommendation. These estimates are planning scenarios. No A100 or 4090 measurements are implied.

