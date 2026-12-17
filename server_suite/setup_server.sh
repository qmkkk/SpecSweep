#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1 DGLBACKEND=pytorch
nvidia-smi
nproc
free -h
df -h .
mkdir -p envs .cache/server server_results
export TMPDIR="$PWD/.cache/server" UV_CACHE_DIR="$PWD/.cache/uv" UV_PYTHON_INSTALL_DIR="$PWD/.cache/python"
export CUPY_CACHE_DIR="$TMPDIR/cupy" MPLCONFIGDIR="$TMPDIR/mpl" PIP_CACHE_DIR="$TMPDIR/pip"
if command -v uv >/dev/null; then
  UV=(uv)
else
  if [[ ! -x .cache/uv-tools/bin/uv ]]; then
    python3 -m pip install --target "$PWD/.cache/uv-tools" uv
  fi
  UV=(.cache/uv-tools/bin/uv)
fi
for pair in specsweep:3.11 hyspecpro:3.10; do
  v="envs/${pair%:*}"
  [[ -x "$v/bin/python" ]] || "${UV[@]}" venv --python "${pair#*:}" "$v"
  "$v/bin/python" -c 'import sys;assert sys.prefix!=sys.base_prefix and sys.version.startswith(sys.argv[1]+".")' "${pair#*:}"
done
SP=envs/specsweep/bin/python
HY=envs/hyspecpro/bin/python
"${UV[@]}" pip install --python "$SP" --index https://download.pytorch.org/whl/cu128 'torch==2.9.0+cu128'
"${UV[@]}" pip install --python "$SP" numpy==2.1.3 scipy==1.15.3 numba==0.61.0 cma==4.6.0 mtkahypar==1.7.1 pandas matplotlib psutil pymupdf
"$SP" -c 'import torch,cma,numba,scipy,mtkahypar,pandas,matplotlib; print("SpecSweep and Mt-KaHyPar ready",torch.__version__,torch.cuda.get_device_name(), torch.ones(1,device="cuda").item())'
if command -v openroad; then openroad -version; else echo "OpenROAD/TritonPart unavailable (optional)"; fi
hy_install() {
  "${UV[@]}" pip install --python "$HY" --index https://download.pytorch.org/whl/cu124 'torch==2.4.0+cu124' || return 1
  "${UV[@]}" pip install --python "$HY" 'numpy==1.26.4' scipy==1.15.3 cma==4.6.0 cupy-cuda12x==13.6.0 nvidia-cuda-runtime-cu12==12.4.127 psutil || return 1
  "${UV[@]}" pip install --python "$HY" --find-links "${DGL_WHEELS:-https://data.dgl.ai/wheels/torch-2.4/cu124/repo.html}" 'dgl==2.4.0+cu124' 'numpy<2' || return 1
  local libs
  libs=$(printf '%s:' "$PWD"/envs/hyspecpro/lib/python3.10/site-packages/nvidia/*/lib)
  LD_LIBRARY_PATH="${libs%:}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" "$HY" -c 'import torch,dgl,cupy,cma,scipy; from cupyx.scipy.sparse.linalg import eigsh; print("HySpecPro ready",torch.__version__,dgl.__version__,cupy.__version__,dgl.graph(([0],[1])).to("cuda:0"),cupy.ones(4).sum())' || return 1
}
fail=0
hy_install || { echo "HySpecPro setup FAILED. Verify CUDA 12.4 libraries and DGL wheel host access." >&2; fail=1; }
"$SP" -B server_suite/prepare.py
"$SP" -m pip freeze > server_results/specsweep.freeze 2>/dev/null || "${UV[@]}" pip freeze --python "$SP" > server_results/specsweep.freeze
"${UV[@]}" pip freeze --python "$HY" > server_results/hyspecpro.freeze
exit "$fail"
