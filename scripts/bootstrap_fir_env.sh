#!/usr/bin/env bash
set -euo pipefail

cd "${1:-$PWD}"

source scripts/load_nibi_modules.sh

export PIP_CACHE_DIR="$PWD/.pip-cache"
mkdir -p "$PIP_CACHE_DIR"

if [ ! -d .venv ]; then
  echo "[BOOTSTRAP:NIBI] creating clean .venv"
  python -m venv .venv
fi

source .venv/bin/activate

# Keep local package first, but do not inherit CVMFS Python paths into the venv.
export PYTHONPATH="$PWD"

python -m pip install --upgrade pip setuptools wheel

if [ ! -f .venv/.nibi_grand_runtime_ok ]; then
  echo "[BOOTSTRAP:NIBI] installing runtime dependencies"
  python -m pip install -r .nibi_requirements_gpu.txt
  python -m pip install -e . --no-deps

  echo "[BOOTSTRAP:NIBI] applying TensorFlow CUDA library symlink helper"
  python - <<'PY'
import glob
import os
import pathlib
import sys

import tensorflow as tf

tf_dir = pathlib.Path(tf.__file__).resolve().parent
site_dir = tf_dir.parent
created = 0

for so in glob.glob(str(site_dir / "nvidia" / "*" / "lib" / "*.so*")):
    src = pathlib.Path(so)
    dst = tf_dir / src.name
    try:
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        dst.symlink_to(src)
        created += 1
    except Exception as e:
        print(f"WARN: could not symlink {src} -> {dst}: {e}")

ptxas_candidates = glob.glob(
    str(site_dir / "nvidia" / "cuda_nvcc" / "*" / "bin" / "ptxas")
)
if ptxas_candidates:
    dst = pathlib.Path(sys.prefix) / "bin" / "ptxas"
    try:
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        dst.symlink_to(pathlib.Path(ptxas_candidates[0]))
        print(f"ptxas_link: {dst} -> {ptxas_candidates[0]}")
    except Exception as e:
        print(f"WARN: could not create ptxas symlink: {e}")
else:
    print("WARN: no ptxas candidate found under venv NVIDIA packages")

print("tensorflow:", tf.__version__)
print("tensorflow_dir:", tf_dir)
print("nvidia_lib_symlinks_created:", created)
PY

  python -m pip check
  touch .venv/.nibi_grand_runtime_ok
else
  echo "[BOOTSTRAP:NIBI] runtime marker exists; skipping dependency reinstall"
  python -m pip install -e . --no-deps >/dev/null
fi

python scripts/check_runtime_deps.py
