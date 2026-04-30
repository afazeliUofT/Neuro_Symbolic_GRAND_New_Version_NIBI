#!/usr/bin/env bash

# Source from repo root:
#   source scripts/activate_fir_env.sh

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  echo "ERROR: activate_fir_env.sh must be sourced, not executed." >&2
  echo "Use: source scripts/activate_fir_env.sh" >&2
  exit 2
fi

set +u

REPO_ROOT="${HYBRID_GRAND_REPO:-$PWD}"
cd "$REPO_ROOT"

source scripts/load_nibi_modules.sh || return 2

if [ ! -d .venv ]; then
  echo "ERROR: .venv not found. Run: bash scripts/bootstrap_fir_env.sh \"$PWD\"" >&2
  return 2
fi

source .venv/bin/activate

export PIP_CACHE_DIR="$PWD/.pip-cache"
export PYTHONPATH="$PWD"

export TF_CPP_MIN_LOG_LEVEL="${TF_CPP_MIN_LOG_LEVEL:-1}"
export TF_FORCE_GPU_ALLOW_GROWTH=true
export TF_GPU_ALLOCATOR=cuda_malloc_async

set -u
