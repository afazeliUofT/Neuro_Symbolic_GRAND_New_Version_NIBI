#!/usr/bin/env bash
# Source from repo root:
#   source scripts/activate_fir_env.sh
# Loads FIR/Compute Canada modules and activates .venv.
if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  echo "ERROR: activate_fir_env.sh must be sourced, not executed." >&2
  echo "Use: source scripts/activate_fir_env.sh" >&2
  exit 2
fi
set +u
REPO_ROOT="${HYBRID_GRAND_REPO:-$PWD}"
cd "$REPO_ROOT"
if ! type module >/dev/null 2>&1; then
  for f in /etc/profile.d/modules.sh /etc/profile.d/lmod.sh /cvmfs/soft.computecanada.ca/config/profile/bash.sh /cvmfs/soft.computecanada.ca/config/profile/bash_modules.sh; do
    [ -r "$f" ] && source "$f"
  done
fi
module load python/3.12 2>/dev/null || true
module load scipy-stack 2>/dev/null || true
module load cuda/12.6 2>/dev/null || true
if [ ! -d .venv ]; then
  echo "ERROR: .venv not found. Run: bash scripts/bootstrap_fir_env.sh \"$PWD\"" >&2
  return 2
fi
source .venv/bin/activate
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
set -u
