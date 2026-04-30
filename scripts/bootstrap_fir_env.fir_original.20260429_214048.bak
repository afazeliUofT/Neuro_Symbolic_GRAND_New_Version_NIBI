#!/usr/bin/env bash
# Bootstrap the FIR Python environment. Execute normally:
#   bash scripts/bootstrap_fir_env.sh "$PWD"
# For interactive use afterwards, source:
#   source scripts/activate_fir_env.sh
set -euo pipefail
cd "${1:-$PWD}"
if ! type module >/dev/null 2>&1; then
  for f in /etc/profile.d/modules.sh /etc/profile.d/lmod.sh /cvmfs/soft.computecanada.ca/config/profile/bash.sh /cvmfs/soft.computecanada.ca/config/profile/bash_modules.sh; do
    [ -r "$f" ] && source "$f"
  done
fi
module load python/3.12 2>/dev/null || true
module load scipy-stack 2>/dev/null || true
module load cuda/12.6 2>/dev/null || true
if [ ! -d .venv ]; then
  echo "[BOOTSTRAP] creating .venv with system site packages"
  python -m venv --system-site-packages .venv
fi
source .venv/bin/activate
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
python -m pip --version
need_runtime_install="$(python - <<'PY'
import importlib
mods = ['numpy', 'scipy', 'yaml', 'tensorflow', 'sionna']
missing = []
for m in mods:
    try:
        importlib.import_module(m)
    except Exception as e:
        missing.append(f'{m}:{type(e).__name__}')
print('YES' if missing else 'NO')
if missing:
    print('missing=' + ','.join(missing))
PY
)"
echo "[BOOTSTRAP] runtime dependency check:"
echo "$need_runtime_install"
if echo "$need_runtime_install" | grep -q '^YES'; then
  echo "[BOOTSTRAP] installing missing runtime dependencies from requirements.txt"
  python -m pip install --no-index -r requirements.txt || python -m pip install -r requirements.txt
fi
python -m pip install -e . --no-deps
python scripts/check_runtime_deps.py
