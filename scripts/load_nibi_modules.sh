#!/usr/bin/env bash

# Load NIBI modules needed to create/use the Python venv.
# This is intentionally strict: failed module loads should stop the setup.

if ! type module >/dev/null 2>&1; then
  for f in \
    /etc/profile.d/modules.sh \
    /etc/profile.d/lmod.sh \
    /cvmfs/soft.computecanada.ca/config/profile/bash.sh \
    /cvmfs/soft.computecanada.ca/config/profile/bash_modules.sh
  do
    [ -r "$f" ] && source "$f" && break
  done
fi

type module >/dev/null 2>&1 || {
  echo "ERROR: module command is not available on this shell." >&2
  return 2 2>/dev/null || exit 2
}

# The NIBI probe showed versioned python/cuda loads require the StdEnv stack.
module reset >/dev/null 2>&1 || true

module load StdEnv/2023
module load gcc/12.3
module load python/3.12.4

# Do not load scipy-stack here.
# This package pins numpy>=2.1,<2.2 and scipy>=1.14, so the venv should own them.
# Also do not require system CUDA here; tensorflow[and-cuda] installs CUDA user-space libs in .venv.
