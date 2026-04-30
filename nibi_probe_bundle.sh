#!/usr/bin/env bash
set -u

ROOT="${1:-$PWD}"
cd "$ROOT" || { echo "ERROR: cannot cd to $ROOT" >&2; exit 1; }

TS="$(date +%Y%m%d_%H%M%S)"
OUT="$ROOT/nibi_env_probe_${TS}"
mkdir -p "$OUT"

exec > >(tee -a "$OUT/00_console.log") 2>&1

init_modules() {
  if ! type module >/dev/null 2>&1; then
    for f in \
      /etc/profile.d/modules.sh \
      /etc/profile.d/lmod.sh \
      /cvmfs/soft.computecanada.ca/config/profile/bash.sh \
      /cvmfs/soft.computecanada.ca/config/profile/bash_modules.sh
    do
      [[ -r "$f" ]] && source "$f" && break
    done
  fi
}

section() {
  printf '\n===== %s =====\n' "$*"
}

capture() {
  local name="$1"; shift
  section "$name"
  {
    echo "timestamp=$(date -Is)"
    echo "pwd=$(pwd)"
    echo "command: $*"
    "$@"
    local st=$?
    echo "[exit=$st]"
  } > "$OUT/${name}.txt" 2>&1
  cat "$OUT/${name}.txt"
  return 0
}

run_sh() {
  local name="$1"; shift
  capture "$name" bash -lc "$*"
}

init_modules

echo "NIBI / Hybrid-GRAND environment probe"
echo "root=$ROOT"
echo "out=$OUT"
echo "user=${USER:-unknown}"
echo "host=$(hostname -f 2>/dev/null || hostname)"
echo "date=$(date -Is)"

ZIP="Hybrid_GRAND_v15_4_AIResidual_ChannelChecked_Standalone.zip"

if [[ -f "$ZIP" && ! -d scripts ]]; then
  section "unzip package"
  unzip -o "$ZIP" || true
fi

cat > "$OUT/import_probe.py" <<'PY'
import importlib
import os
import platform
import site
import sys

print("executable:", sys.executable)
print("python:", sys.version.replace("\n", " "))
print("platform:", platform.platform())
print("prefix:", sys.prefix)
print("base_prefix:", getattr(sys, "base_prefix", ""))

try:
    print("sitepackages:", site.getsitepackages())
except Exception as e:
    print("sitepackages_error:", repr(e))

print("PYTHONPATH:", os.environ.get("PYTHONPATH"))
print("CUDA_VISIBLE_DEVICES:", os.environ.get("CUDA_VISIBLE_DEVICES"))
print("LD_LIBRARY_PATH:", os.environ.get("LD_LIBRARY_PATH"))

mods = ["numpy", "scipy", "yaml", "tensorflow", "sionna"]
for m in mods:
    try:
        mod = importlib.import_module(m)
        print(f"{m}: OK version={getattr(mod, '__version__', 'imported')} file={getattr(mod, '__file__', None)}")
    except Exception as e:
        print(f"{m}: ERROR {type(e).__name__}: {e}")

try:
    import tensorflow as tf
    print("tf_physical_devices:", tf.config.list_physical_devices())
    print("tf_gpus:", tf.config.list_physical_devices("GPU"))
    try:
        print("tf_build_info:", tf.sysconfig.get_build_info())
    except Exception as e:
        print("tf_build_info_error:", repr(e))
except Exception as e:
    print("tensorflow_deep_probe_error:", type(e).__name__, e)

try:
    from sionna.phy.fec.ldpc import LDPC5GEncoder, LDPC5GDecoder
    print("sionna_ldpc_import: OK", LDPC5GEncoder, LDPC5GDecoder)
except Exception as e:
    print("sionna_ldpc_import: ERROR", type(e).__name__, e)

try:
    from sionna.phy.ofdm import ResourceGrid
    from sionna.phy.channel import OFDMChannel
    from sionna.phy.channel.tr38901 import CDL, AntennaArray
    print("sionna_cdl_imports: OK", ResourceGrid, OFDMChannel, CDL, AntennaArray)
except Exception as e:
    print("sionna_cdl_imports: ERROR", type(e).__name__, e)
PY

run_sh 01_system '
set +e
echo "whoami=$(whoami)"
echo "hostname=$(hostname -f 2>/dev/null || hostname)"
echo "uname=$(uname -a)"
echo "shell=$SHELL"
echo "pwd=$PWD"
echo
echo "ulimit:"
ulimit -a
echo
echo "df:"
df -h . "$HOME" 2>/dev/null || true
echo
echo "quota:"
quota -s 2>/dev/null || true
echo
echo "lscpu:"
lscpu 2>/dev/null | sed -n "1,100p" || true
echo
echo "nvidia-smi on this node:"
nvidia-smi 2>/dev/null || true
'

run_sh 02_package '
set +e
echo "zip:"
ls -lh Hybrid_GRAND_v15_4_AIResidual_ChannelChecked_Standalone.zip 2>/dev/null || true
sha256sum Hybrid_GRAND_v15_4_AIResidual_ChannelChecked_Standalone.zip 2>/dev/null || true
unzip -l Hybrid_GRAND_v15_4_AIResidual_ChannelChecked_Standalone.zip 2>/dev/null | sed -n "1,240p" || true
echo
echo "package files:"
find . -maxdepth 3 -type f | sed "s#^\./##" | sort | head -400
echo
echo "pyproject.toml:"
sed -n "1,240p" pyproject.toml 2>/dev/null || true
echo
echo "requirements.txt:"
cat requirements.txt 2>/dev/null || true
echo
echo "bootstrap_fir_env.sh:"
sed -n "1,260p" scripts/bootstrap_fir_env.sh 2>/dev/null || true
echo
echo "activate_fir_env.sh:"
sed -n "1,220p" scripts/activate_fir_env.sh 2>/dev/null || true
echo
echo "v15.4 slurm scripts:"
for f in slurm/fir_hybrid_bp_nsg_v15_4_*.sbatch; do
  echo "--- $f"
  sed -n "1,180p" "$f"
done 2>/dev/null || true
'

run_sh 03_slurm '
set +e
command -v sbatch || true
command -v sinfo || true
command -v scontrol || true
sbatch --version 2>/dev/null || true
echo
echo "sinfo:"
sinfo -o "%P %.8a %.10l %.6D %G %N" 2>/dev/null | sed -n "1,160p" || true
echo
echo "scontrol show partition:"
scontrol show partition 2>/dev/null | sed -n "1,300p" || true
echo
echo "current user queue:"
squeue -u "${USER:-$LOGNAME}" 2>/dev/null | sed -n "1,120p" || true
'

run_sh 04_modules '
set +e
if ! type module >/dev/null 2>&1; then
  for f in /etc/profile.d/modules.sh /etc/profile.d/lmod.sh /cvmfs/soft.computecanada.ca/config/profile/bash.sh /cvmfs/soft.computecanada.ca/config/profile/bash_modules.sh; do
    [ -r "$f" ] && source "$f" && break
  done
fi

type module || true
module --version 2>&1 || true
module list 2>&1 || true

echo
echo "module avail python:"
module avail python 2>&1 | sed -n "1,180p" || true

echo
echo "module spider python/3.12:"
module spider python/3.12 2>&1 | sed -n "1,140p" || true

echo
echo "module spider python/3.11:"
module spider python/3.11 2>&1 | sed -n "1,100p" || true

echo
echo "module avail cuda:"
module avail cuda 2>&1 | sed -n "1,200p" || true

echo
echo "module spider cuda/12.6:"
module spider cuda/12.6 2>&1 | sed -n "1,140p" || true

echo
echo "module avail scipy-stack:"
module avail scipy-stack 2>&1 | sed -n "1,140p" || true

echo
echo "module avail tensorflow:"
module avail tensorflow 2>&1 | sed -n "1,100p" || true
'

run_sh 05_cvmfs_wheels '
set +e
ls -ld /cvmfs /cvmfs/soft.computecanada.ca /cvmfs/soft.computecanada.ca/custom/python/wheelhouse 2>/dev/null || true
echo
echo "pip/python-related environment:"
env | grep -E "^(PIP|PYTHON|VIRTUAL_ENV|CUDA|LD_LIBRARY_PATH)=" | sort || true
echo
echo "selected wheels under Alliance wheelhouse, if visible:"
timeout 60s bash -lc '\''find /cvmfs/soft.computecanada.ca/custom/python/wheelhouse -maxdepth 4 -type f \( -iname "tensorflow*cp3*.whl" -o -iname "sionna*whl" -o -iname "numpy*cp3*.whl" -o -iname "scipy*cp3*.whl" -o -iname "pyyaml*cp3*.whl" \) 2>/dev/null | sort | head -240'\'' || true
'

try_stack() {
  local label="$1"; shift || true
  local file="$OUT/stack_${label}.txt"

  section "stack_${label}"

  (
    set +e
    init_modules

    if [[ "$label" != "current" ]]; then
      module --force purge 2>/dev/null || module purge 2>/dev/null || true
      for m in "$@"; do
        echo "+ module load $m"
        module load "$m" 2>&1
        echo "module_load_status[$m]=$?"
      done
    fi

    echo
    echo "--- module list ---"
    module list 2>&1 || true

    echo
    echo "--- executables ---"
    which python 2>/dev/null || true
    which python3 2>/dev/null || true
    which pip 2>/dev/null || true

    echo
    echo "--- python/pip ---"
    python -VV 2>&1 || true
    python -m pip --version 2>&1 || true
    python -m pip config list -v 2>&1 || true

    echo
    echo "--- import probe ---"
    timeout 180s python "$OUT/import_probe.py" 2>&1 || true

    echo
    echo "--- requirements no-index dry-run ---"
    if [[ -f requirements.txt ]]; then
      timeout 180s python -m pip install --dry-run --no-index -r requirements.txt 2>&1 || true
    fi

    echo
    echo "--- temporary venv --system-site-packages probe ---"
    TMPV="$OUT/tmp_venv_${label}"
    rm -rf "$TMPV"
    python -m venv --system-site-packages "$TMPV" 2>&1 || true

    if [[ -x "$TMPV/bin/python" ]]; then
      source "$TMPV/bin/activate"
      python -VV 2>&1 || true
      python -m pip --version 2>&1 || true
      timeout 180s python "$OUT/import_probe.py" 2>&1 || true
      deactivate 2>/dev/null || true
    fi

    rm -rf "$TMPV"

    echo
    echo "--- package checks via PYTHONPATH, no install ---"
    if [[ -d scripts ]]; then
      PYTHONPATH="$ROOT:${PYTHONPATH:-}" timeout 120s python scripts/check_runtime_deps.py 2>&1 || true
      PYTHONPATH="$ROOT:${PYTHONPATH:-}" timeout 120s python scripts/check_package_version.py 2>&1 || true
      PYTHONPATH="$ROOT:${PYTHONPATH:-}" timeout 240s python scripts/check_config.py configs/fir_hybrid_bp_nsg_full_v15.yaml 2>&1 || true
    fi
  ) > "$file" 2>&1

  cat "$file"
}

try_stack current
try_stack fir_assumed python/3.12 scipy-stack cuda/12.6
try_stack py312_scistack python/3.12 scipy-stack
try_stack py311_scistack_cuda126 python/3.11 scipy-stack cuda/12.6

ACCOUNT_LINE=""
if [[ -n "${SBATCH_ACCOUNT:-}" ]]; then
  ACCOUNT_LINE="#SBATCH --account=${SBATCH_ACCOUNT}"
fi

GPU_SBATCH="$OUT/nibi_gpu_probe.sbatch"

cat > "$GPU_SBATCH" <<SBATCH
#!/usr/bin/env bash
#SBATCH --job-name=nibi-grand-probe
#SBATCH --time=00:15:00
#SBATCH --partition=${GPU_PARTITION:-gpubase_bygpu_b3}
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gpus-per-node=${GPU_GRES:-h100:1}
${ACCOUNT_LINE}
#SBATCH --output=${OUT}/gpu_probe-%j.out

set -uo pipefail

ROOT="$ROOT"
OUT="$OUT"
LOG="\$OUT/gpu_probe_\${SLURM_JOB_ID:-nojob}.log"

exec > >(tee -a "\$LOG") 2>&1

init_modules() {
  if ! type module >/dev/null 2>&1; then
    for f in /etc/profile.d/modules.sh /etc/profile.d/lmod.sh /cvmfs/soft.computecanada.ca/config/profile/bash.sh /cvmfs/soft.computecanada.ca/config/profile/bash_modules.sh; do
      [[ -r "\$f" ]] && source "\$f" && break
    done
  fi
}

init_modules

module --force purge 2>/dev/null || module purge 2>/dev/null || true
module load python/3.12 2>&1 || true
module load scipy-stack 2>&1 || true
module load cuda/12.6 2>&1 || true
module list 2>&1 || true

echo "job=\${SLURM_JOB_ID:-unknown}"
echo "host=\$(hostname -f 2>/dev/null || hostname)"
echo "date=\$(date -Is)"

echo
echo "--- GPU visibility ---"
nvidia-smi -L 2>&1 || true
nvidia-smi 2>&1 || true

echo
echo "--- Python / pip ---"
python -VV 2>&1 || true
python -m pip --version 2>&1 || true

echo
echo "--- import probe on GPU node ---"
timeout 240s python "\$OUT/import_probe.py" 2>&1 || true

echo
echo "--- package GPU checks ---"
if [[ -d "\$ROOT/scripts" ]]; then
  PYTHONPATH="\$ROOT:\${PYTHONPATH:-}" timeout 180s python "\$ROOT/scripts/check_tf_gpu.py" --require-gpu 2>&1 || true
  PYTHONPATH="\$ROOT:\${PYTHONPATH:-}" timeout 360s python "\$ROOT/scripts/check_channel_models.py" --config "\$ROOT/configs/fir_hybrid_bp_nsg_full_v15.yaml" --profiles AWGN CDL_C 2>&1 || true
fi

tar -czf "\$ROOT/nibi_gpu_probe_${TS}_\${SLURM_JOB_ID:-nojob}.tar.gz" -C "\$ROOT" "$(basename "$OUT")" 2>/dev/null || true
SBATCH

section "gpu probe sbatch"
echo "wrote $GPU_SBATCH"

if command -v sbatch >/dev/null 2>&1 && [[ "${SUBMIT_GPU_PROBE:-1}" != "0" ]]; then
  sbatch "$GPU_SBATCH" | tee "$OUT/gpu_sbatch_submission.txt" || true
else
  echo "GPU probe not submitted. Submit manually with: sbatch $GPU_SBATCH" | tee "$OUT/gpu_sbatch_submission.txt"
fi

TAR="$ROOT/nibi_env_probe_${TS}.tar.gz"
tar -czf "$TAR" -C "$ROOT" "$(basename "$OUT")"

echo
echo "Created login/package probe bundle: $TAR"
echo "After the GPU probe job finishes, also attach any nibi_gpu_probe_${TS}_*.tar.gz file."
