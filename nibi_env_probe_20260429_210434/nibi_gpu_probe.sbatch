#!/usr/bin/env bash
#SBATCH --job-name=nibi-grand-probe
#SBATCH --time=00:15:00
#SBATCH --partition=gpubase_bygpu_b3
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gpus-per-node=h100:1

#SBATCH --output=/home/rsadve1/scratch/Neuro_Symbolic_GRAND/nibi_env_probe_20260429_210434/gpu_probe-%j.out

set -uo pipefail

ROOT="/home/rsadve1/scratch/Neuro_Symbolic_GRAND"
OUT="/home/rsadve1/scratch/Neuro_Symbolic_GRAND/nibi_env_probe_20260429_210434"
LOG="$OUT/gpu_probe_${SLURM_JOB_ID:-nojob}.log"

exec > >(tee -a "$LOG") 2>&1

init_modules() {
  if ! type module >/dev/null 2>&1; then
    for f in /etc/profile.d/modules.sh /etc/profile.d/lmod.sh /cvmfs/soft.computecanada.ca/config/profile/bash.sh /cvmfs/soft.computecanada.ca/config/profile/bash_modules.sh; do
      [[ -r "$f" ]] && source "$f" && break
    done
  fi
}

init_modules

module --force purge 2>/dev/null || module purge 2>/dev/null || true
module load python/3.12 2>&1 || true
module load scipy-stack 2>&1 || true
module load cuda/12.6 2>&1 || true
module list 2>&1 || true

echo "job=${SLURM_JOB_ID:-unknown}"
echo "host=$(hostname -f 2>/dev/null || hostname)"
echo "date=$(date -Is)"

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
timeout 240s python "$OUT/import_probe.py" 2>&1 || true

echo
echo "--- package GPU checks ---"
if [[ -d "$ROOT/scripts" ]]; then
  PYTHONPATH="$ROOT:${PYTHONPATH:-}" timeout 180s python "$ROOT/scripts/check_tf_gpu.py" --require-gpu 2>&1 || true
  PYTHONPATH="$ROOT:${PYTHONPATH:-}" timeout 360s python "$ROOT/scripts/check_channel_models.py" --config "$ROOT/configs/fir_hybrid_bp_nsg_full_v15.yaml" --profiles AWGN CDL_C 2>&1 || true
fi

tar -czf "$ROOT/nibi_gpu_probe_20260429_210434_${SLURM_JOB_ID:-nojob}.tar.gz" -C "$ROOT" "nibi_env_probe_20260429_210434" 2>/dev/null || true
