#!/usr/bin/env bash
#SBATCH --job-name=hyb-grand-v15-eval
#SBATCH --time=24:00:00
#SBATCH --partition=gpubase_bygpu_b3
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --gpus-per-node=h100:1
#SBATCH --output=slurm-%x-%j.out
#SBATCH --signal=B:USR1@300
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
CONFIG="configs/fir_hybrid_bp_nsg_full_v15.yaml"
OUTDIR="outputs/hybrid_bp_nsg_v15_4_pusch_cdl_channelchecked_full"

bash scripts/bootstrap_fir_env.sh "$PWD"
source scripts/activate_fir_env.sh
python scripts/check_package_version.py
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export TF_CPP_MIN_LOG_LEVEL="${TF_CPP_MIN_LOG_LEVEL:-1}"
export TF_FORCE_GPU_ALLOW_GROWTH=true
export TF_GPU_ALLOCATOR=cuda_malloc_async
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-32}
export OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK:-32}
export MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-32}
export NUMEXPR_NUM_THREADS=${SLURM_CPUS_PER_TASK:-32}
export TF_NUM_INTRAOP_THREADS=${SLURM_CPUS_PER_TASK:-32}
export TF_NUM_INTEROP_THREADS=8

on_signal() {
  echo "[SIGNAL] wall-time/preemption signal received; rebuilding report from completed points if possible."
  python -m hybrid_bp_nsg.cli report --config "$CONFIG" || true
  exit 0
}
trap on_signal USR1 TERM

python scripts/check_tf_gpu.py --require-gpu
python scripts/check_config.py "$CONFIG"
python scripts/check_channel_models.py --config "$CONFIG" --profiles AWGN CDL_C

# v15 evaluate is intrinsically resumable: completed profile/SNR summary.csv files are skipped.
python -m hybrid_bp_nsg.cli evaluate --config "$CONFIG"
python -m hybrid_bp_nsg.cli report --config "$CONFIG"

echo "[DONE] v15 resumable evaluation/report complete. Re-submit this same slurm if wall-time interrupted before all points completed."
