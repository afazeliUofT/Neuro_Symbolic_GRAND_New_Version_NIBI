#!/usr/bin/env bash
#SBATCH --job-name=hyb-grand-v15-4-fast-train
#SBATCH --time=08:00:00
#SBATCH --partition=gpubase_bygpu_b3
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --gpus-per-node=h100:1
#SBATCH --output=slurm-%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"

CONFIG="configs/fir_hybrid_bp_nsg_fasttrain_v15.yaml"
OUT="outputs/hybrid_bp_nsg_v15_4_fasttrain"

bash scripts/bootstrap_fir_env.sh "$PWD"
source scripts/activate_fir_env.sh
python -m pip install -e . --no-deps

python scripts/check_package_version.py
python scripts/check_tf_gpu.py --require-gpu
python scripts/check_config.py "$CONFIG"
python scripts/check_model_forward.py --config "$CONFIG" --batch 2

rm -rf "$OUT"
# Generation is CPU-only to avoid TensorFlow/Sionna CUDA context leaks in workers.
CUDA_VISIBLE_DEVICES=-1 NVIDIA_VISIBLE_DEVICES=none python -m hybrid_bp_nsg.cli generate --config "$CONFIG"
python scripts/probe_v15_dataset.py --output "$OUT"
python -m hybrid_bp_nsg.cli train --config "$CONFIG"

echo "[DONE] fast v15.4 generate+train finished. Inspect $OUT/training/training_history.csv before full run."
