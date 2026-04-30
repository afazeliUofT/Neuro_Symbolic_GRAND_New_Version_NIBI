#!/usr/bin/env bash
#SBATCH --job-name=hyb-grand-v15-4-channel-probe
#SBATCH --time=02:00:00
#SBATCH --partition=gpubase_bygpu_b3
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --gpus-per-node=h100:1
#SBATCH --output=slurm-%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"

bash scripts/bootstrap_fir_env.sh "$PWD"
source scripts/activate_fir_env.sh
python -m pip install -e . --no-deps

python scripts/check_package_version.py
python scripts/check_tf_gpu.py --require-gpu
python scripts/check_config.py configs/fir_hybrid_bp_nsg_full_v15.yaml
python scripts/check_channel_models.py --config configs/fir_hybrid_bp_nsg_full_v15.yaml --profiles AWGN CDL_C

python scripts/probe_channel_snr.py \
  --config configs/fir_hybrid_bp_nsg_full_v15.yaml \
  --profiles AWGN CDL_C \
  --snrs 1 2 3 4 5 6 8 10 12 14 16 \
  --frames 300 \
  --bp-iters 20
