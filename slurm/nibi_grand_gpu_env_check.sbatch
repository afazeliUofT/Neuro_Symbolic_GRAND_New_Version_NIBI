#!/usr/bin/env bash
#SBATCH --job-name=hyb-grand-nibi-gpucheck
#SBATCH --time=00:30:00
#SBATCH --partition=gpubase_bygpu_b1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --gpus-per-node=h100:1
#SBATCH --output=slurm-%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"

source scripts/activate_fir_env.sh

echo "host=$(hostname -f 2>/dev/null || hostname)"
echo "python=$(which python)"
python -VV

nvidia-smi -L
nvidia-smi

python - <<'PY'
import tensorflow as tf

print("tensorflow:", tf.__version__)
print("tf_build_info:", tf.sysconfig.get_build_info())
print("tf_gpus:", tf.config.list_physical_devices("GPU"))

if not tf.config.list_physical_devices("GPU"):
    raise SystemExit("ERROR: TensorFlow cannot see a GPU")
PY

python scripts/check_tf_gpu.py --require-gpu
python scripts/check_package_version.py
python scripts/check_runtime_deps.py
python scripts/check_config.py configs/fir_hybrid_bp_nsg_full_v15.yaml
python scripts/check_channel_models.py --config configs/fir_hybrid_bp_nsg_full_v15.yaml --profiles AWGN CDL_C
