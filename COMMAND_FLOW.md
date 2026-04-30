# v15.4 command flow

PC side:

```bash
scp -r Downloads\\Hybrid_GRAND_v15_4_AIResidual_ChannelChecked_Standalone.zip rsadve1@fir.computecanada.ca:~/scratch/Neuro_Symbolic_GRAND/
```

FIR side, after removing the current package contents:

```bash
cd ~/scratch/Neuro_Symbolic_GRAND
unzip -o Hybrid_GRAND_v15_4_AIResidual_ChannelChecked_Standalone.zip

bash scripts/bootstrap_fir_env.sh "$PWD"
source scripts/activate_fir_env.sh
python -m pip install -e . --no-deps

python scripts/check_package_version.py
python scripts/check_runtime_deps.py
python scripts/check_config.py configs/fir_hybrid_bp_nsg_full_v15.yaml
python scripts/check_channel_models.py --config configs/fir_hybrid_bp_nsg_full_v15.yaml --profiles AWGN CDL_C
```

Recommended slurms:

```bash
# Safe to run in parallel
sbatch slurm/fir_hybrid_bp_nsg_v15_4_selftest.sbatch
sbatch slurm/fir_hybrid_bp_nsg_v15_4_channel_probe.sbatch
```

Inspect the channel probe. CDL-C hard BER / BP20 FER should improve as SNR increases from 6 to 16 dB. If it does not, do not start full training/evaluation.

Fast training behavior check:

```bash
sbatch slurm/fir_hybrid_bp_nsg_v15_4_fast_generate_train.sbatch
```

If fast training looks healthy, run full generation:

```bash
sbatch slurm/fir_hybrid_bp_nsg_v15_4_generate.sbatch
```

After full generation passes the dataset probe:

```bash
sbatch slurm/fir_hybrid_bp_nsg_v15_4_train.sbatch
```

After full training looks healthy:

```bash
sbatch slurm/fir_hybrid_bp_nsg_v15_4_evaluate_report_resume.sbatch
```

The evaluation slurm is resumable. If wall-time hits, resubmit the same slurm.
