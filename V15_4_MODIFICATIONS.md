# v15.4 modifications

v15.4 is intended to address the two main lessons from v15.3 full evaluation:

1. AWGN results are promising and packed GRAND reduces query cost, but CDL-C remains suspiciously hard even at high SNR.
2. Training is more stable than v14.3, but its ordering diagnostics are saturated and do not directly measure early GRAND-query quality.

Changes:

- Adds CDL-C channel sanity probe script and slurm: `scripts/probe_channel_snr.py` and `slurm/fir_hybrid_bp_nsg_v15_4_channel_probe.sbatch`.
- Uses strict actual Sionna CDL-C by default; no silent surrogate fallback in the full config.
- Uses `resource_mapping: spread` for CDL-C, spreading the 256 QPSK symbols over the 14x72 OFDM resource grid instead of placing them on the first contiguous REs.
- Sets a nonzero cyclic-prefix field in the ResourceGrid config.
- Adds `min_samples_per_point: 4000`, so adaptive evaluation no longer stops after only ~200 samples when FER is high.
- Adds a direct bit-ordering rank loss to better align AI training with GRAND search ordering.
- Adds top-8 and top-16 bit-recall diagnostics because top-32/top-64 were saturated in v15.3.
- Adds warmup+cosine LR and allows a longer 36-epoch training window with patience 10.
- Adds a fast generate+train slurm so training behavior can be checked before expensive full evaluation.

Recommended decision gate:

- Run channel probe first. If CDL-C hard BER and BP20 FER do not improve from 6 to 16 dB, do not trust CDL-C evaluation; inspect channel construction before full runs.
- Run fast generate+train next. If validation loss is stable and top-8/top-16 recalls improve, proceed to full generation/training/evaluation.
