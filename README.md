# Hybrid BP + AI-Residual GRAND v15.4 channel-checked standalone

v15.4 is a standalone replacement package for the residual AI/Tanner-GRAND decoder.

Main changes versus v15.3:

- Adds channel sanity probes for CDL-C before expensive training/evaluation.
- Makes CDL-C use strict actual Sionna CDL-C in the full config and spreads QPSK symbols across the OFDM resource grid.
- Adds a minimum 4000 samples per profile/SNR evaluation point, while retaining the 100-error or 60000-frame adaptive stop.
- Adds a direct bit-ordering rank loss plus top-8/top-16 bit recall diagnostics.
- Uses warmup+cosine LR and a longer/patient training window.
- Adds a fast generate+train slurm to inspect training behavior before full evaluation.

See `COMMAND_FLOW.md` and `V15_4_MODIFICATIONS.md`.
