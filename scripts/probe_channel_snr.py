#!/usr/bin/env python3
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from hybrid_bp_nsg.config import load_config
from hybrid_bp_nsg.code import build_code
from hybrid_bp_nsg.channels import simulate_frame
from hybrid_bp_nsg.bp import bp_decode


def main() -> None:
    ap = argparse.ArgumentParser(description="Channel/BP sanity probe for AWGN and CDL-C before expensive training/evaluation.")
    ap.add_argument("--config", default="configs/fir_hybrid_bp_nsg_full_v15.yaml")
    ap.add_argument("--profiles", nargs="+", default=["AWGN", "CDL_C"])
    ap.add_argument("--snrs", nargs="+", type=float, default=[1, 2, 3, 6, 10, 16])
    ap.add_argument("--frames", type=int, default=300)
    ap.add_argument("--bp-iters", type=int, default=20)
    ap.add_argument("--seed", type=int, default=31415)
    args = ap.parse_args()

    cfg = load_config(args.config)
    code = build_code(cfg)
    rng = np.random.default_rng(args.seed)
    tx_pos = np.asarray(code.transmitted_positions, dtype=np.int64)
    print("=== CHANNEL_SNR_PROBE v15.4 ===")
    print("config", args.config)
    print("code", {"n": code.n, "n_tx": code.n_transmitted, "k": code.k, "m": code.m, "rate": code.rate})
    print("profiles", args.profiles)
    print("snrs", args.snrs)
    print("frames", args.frames)
    print("columns: profile snr frames hard_ber mean_abs_llr median_abs_llr bp20_fer channel_type equalizer")
    for profile in args.profiles:
        for snr in args.snrs:
            hard_err = 0
            hard_bits = 0
            abs_llrs = []
            bp_fail = 0
            ch_types = defaultdict(int)
            eqs = defaultdict(int)
            for _ in range(int(args.frames)):
                f = simulate_frame(code, float(snr), profile, rng, cfg)
                llr_tx = np.asarray(f.llr_internal[tx_pos], dtype=np.float32)
                # All-zero codeword is used by the simulator, so hard bit=1 is an error.
                hard_err += int(np.sum(llr_tx < 0))
                hard_bits += int(llr_tx.size)
                abs_llrs.extend(np.abs(llr_tx).astype(float).tolist())
                bp = bp_decode(code, f.llr_internal, iterations=int(args.bp_iters), nms_alpha=float(cfg.get("bp", {}).get("nms_alpha", 0.8)), early_stop=True, collect_trace=False)
                bp_fail += 0 if bp.success else 1
                ch_types[str(f.channel_type)] += 1
                eqs[str(f.equalizer)] += 1
            arr = np.asarray(abs_llrs, dtype=float)
            print(
                f"RESULT profile={profile} snr={float(snr):.1f} frames={int(args.frames)} "
                f"hard_ber={hard_err/max(1,hard_bits):.8g} "
                f"mean_abs_llr={float(np.mean(arr)):.6g} median_abs_llr={float(np.median(arr)):.6g} "
                f"bp20_fer={bp_fail/max(1,int(args.frames)):.8g} "
                f"channel_type={dict(ch_types)} equalizer={dict(eqs)}",
                flush=True,
            )


if __name__ == "__main__":
    main()
