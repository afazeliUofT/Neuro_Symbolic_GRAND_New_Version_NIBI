from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Dict, List


def _snr_dir_name(snr: float) -> str:
    return f"snr_{float(snr):+0.1f}dB"


def _snrs_for_profile(ecfg: Dict[str, Any], profile: str) -> List[float]:
    grids = ecfg.get("profile_snr_db_grid", {}) or {}
    key = str(profile)
    key_u = key.upper().replace("-", "_")
    if isinstance(grids, dict) and (key in grids or key_u in grids):
        return [float(x) for x in grids.get(key, grids.get(key_u))]
    return [float(x) for x in ecfg.get("snr_db_grid", [0, 2, 4])]


def _rebuild_summary_if_needed(out_dir: Path, cfg: Dict[str, Any]) -> Path:
    # Always rebuild from completed per-point summaries. This keeps reports
    # correct after resumable/adaptive evaluation jobs that finish points across
    # multiple slurm submissions. Partial state files are ignored.
    src = out_dir / "evaluation" / "evaluation_summary.csv"
    ecfg = cfg.get("eval", {})
    decoders = list(ecfg.get("stop_decoders", ["hybrid_bp_nsg", "bp_nms_20", "bp_nms_50"]))
    rows: List[Dict[str, Any]] = []
    fieldnames = None
    for profile in ecfg.get("profiles", ["AWGN"]):
        for snr in _snrs_for_profile(ecfg, str(profile)):
            p = out_dir / "evaluation" / f"profile_{profile}" / _snr_dir_name(float(snr)) / "summary.csv"
            if not p.exists():
                continue
            point = list(csv.DictReader(p.open(newline="")))
            if point and fieldnames is None:
                fieldnames = list(point[0].keys())
            by_dec = {str(r.get("decoder", "")): r for r in point}
            for dec in decoders:
                if dec in by_dec:
                    rows.append(by_dec[dec])
    if rows and fieldnames:
        src.parent.mkdir(parents=True, exist_ok=True)
        with src.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(rows)
    return src


def report(cfg: Dict[str, Any]) -> None:
    out_dir = Path(cfg["project"]["output_dir"])
    src = _rebuild_summary_if_needed(out_dir, cfg)
    if not src.exists():
        raise RuntimeError(f"Missing evaluation summary and no per-point summaries found: {src}")
    rows = list(csv.DictReader(src.open()))
    rep = out_dir / "reports"
    rep.mkdir(parents=True, exist_ok=True)
    cols = [
        "profile", "snr_db", "decoder", "fer", "ber_internal", "payload_ber",
        "avg_latency_ms", "avg_queries", "p95_queries", "rescue_rate", "crc_fail_rate",
        "avg_crc_valid_candidates", "avg_parity_valid_candidates", "pattern_test_engine", "early_accept_crc_valid",
    ]
    lines = ["# Hybrid BP-NSG GRAND v15 Evaluation", "", "| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for r in rows:
        vals = []
        for c in cols:
            v = r.get(c, "")
            try:
                if c not in {"profile", "decoder", "pattern_test_engine", "early_accept_crc_valid"} and v != "":
                    v = f"{float(v):.6g}"
            except Exception:
                pass
            vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")
    (rep / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {src} and {rep/'README.md'}")
