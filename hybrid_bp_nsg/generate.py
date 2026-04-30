from __future__ import annotations

import json
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np


def _force_cpu_for_generation() -> None:
    """Hide CUDA before TensorFlow/Sionna imports in generation workers."""
    # Use -1 rather than an empty string because some HPC/CUDA stacks still
    # expose a Slurm GPU context when CUDA_VISIBLE_DEVICES is empty.
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ["NVIDIA_VISIBLE_DEVICES"] = "none"
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "1")
    os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")


def _disable_tensorflow_gpus_if_imported() -> None:
    """Best-effort guard for TensorFlow/Sionna imports inside generation.

    This must run before any TensorFlow op creates a CUDA context. It is safe
    when TensorFlow is not installed and safe on CPU-only nodes.
    """
    try:
        import tensorflow as tf  # type: ignore
        try:
            tf.config.set_visible_devices([], "GPU")
        except Exception:
            pass
    except Exception:
        pass


def _force_single_thread_worker() -> None:
    """Prevent 8/32 generation workers from each using all BLAS/TF threads."""
    for name in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "TF_NUM_INTRAOP_THREADS",
        "TF_NUM_INTEROP_THREADS",
    ):
        os.environ[name] = "1"


def _choose(rng: np.random.Generator, vals: List[Any], probs: List[float] | None):
    if probs is None:
        return vals[int(rng.integers(0, len(vals)))]
    p = np.asarray(probs, dtype=np.float64)
    p = p / max(float(p.sum()), 1e-12)
    return vals[int(rng.choice(len(vals), p=p))]


def _generate_one(code, cfg: Dict[str, Any], rng: np.random.Generator, split: str, forced_profile: str | None = None, forced_snr_db: float | None = None) -> Dict[str, Any] | None:
    # Import these only after the worker has hidden CUDA. This prevents TensorFlow/Sionna
    # from touching the GPU during dataset generation on GPU smoke jobs.
    from .bp import bp_decode
    from .channels import simulate_frame
    from .features import build_rescue_features, build_training_labels

    dcfg = cfg.get("data", {})
    rcfg = cfg.get("rescue", {})
    mcfg = cfg.get("model", {})
    bcfg = cfg.get("bp", {})
    profiles = list(dcfg.get("profiles", ["AWGN"]))
    profile_probs = dcfg.get("profile_probs", None)
    profile = str(forced_profile) if forced_profile is not None else str(_choose(rng, profiles, profile_probs))

    # v15.4: allow fixed profile/SNR requests from the stratified generator.
    # This avoids the v15.2 failure mode where rejection filtering kept mostly
    # AWGN samples even when the proposal distribution requested many CDL-C frames.
    if forced_snr_db is not None:
        snr_db = float(forced_snr_db)
    else:
        profile_snr_grids = dcfg.get("profile_snr_db_grid", {}) or {}
        profile_snr_probs = dcfg.get("profile_snr_probs", {}) or {}
        profile_key = profile
        profile_key_u = profile.upper().replace("-", "_")
        if isinstance(profile_snr_grids, dict) and (profile_key in profile_snr_grids or profile_key_u in profile_snr_grids):
            snrs = list(profile_snr_grids.get(profile_key, profile_snr_grids.get(profile_key_u)))
            probs = None
            if isinstance(profile_snr_probs, dict):
                probs = profile_snr_probs.get(profile_key, profile_snr_probs.get(profile_key_u))
            snr_db = float(_choose(rng, snrs, probs))
        else:
            snrs = list(dcfg.get("failed_snr_db_grid", [2, 3, 4]))
            snr_probs = dcfg.get("failed_snr_probs", None)
            snr_db = float(_choose(rng, snrs, snr_probs))

    frame = simulate_frame(code, snr_db, profile, rng, cfg)
    bp = bp_decode(
        code,
        frame.llr_internal,
        iterations=int(dcfg.get("bp_collect_iterations", bcfg.get("hybrid_main_iterations", 20))),
        nms_alpha=float(bcfg.get("nms_alpha", 0.8)),
        early_stop=bool(bcfg.get("early_stop", True)),
        collect_trace=True,
    )
    if bool(dcfg.get("sample_failed_only", True)) and bp.success:
        return None

    fp = build_rescue_features(
        code,
        frame.llr_internal,
        bp,
        snr_db,
        profile,
        num_segments=int(mcfg.get("num_segments", 8)),
        target_basis=str(rcfg.get("target_basis", "bp")),
    )
    labels = build_training_labels(code, fp, frame.codeword_internal, bp, rcfg, mcfg, llr_internal=frame.llr_internal)
    tw = int(np.asarray(labels["target_weight"]).reshape(-1)[0])

    if bool(dcfg.get("filter_by_target_weight", False)):
        if tw < int(dcfg.get("min_target_weight", 1)) or tw > int(dcfg.get("max_target_weight", rcfg.get("max_expanded_weight", 32))):
            return None
    if bool(dcfg.get("require_candidate_positive", False)):
        pos = int(np.sum(labels["candidate_labels"].astype(np.uint8) * labels["candidate_valid"].astype(np.uint8)))
        if pos <= 0:
            return None
    if bool(dcfg.get("require_reachable", False)):
        if int(labels["standard_reachable"]) == 0 and int(labels["expanded_reachable"]) == 0:
            return None

    return {
        "var_features": fp["var_features"].astype(np.float16),
        "check_features": fp["check_features"].astype(np.float16),
        "global_features": fp["global_features"].astype(np.float16),
        "heuristic_order": fp["heuristic_order"].astype(np.int16),
        "bit_labels": labels["bit_labels"].astype(np.uint8),
        "segment_labels": labels["segment_labels"].astype(np.uint8),
        "weight_label": labels["weight_label"].astype(np.int16),
        "standard_reachable": labels["standard_reachable"].astype(np.uint8),
        "expanded_reachable": labels["expanded_reachable"].astype(np.uint8),
        "rescueable": labels["rescueable"].astype(np.uint8),
        "candidate_features": labels["candidate_features"].astype(np.float16),
        "candidate_labels": labels["candidate_labels"].astype(np.uint8),
        "candidate_valid": labels["candidate_valid"].astype(np.uint8),
        "profile_id": fp["profile_id"].astype(np.int16),
        "snr_db": fp["snr_db"].astype(np.float16),
        "bp_success": np.array(int(bp.success), dtype=np.uint8),
        "target_weight": labels["target_weight"].astype(np.int16),
        "bp_residual_weight": labels["bp_residual_weight"].astype(np.int16),
        "transport_k": np.array(int(code.transport_k), dtype=np.int16),
    }


def _stack_rows(rows: List[Dict[str, Any]]) -> Dict[str, np.ndarray]:
    keys = list(rows[0].keys())
    return {k: np.stack([r[k] for r in rows], axis=0) for k in keys}


def _worker_chunk(args) -> Dict[str, Any]:
    _force_cpu_for_generation()
    _force_single_thread_worker()
    _disable_tensorflow_gpus_if_imported()
    from .code import build_code

    if len(args) == 8:
        cfg, split, want, worker_id, seed, out_dir, forced_profile, forced_snr_db = args
    else:
        cfg, split, want, worker_id, seed, out_dir = args
        forced_profile, forced_snr_db = None, None
    rng = np.random.default_rng(seed)
    code = build_code(cfg)
    out_path = Path(out_dir) / "datasets" / split
    out_path.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, Any]] = []
    attempted = 0
    max_attempts = int(max(want, want * int(cfg.get("data", {}).get("max_attempt_multiplier", 80))))
    while len(rows) < want and attempted < max_attempts:
        attempted += 1
        item = _generate_one(code, cfg, rng, split, forced_profile=forced_profile, forced_snr_db=forced_snr_db)
        if item is not None:
            rows.append(item)
    if rows:
        arrs = _stack_rows(rows)
        fname = out_path / f"{split}_w{worker_id:03d}_0000.npz"
        np.savez_compressed(fname, **arrs)
    else:
        fname = out_path / f"{split}_w{worker_id:03d}_EMPTY.txt"
        fname.write_text("no rows kept\n", encoding="utf-8")
    return {"split": split, "kept": len(rows), "attempted": attempted, "shards": int(bool(rows)), "prefix": f"w{worker_id:03d}", "profile": forced_profile, "snr_db": forced_snr_db}


def _chunk_plan(total: int, shard: int) -> List[int]:
    out = []
    rem = int(total)
    while rem > 0:
        k = min(int(shard), rem)
        out.append(k)
        rem -= k
    return out



def _largest_remainder_counts(total: int, weights: List[float]) -> List[int]:
    if total <= 0:
        return [0 for _ in weights]
    w = np.asarray(weights, dtype=np.float64)
    if w.size == 0:
        return []
    if float(w.sum()) <= 0:
        w = np.ones_like(w)
    w = w / float(w.sum())
    raw = w * int(total)
    base = np.floor(raw).astype(int)
    rem = int(total) - int(base.sum())
    if rem > 0:
        order = np.argsort(-(raw - base))
        for i in order[:rem]:
            base[int(i)] += 1
    return [int(x) for x in base.tolist()]


def _profile_weight_map(dcfg: Dict[str, Any], profiles: List[str]) -> Dict[str, float]:
    explicit = dcfg.get("stratified_profile_fracs", None)
    if isinstance(explicit, dict):
        vals = {}
        for p in profiles:
            vals[p] = float(explicit.get(p, explicit.get(str(p).upper().replace("-", "_"), 0.0)))
        if sum(vals.values()) > 0:
            return vals
    probs = dcfg.get("profile_probs", None)
    if probs is not None and len(probs) == len(profiles):
        return {str(p): float(probs[i]) for i, p in enumerate(profiles)}
    return {str(p): 1.0 for p in profiles}


def _snr_grid_for_profile(dcfg: Dict[str, Any], profile: str) -> Tuple[List[float], List[float]]:
    grids = dcfg.get("profile_snr_db_grid", {}) or {}
    probs_map = dcfg.get("profile_snr_probs", {}) or {}
    key = str(profile)
    key_u = key.upper().replace("-", "_")
    if isinstance(grids, dict) and (key in grids or key_u in grids):
        snrs = [float(x) for x in grids.get(key, grids.get(key_u))]
        probs = None
        if isinstance(probs_map, dict):
            probs = probs_map.get(key, probs_map.get(key_u))
        if probs is not None and len(probs) == len(snrs):
            weights = [float(x) for x in probs]
        else:
            weights = [1.0 for _ in snrs]
        return snrs, weights
    snrs = [float(x) for x in dcfg.get("failed_snr_db_grid", [2, 3, 4])]
    probs = dcfg.get("failed_snr_probs", None)
    weights = [float(x) for x in probs] if probs is not None and len(probs) == len(snrs) else [1.0 for _ in snrs]
    return snrs, weights


def _make_generation_tasks(cfg: Dict[str, Any], out_dir: Path) -> List[Tuple[Any, ...]]:
    dcfg = cfg.get("data", {})
    shard = int(dcfg.get("shard_size", 250))
    seed0 = int(cfg.get("project", {}).get("seed", 31415))
    tasks: List[Tuple[Any, ...]] = []
    wid = 0

    for split, total in [("train", int(dcfg.get("train_samples", 0))), ("val", int(dcfg.get("val_samples", 0)))]:
        if not bool(dcfg.get("stratified_generation", False)):
            for want in _chunk_plan(total, shard):
                tasks.append((cfg, split, want, wid, seed0 + 1009 * wid + (0 if split == "train" else 777777), str(out_dir), None, None))
                wid += 1
            continue

        profiles = [str(x) for x in dcfg.get("profiles", ["AWGN"])]
        pweights = _profile_weight_map(dcfg, profiles)
        categories: List[Tuple[str, float, float]] = []
        for prof in profiles:
            snrs, sweights = _snr_grid_for_profile(dcfg, prof)
            for snr, sw in zip(snrs, sweights):
                categories.append((prof, float(snr), float(pweights.get(prof, 1.0)) * float(sw)))
        counts = _largest_remainder_counts(total, [c[2] for c in categories])
        print(f"Stratified generation plan split={split}:")
        for (prof, snr, _w), count in zip(categories, counts):
            print(f"  profile={prof} snr={snr:+0.1f} count={count}", flush=True)
            for want in _chunk_plan(count, shard):
                tasks.append((cfg, split, want, wid, seed0 + 1009 * wid + (0 if split == "train" else 777777), str(out_dir), prof, float(snr)))
                wid += 1
    return tasks


def generate(cfg: Dict[str, Any]) -> None:
    _force_cpu_for_generation()
    _disable_tensorflow_gpus_if_imported()
    print("generation_cuda_visible:", os.environ.get("CUDA_VISIBLE_DEVICES"), flush=True)
    print("generation_nvidia_visible:", os.environ.get("NVIDIA_VISIBLE_DEVICES"), flush=True)

    from .channels import channel_diagnostics
    from .code import build_code, write_code_summary
    from .config import save_resolved_config

    out_dir = Path(cfg["project"]["output_dir"])
    (out_dir / "datasets" / "train").mkdir(parents=True, exist_ok=True)
    (out_dir / "datasets" / "val").mkdir(parents=True, exist_ok=True)
    code = build_code(cfg)
    write_code_summary(code, out_dir)
    save_resolved_config(cfg, out_dir)
    print("code_family:", code.family)
    print("transport_k:", code.transport_k)
    print("ldpc_k:", code.k)
    print("n_internal:", code.n)
    print("n_transmitted:", code.n_transmitted)
    print("profiles:", cfg.get("data", {}).get("profiles", ["AWGN"]))
    for line in channel_diagnostics(code, cfg, list(cfg.get("data", {}).get("profiles", ["AWGN"]))):
        print(line)

    dcfg = cfg.get("data", {})
    tasks = _make_generation_tasks(cfg, out_dir)

    num_workers = max(1, int(dcfg.get("num_workers", 1)))
    print(f"Parallel generation with {num_workers} workers")
    kept = {"train": 0, "val": 0}
    attempted = 0

    if num_workers == 1:
        for t in tasks:
            r = _worker_chunk(t)
            print("Completed worker chunk:", r, flush=True)
            kept[r["split"]] += int(r["kept"])
            attempted += int(r["attempted"])
    else:
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=num_workers, mp_context=ctx) as ex:
            futs = [ex.submit(_worker_chunk, t) for t in tasks]
            for fut in as_completed(futs):
                r = fut.result()
                print("Completed worker chunk:", r, flush=True)
                kept[r["split"]] += int(r["kept"])
                attempted += int(r["attempted"])

    print(f"Parallel generation complete: attempted={attempted} kept={kept}")
    (out_dir / "artifacts" / "generation_summary.json").write_text(
        json.dumps({"attempted": attempted, "kept": kept}, indent=2), encoding="utf-8"
    )
