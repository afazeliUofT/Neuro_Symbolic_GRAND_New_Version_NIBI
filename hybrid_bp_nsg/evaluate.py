from __future__ import annotations

import csv
import hashlib
import pickle
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from .bp import bp_decode
from .channels import channel_diagnostics, simulate_frame
from .code import LDPCCode, build_code, write_code_summary
from .config import save_resolved_config
from .features import (
    build_rescue_features,
    candidate_feature_vector,
    candidate_pool_from_feature_pack,
    greedy_syndrome_repair_candidates,
    syndrome_osd_candidates,
)
from .model import build_rescue_net


@dataclass
class DecodeResult:
    hard: np.ndarray
    success: bool
    queries: int
    elapsed_ms: float
    action: str
    rescue_used: bool = False
    rescue_success: bool = False
    crc_fail: bool = False
    crc_valid_candidates: int = 0
    parity_valid_candidates: int = 0
    main_success: bool = False
    micro_bp_used: bool = False


_PACK_CACHE: Dict[int, Tuple[int, np.ndarray]] = {}


def _snr_dir_name(snr: float) -> str:
    return f"snr_{float(snr):+0.1f}dB"


def _point_summary_path(out_dir: Path, profile: str, snr: float) -> Path:
    return out_dir / "evaluation" / f"profile_{profile}" / _snr_dir_name(float(snr)) / "summary.csv"


def _snrs_for_profile(ecfg: Dict[str, Any], profile: str) -> List[float]:
    grids = ecfg.get("profile_snr_db_grid", {}) or {}
    key = str(profile)
    key_u = key.upper().replace("-", "_")
    if isinstance(grids, dict) and (key in grids or key_u in grids):
        return [float(x) for x in grids.get(key, grids.get(key_u))]
    return [float(x) for x in ecfg.get("snr_db_grid", [0, 2, 4])]


def _summary_ok(path: Path, decoders: List[str], ecfg: Dict[str, Any]) -> bool:
    """Return True if a per-point final summary satisfies the configured stopping rule.

    v15.2 supports adaptive Monte Carlo: a point is complete when the configured
    stop decoder has reached target_frame_errors, or when max_samples_per_point
    has been simulated. This lets high-SNR points run much longer than the old
    fixed 4000-frame evaluation without falsely rerunning already-complete
    adaptive points.
    """
    if not path.exists() or path.stat().st_size == 0:
        return False
    try:
        rows = list(csv.DictReader(path.open(newline="")))
    except Exception:
        return False
    if not rows:
        return False
    by_dec = {str(r.get("decoder", "")): r for r in rows}
    for dec in decoders:
        if dec not in by_dec:
            return False
    try:
        max_samples = int(ecfg.get("max_samples_per_point", ecfg.get("samples_per_point", 4000)))
        target_errors = int(ecfg.get("target_frame_errors", 0))
        min_samples = int(ecfg.get("min_samples_per_point", 0))
        stop_decoder = str(ecfg.get("adaptive_stop_decoder", "hybrid_bp_nsg"))
        if stop_decoder not in by_dec:
            stop_decoder = decoders[0] if decoders else next(iter(by_dec))
        row = by_dec[stop_decoder]
        samples = int(float(row.get("samples", "0")))
        errors = int(float(row.get("frame_errors", "0")))
    except Exception:
        return False

    if samples >= max_samples:
        return True
    if target_errors > 0 and samples >= min_samples and errors >= target_errors:
        return True
    return False


def _read_summary(path: Path) -> List[Dict[str, Any]]:
    return [dict(r) for r in csv.DictReader(path.open(newline=""))]


def _rebuild_evaluation_summary(out_dir: Path, cfg: Dict[str, Any], decoders: List[str]) -> None:
    ecfg = cfg.get("eval", {})
    rows: List[Dict[str, Any]] = []
    fieldnames = None
    for profile in ecfg.get("profiles", ["AWGN"]):
        for snr in _snrs_for_profile(ecfg, str(profile)):
            p = _point_summary_path(out_dir, str(profile), float(snr))
            if not p.exists():
                continue
            point_rows = _read_summary(p)
            if point_rows and fieldnames is None:
                fieldnames = list(point_rows[0].keys())
            by_dec = {str(r.get("decoder", "")): r for r in point_rows}
            for dec in decoders:
                if dec in by_dec:
                    rows.append(by_dec[dec])
    eval_dir = out_dir / "evaluation"
    eval_dir.mkdir(parents=True, exist_ok=True)
    if rows and fieldnames:
        with (eval_dir / "evaluation_summary.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        print(f"Rebuilt evaluation_summary.csv with {len(rows)} rows", flush=True)


def _stable_point_seed(base_seed: int, profile: str, snr: float) -> int:
    msg = f"{base_seed}:{profile}:{float(snr):.3f}".encode("utf-8")
    h = hashlib.blake2b(msg, digest_size=4).digest()
    return int.from_bytes(h, "little")


def _init_eval_stats(decoders: List[str]) -> Dict[str, Dict[str, Any]]:
    return {
        d: {
            "samples": 0,
            "frame_errors": 0,
            "payload_frame_errors": 0,
            "ber_internal": 0.0,
            "payload_ber": 0.0,
            "queries": [],
            "lat": [],
            "rescue": 0,
            "micro": 0,
            "main_success": 0,
            "crc_fail": 0,
            "crc_valid": [],
            "parity_valid": [],
        }
        for d in decoders
    }


def _point_state_path(summary_path: Path) -> Path:
    return summary_path.parent / "state.pkl"


def _point_partial_path(summary_path: Path) -> Path:
    return summary_path.parent / "summary.partial.csv"


def _load_point_state(summary_path: Path, decoders: List[str]) -> Tuple[Dict[str, Dict[str, Any]], Any, int, str, str]:
    state_path = _point_state_path(summary_path)
    if not state_path.exists():
        return _init_eval_stats(decoders), None, 0, "", ""
    try:
        with state_path.open("rb") as f:
            state = pickle.load(f)
        stats = state.get("stats") or _init_eval_stats(decoders)
        for d in decoders:
            if d not in stats:
                stats[d] = _init_eval_stats([d])[d]
        return stats, state.get("rng_state"), int(state.get("samples_done", 0)), str(state.get("channel_type_seen", "")), str(state.get("equalizer_seen", ""))
    except Exception as exc:
        print(f"WARNING: failed to load partial state {state_path}: {exc}; restarting point", flush=True)
        return _init_eval_stats(decoders), None, 0, "", ""


def _save_point_state(summary_path: Path, stats: Dict[str, Dict[str, Any]], rng: np.random.Generator, samples_done: int, channel_type_seen: str, equalizer_seen: str) -> None:
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _point_state_path(summary_path).with_suffix(".tmp")
    with tmp.open("wb") as f:
        pickle.dump(
            {
                "stats": stats,
                "rng_state": rng.bit_generator.state,
                "samples_done": int(samples_done),
                "channel_type_seen": channel_type_seen,
                "equalizer_seen": equalizer_seen,
            },
            f,
            protocol=pickle.HIGHEST_PROTOCOL,
        )
    tmp.replace(_point_state_path(summary_path))


def _stopping_status(stats: Dict[str, Dict[str, Any]], decoders: List[str], ecfg: Dict[str, Any]) -> Tuple[bool, str, int, int]:
    max_samples = int(ecfg.get("max_samples_per_point", ecfg.get("samples_per_point", 4000)))
    target_errors = int(ecfg.get("target_frame_errors", 0))
    min_samples = int(ecfg.get("min_samples_per_point", 0))
    stop_decoder = str(ecfg.get("adaptive_stop_decoder", "hybrid_bp_nsg"))
    if stop_decoder not in stats:
        stop_decoder = decoders[0] if decoders else next(iter(stats))
    samples = int(stats[stop_decoder]["samples"])
    errors = int(stats[stop_decoder]["frame_errors"])
    if samples >= max_samples:
        return True, "max_samples", samples, errors
    if target_errors > 0 and samples >= min_samples and errors >= target_errors:
        return True, "target_frame_errors", samples, errors
    return False, "running", samples, errors


def _make_point_rows(
    stats: Dict[str, Dict[str, Any]],
    decoders: List[str],
    profile: str,
    snr: float,
    weights: Path,
    tf: Any,
    channel_type_seen: str,
    equalizer_seen: str,
    cfg: Dict[str, Any],
    stop_reason: str,
) -> List[Dict[str, Any]]:
    rows = []
    for d in decoders:
        st = stats[d]
        s = max(1, int(st["samples"]))
        rows.append({
            "profile": profile,
            "snr_db": float(snr),
            "decoder": d,
            "samples": s,
            "frame_errors": int(st["frame_errors"]),
            "payload_frame_errors": int(st["payload_frame_errors"]),
            "fer": float(st["frame_errors"]) / s,
            "bler": float(st["frame_errors"]) / s,
            "payload_fer": float(st["payload_frame_errors"]) / s,
            "ber_internal": float(st["ber_internal"]) / s,
            "payload_ber": float(st["payload_ber"]) / s,
            "avg_queries": float(np.mean(st["queries"])) if st["queries"] else 0.0,
            "p95_queries": float(np.percentile(st["queries"], 95)) if st["queries"] else 0.0,
            "rescue_rate": float(st["rescue"]) / s,
            "micro_bp_rate": float(st["micro"]) / s,
            "main_success_rate": float(st["main_success"]) / s,
            "avg_latency_ms": float(np.mean(st["lat"])) if st["lat"] else 0.0,
            "crc_fail_rate": float(st["crc_fail"]) / s,
            "framework": "tensorflow",
            "num_gpus": len(tf.config.list_physical_devices("GPU")),
            "weights_used": str(weights) if weights.exists() else "",
            "channel_type": channel_type_seen,
            "modulation": "QPSK",
            "perfect_csi": True,
            "equalizer": equalizer_seen,
            "avg_crc_valid_candidates": float(np.mean(st["crc_valid"])) if st["crc_valid"] else 0.0,
            "avg_parity_valid_candidates": float(np.mean(st["parity_valid"])) if st["parity_valid"] else 0.0,
            "pattern_test_engine": str(cfg.get("rescue", {}).get("pattern_test_engine", "packed")),
            "early_accept_crc_valid": bool(cfg.get("rescue", {}).get("early_accept_crc_valid", False)),
            "stop_reason": stop_reason,
            "adaptive_stop_decoder": str(cfg.get("eval", {}).get("adaptive_stop_decoder", "hybrid_bp_nsg")),
            "target_frame_errors": int(cfg.get("eval", {}).get("target_frame_errors", 0)),
            "max_samples_per_point": int(cfg.get("eval", {}).get("max_samples_per_point", cfg.get("eval", {}).get("samples_per_point", 0))),
        })
    return rows


def _write_rows_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def _syndrome_packer(code: LDPCCode) -> Tuple[int, np.ndarray]:
    key = id(code.h)
    cached = _PACK_CACHE.get(key)
    if cached is not None:
        return cached
    h = np.asarray(code.h, dtype=np.uint8)
    m, n = h.shape
    words = (m + 63) // 64
    col_words = np.zeros((n, words), dtype=np.uint64)
    one = np.uint64(1)
    for j in range(n):
        rows = np.flatnonzero(h[:, j])
        for r in rows:
            col_words[j, r // 64] |= (one << np.uint64(r % 64))
    cached = (words, col_words)
    _PACK_CACHE[key] = cached
    return cached


def _pack_syndrome(syn: np.ndarray, words: int) -> np.ndarray:
    out = np.zeros((words,), dtype=np.uint64)
    one = np.uint64(1)
    for r in np.flatnonzero(np.asarray(syn, dtype=np.uint8)):
        out[int(r) // 64] |= (one << np.uint64(int(r) % 64))
    return out


def _batch_valid_candidates(
    code: LDPCCode,
    base_hard: np.ndarray,
    masks: List[Tuple[np.ndarray, float, str]],
    parallel_bs: int,
    engine: str = "packed",
    early_accept_crc_valid: bool = False,
    require_crc: bool = True,
) -> Tuple[List[Tuple[np.ndarray, np.ndarray, float, str, bool]], int]:
    out: List[Tuple[np.ndarray, np.ndarray, float, str, bool]] = []
    seen: set[Tuple[int, ...]] = set()
    clean: List[Tuple[Tuple[int, ...], float, str]] = []
    for idx, score, src in masks:
        key = tuple(sorted(set(int(i) for i in np.asarray(idx).reshape(-1).tolist())))
        if key in seen:
            continue
        seen.add(key)
        clean.append((key, float(score), str(src)))

    base_syn = code.syndrome(base_hard).astype(np.uint8)
    queries = 0
    engine = str(engine or "packed").lower()

    if engine in {"packed", "bitpack", "bitpacked", "xor"}:
        words, col_words = _syndrome_packer(code)
        base_words = _pack_syndrome(base_syn, words)
        for key, score, src in clean:
            queries += 1
            if key:
                delta_words = np.bitwise_xor.reduce(col_words[np.asarray(key, dtype=np.int64)], axis=0)
            else:
                delta_words = np.zeros((words,), dtype=np.uint64)
            if not np.array_equal(delta_words, base_words):
                continue
            mask = np.zeros(code.n, dtype=np.uint8)
            if key:
                mask[list(key)] = 1
            cand = (base_hard ^ mask).astype(np.uint8)
            crc_ok = bool(code.crc_check_internal(cand))
            out.append((mask, cand, score, src, crc_ok))
            if early_accept_crc_valid and (crc_ok or not require_crc):
                return out, queries
        return out, queries

    # Dense fallback kept for debugging/verification.
    h_int = code.h.astype(np.int16, copy=False)
    for start in range(0, len(clean), max(1, int(parallel_bs))):
        chunk = clean[start:start + max(1, int(parallel_bs))]
        if not chunk:
            continue
        dense = np.zeros((len(chunk), code.n), dtype=np.uint8)
        for bi, (key, _score, _src) in enumerate(chunk):
            if key:
                dense[bi, list(key)] = 1
        delta = (h_int @ dense.T.astype(np.int16)) & 1
        valid = np.all(delta == base_syn[:, None], axis=0)
        cand_batch = (base_hard[None, :] ^ dense).astype(np.uint8)
        queries += len(chunk)
        for bi, ok in enumerate(valid.tolist()):
            if ok:
                key, score, src = chunk[bi]
                cand = cand_batch[bi]
                crc_ok = bool(code.crc_check_internal(cand))
                out.append((dense[bi].copy(), cand.copy(), score, src, crc_ok))
                if early_accept_crc_valid and (crc_ok or not require_crc):
                    return out, queries
    return out, queries


def _hybrid_decode(code: LDPCCode, cfg: Dict[str, Any], llr: np.ndarray, profile: str, snr_db: float, model=None, tf=None) -> DecodeResult:
    start = time.perf_counter()
    bcfg = cfg.get("bp", {})
    rcfg = cfg.get("rescue", {})
    mcfg = cfg.get("model", {})
    main = bp_decode(
        code,
        llr,
        iterations=int(bcfg.get("hybrid_main_iterations", 20)),
        nms_alpha=float(bcfg.get("nms_alpha", 0.8)),
        early_stop=bool(bcfg.get("early_stop", True)),
        collect_trace=True,
    )
    if main.success:
        return DecodeResult(hard=main.hard, success=True, queries=0, elapsed_ms=(time.perf_counter() - start) * 1e3, action="bp_success", main_success=True, crc_valid_candidates=1, parity_valid_candidates=1)

    fp = build_rescue_features(code, llr, main, snr_db, profile, num_segments=int(mcfg.get("num_segments", 8)), target_basis=str(rcfg.get("target_basis", "bp")))
    bit_cost = np.asarray(fp["bit_cost"], dtype=np.float32).copy()
    packet_emb = None
    candidate_net = None
    if model is not None and tf is not None:
        inp = {
            "var_features": tf.convert_to_tensor(fp["var_features"][None, ...], dtype=tf.float32),
            "check_features": tf.convert_to_tensor(fp["check_features"][None, ...], dtype=tf.float32),
            "global_features": tf.convert_to_tensor(fp["global_features"][None, ...], dtype=tf.float32),
            "candidate_features": tf.zeros([1, int(mcfg.get("rerank_list_size", 12)), 14], dtype=tf.float32),
        }
        out = model(inp, training=False)
        bit_p = tf.sigmoid(out["bit_logits"])[0].numpy().astype(np.float32)
        bit_cost = bit_cost - float(rcfg.get("bit_probability_scale", 1.25)) * (bit_p - np.mean(bit_p)).astype(np.float32)
        fp = dict(fp)
        fp["bit_cost"] = bit_cost
        fp["heuristic_order"] = np.argsort(bit_cost).astype(np.int16)
        packet_emb = out["packet_embedding"]
        candidate_net = model.reranker if bool(rcfg.get("rerank_use_net", True)) else None

    base_hard = np.asarray(fp["grand_base_hard"], dtype=np.uint8)
    masks: List[Tuple[np.ndarray, float, str]] = []
    masks.extend(candidate_pool_from_feature_pack(
        fp,
        max_weight=min(int(rcfg.get("direct_max_combo_weight", 4)), int(rcfg.get("max_expanded_weight", 32))),
        budget=int(rcfg.get("direct_budget", 2200)),
        pool_size=int(rcfg.get("top_k_bits", 128)),
        combo_pool_w_le3=int(rcfg.get("combo_pool_w_le3", 28)),
        combo_pool_w_gt3=int(rcfg.get("combo_pool_w_gt3", 18)),
    ))
    if bool(rcfg.get("enable_greedy_repair", True)):
        masks.extend(greedy_syndrome_repair_candidates(code, base_hard, bit_cost, max_steps=int(rcfg.get("greedy_repair_steps", 48)), max_candidates=int(rcfg.get("greedy_repair_candidates", 8))))
    if bool(rcfg.get("enable_osd_repair", True)):
        masks.extend(syndrome_osd_candidates(code, base_hard, bit_cost, support_sizes=rcfg.get("osd_support_sizes", [64, 96, 128, 160]), jitter_passes=int(rcfg.get("osd_jitter_passes", 2))))
    masks = sorted(masks, key=lambda x: float(x[1]))[: int(rcfg.get("expanded_budget", 3600))]

    require_crc = bool(rcfg.get("require_crc_for_accept", True)) and code.has_outer_crc
    valid, queries = _batch_valid_candidates(
        code,
        base_hard,
        masks,
        int(rcfg.get("parallel_test_batch_size", 256)),
        engine=str(rcfg.get("pattern_test_engine", "packed")),
        early_accept_crc_valid=bool(rcfg.get("early_accept_crc_valid", False)),
        require_crc=require_crc,
    )
    parity_valid = len(valid)
    crc_valid = [v for v in valid if v[4] or not code.has_outer_crc]
    candidate_set = crc_valid if (require_crc and crc_valid) else valid
    if not candidate_set:
        return DecodeResult(hard=main.hard, success=False, queries=queries, elapsed_ms=(time.perf_counter() - start) * 1e3, action="no_crc_valid_candidate" if require_crc else "rescue_fail", rescue_used=True, crc_fail=True, crc_valid_candidates=len(crc_valid), parity_valid_candidates=parity_valid)

    scores = np.array([-v[2] for v in candidate_set], dtype=np.float32)
    if len(candidate_set) > 1 and candidate_net is not None and packet_emb is not None and tf is not None:
        cand_feats = []
        for mask, cand, prior, _src, crc_ok in candidate_set:
            cand_feats.append(candidate_feature_vector(code, llr, base_hard, cand, mask, fp, prior, crc_ok))
        cand_feats_tf = tf.convert_to_tensor(np.stack(cand_feats, axis=0)[None, ...], dtype=tf.float32)
        net_scores = candidate_net(packet_emb, cand_feats_tf, training=False).numpy()[0]
        scores = net_scores + float(rcfg.get("rerank_prior_scale", 0.1)) * scores
    best_i = int(np.argmax(scores))
    best = candidate_set[best_i]
    hard = best[1]
    ok = bool(code.is_codeword(hard) and (code.crc_check_internal(hard) or not require_crc))
    return DecodeResult(hard=hard, success=ok, queries=queries, elapsed_ms=(time.perf_counter() - start) * 1e3, action=f"rescue_success_{best[3]}" if ok else "reject_crc_fail", rescue_used=True, rescue_success=ok, crc_fail=not ok, crc_valid_candidates=len(crc_valid), parity_valid_candidates=parity_valid)


def _bp_decoder_result(code: LDPCCode, llr: np.ndarray, iterations: int, cfg: Dict[str, Any]) -> DecodeResult:
    start = time.perf_counter()
    bp = bp_decode(code, llr, iterations=iterations, nms_alpha=float(cfg.get("bp", {}).get("nms_alpha", 0.8)), early_stop=bool(cfg.get("bp", {}).get("early_stop", True)), collect_trace=False)
    return DecodeResult(hard=bp.hard, success=bp.success, queries=0, elapsed_ms=(time.perf_counter() - start) * 1e3, action="bp_success" if bp.success else "bp_fail", main_success=bp.success, crc_fail=not bp.success)


def evaluate(cfg: Dict[str, Any]) -> None:
    import tensorflow as tf

    ecfg = cfg.get("eval", {})
    if bool(ecfg.get("require_gpu", False)) and not tf.config.list_physical_devices("GPU"):
        raise RuntimeError("eval.require_gpu=true but TensorFlow sees no GPU")
    try:
        tf.config.threading.set_intra_op_parallelism_threads(int(ecfg.get("cpu_threads", 0)) or 0)
        tf.config.threading.set_inter_op_parallelism_threads(max(1, min(8, int(ecfg.get("cpu_threads", 8)))))
    except Exception:
        pass
    out_dir = Path(cfg["project"]["output_dir"])
    code = build_code(cfg)
    write_code_summary(code, out_dir)
    save_resolved_config(cfg, out_dir)
    print("code_family:", code.family)
    print("transport_k:", code.transport_k)
    print("ldpc_k:", code.k)
    print("n_internal:", code.n)
    print("n_transmitted:", code.n_transmitted)
    print("profiles:", ecfg.get("profiles", ["AWGN"]))
    for line in channel_diagnostics(code, cfg, list(ecfg.get("profiles", ["AWGN"]))):
        print(line)

    model = build_rescue_net(code, cfg)
    dummy = {
        "var_features": tf.zeros([1, code.n, 16], dtype=tf.float32),
        "check_features": tf.zeros([1, code.m, 6], dtype=tf.float32),
        "global_features": tf.zeros([1, 9], dtype=tf.float32),
        "candidate_features": tf.zeros([1, int(cfg.get("model", {}).get("rerank_list_size", 12)), 14], dtype=tf.float32),
    }
    _ = model(dummy, training=False)
    weights = out_dir / "checkpoints" / "rescue_net_tf.best.weights.h5"
    if not weights.exists():
        weights = out_dir / "checkpoints" / "rescue_net_tf.weights.h5"
    if weights.exists():
        model.load_weights(str(weights))
        print(f"Loaded TensorFlow rescue network using weights={weights}")
    else:
        print("WARNING: no rescue weights found; evaluating untrained neural policy")

    decoders = list(ecfg.get("stop_decoders", ["hybrid_bp_nsg", "bp_nms_20", "bp_nms_50"]))
    base_seed = int(cfg.get("project", {}).get("seed", 31415)) + 999
    resume = bool(ecfg.get("resume", True))

    for profile in ecfg.get("profiles", ["AWGN"]):
        for snr in _snrs_for_profile(ecfg, str(profile)):
            summary_path = _point_summary_path(out_dir, str(profile), float(snr))
            max_samples = int(ecfg.get("max_samples_per_point", ecfg.get("samples_per_point", 4000)))
            target_errors = int(ecfg.get("target_frame_errors", 0))
            checkpoint_every = max(1, int(ecfg.get("checkpoint_every_samples", 500)))
            progress_every = max(1, int(ecfg.get("progress_every_samples", 1000)))

            if resume and _summary_ok(summary_path, decoders, ecfg):
                print(f"SKIP completed profile={profile} snr={snr} summary={summary_path}", flush=True)
                _rebuild_evaluation_summary(out_dir, cfg, decoders)
                continue

            rng = np.random.default_rng(_stable_point_seed(base_seed, str(profile), float(snr)))
            stats, rng_state, samples_done, channel_type_seen, equalizer_seen = _load_point_state(summary_path, decoders) if resume else (_init_eval_stats(decoders), None, 0, "", "")
            if rng_state is not None:
                rng.bit_generator.state = rng_state
                print(f"RESUME partial profile={profile} snr={snr} samples_done={samples_done} state={_point_state_path(summary_path)}", flush=True)
            if not channel_type_seen:
                channel_type_seen = "AWGN" if str(profile).upper() == "AWGN" else "SIONNA_CDL_C"
            if not equalizer_seen:
                equalizer_seen = "identity" if str(profile).upper() == "AWGN" else "one_tap_perfect_csi"

            done, reason, stop_samples, stop_errors = _stopping_status(stats, decoders, ecfg)
            if target_errors > 0:
                print(f"START profile={profile} snr={snr} adaptive_stop_decoder={ecfg.get('adaptive_stop_decoder', 'hybrid_bp_nsg')} target_frame_errors={target_errors} max_samples={max_samples} existing_samples={stop_samples} existing_errors={stop_errors}", flush=True)
            else:
                print(f"START profile={profile} snr={snr} fixed_samples={max_samples} existing_samples={stop_samples}", flush=True)

            while not done:
                frame = simulate_frame(code, float(snr), str(profile), rng, cfg)
                channel_type_seen = frame.channel_type
                equalizer_seen = frame.equalizer
                true = frame.codeword_internal
                results: Dict[str, DecodeResult] = {}
                if "bp_nms_20" in decoders:
                    results["bp_nms_20"] = _bp_decoder_result(code, frame.llr_internal, int(cfg.get("bp", {}).get("hybrid_main_iterations", 20)), cfg)
                if "bp_nms_50" in decoders:
                    results["bp_nms_50"] = _bp_decoder_result(code, frame.llr_internal, int(cfg.get("bp", {}).get("strong_iterations", 50)), cfg)
                if "hybrid_bp_nsg" in decoders:
                    results["hybrid_bp_nsg"] = _hybrid_decode(code, cfg, frame.llr_internal, str(profile), float(snr), model=model, tf=tf)
                for d, res in results.items():
                    st = stats[d]
                    st["samples"] += 1
                    err_bits = (res.hard.astype(np.uint8) ^ true.astype(np.uint8))
                    st["frame_errors"] += int(err_bits.any())
                    st["payload_frame_errors"] += int(err_bits[: code.transport_k].any())
                    st["ber_internal"] += float(err_bits.mean())
                    st["payload_ber"] += float(err_bits[: code.transport_k].mean())
                    st["queries"].append(float(res.queries))
                    st["lat"].append(float(res.elapsed_ms))
                    st["rescue"] += int(res.rescue_success)
                    st["micro"] += int(res.micro_bp_used)
                    st["main_success"] += int(res.main_success)
                    st["crc_fail"] += int(res.crc_fail)
                    st["crc_valid"].append(float(res.crc_valid_candidates))
                    st["parity_valid"].append(float(res.parity_valid_candidates))

                samples_done += 1
                done, reason, stop_samples, stop_errors = _stopping_status(stats, decoders, ecfg)

                if samples_done % progress_every == 0 or done:
                    print(
                        f"PROGRESS profile={profile} snr={snr} samples={stop_samples} "
                        f"stop_decoder_errors={stop_errors} reason={reason}",
                        flush=True,
                    )

                if samples_done % checkpoint_every == 0 or done:
                    _save_point_state(summary_path, stats, rng, samples_done, channel_type_seen, equalizer_seen)
                    partial_rows = _make_point_rows(stats, decoders, str(profile), float(snr), weights, tf, channel_type_seen, equalizer_seen, cfg, reason)
                    _write_rows_csv(_point_partial_path(summary_path), partial_rows)

            point_rows = _make_point_rows(stats, decoders, str(profile), float(snr), weights, tf, channel_type_seen, equalizer_seen, cfg, reason)
            _write_rows_csv(summary_path, point_rows)
            # The final summary is authoritative; remove partial state so future runs skip this point.
            for stale in (_point_state_path(summary_path), _point_partial_path(summary_path)):
                try:
                    if stale.exists():
                        stale.unlink()
                except Exception:
                    pass
            print(f"Completed profile={profile} snr={snr} samples={stop_samples} stop_decoder_errors={stop_errors} reason={reason} summary={summary_path}", flush=True)
            _rebuild_evaluation_summary(out_dir, cfg, decoders)

    _rebuild_evaluation_summary(out_dir, cfg, decoders)
