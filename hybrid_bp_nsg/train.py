from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from .code import build_code, write_code_summary
from .config import save_resolved_config
from .model import build_rescue_net

LOSS_NAMES = [
    "bit", "segment", "weight", "standard_reachable", "expanded_reachable",
    "rescueable", "rerank", "rank",
]


def _load_split(out_dir: Path, split: str) -> Dict[str, np.ndarray]:
    files = sorted((out_dir / "datasets" / split).glob("*.npz"))
    if not files:
        raise RuntimeError(f"No dataset shards found for split={split} under {out_dir/'datasets'/split}")
    arrays: Dict[str, List[np.ndarray]] = {}
    for p in files:
        with np.load(p, allow_pickle=False) as z:
            for k in z.files:
                arrays.setdefault(k, []).append(z[k])
    return {k: np.concatenate(v, axis=0) for k, v in arrays.items()}


def _weighted_bce(tf, logits, labels, pos_weight: float, label_smoothing: float = 0.0):
    labels = tf.cast(labels, tf.float32)
    logits = tf.cast(logits, tf.float32)
    smooth = float(label_smoothing)
    if smooth > 0.0:
        # Symmetric smoothing keeps rare positive labels learnable while reducing over-confident logits.
        labels = labels * (1.0 - smooth) + 0.5 * smooth
    loss = tf.nn.weighted_cross_entropy_with_logits(labels=labels, logits=logits, pos_weight=float(pos_weight))
    return tf.reduce_mean(loss)


def _candidate_stats(tf, scores, labels, valid, label_smoothing: float = 0.0, temperature: float = 1.0):
    scores = tf.cast(scores, tf.float32) / max(float(temperature), 1e-3)
    labels = tf.cast(labels, tf.float32)
    valid = tf.cast(valid, tf.float32)
    masked_scores = scores + (1.0 - valid) * tf.constant(-1e9, tf.float32)
    pos = labels * valid
    any_pos = tf.reduce_sum(pos, axis=1) > 0
    pos_dist = pos / tf.maximum(tf.reduce_sum(pos, axis=1, keepdims=True), 1.0)
    if float(label_smoothing) > 0.0:
        valid_dist = valid / tf.maximum(tf.reduce_sum(valid, axis=1, keepdims=True), 1.0)
        pos_dist = (1.0 - float(label_smoothing)) * pos_dist + float(label_smoothing) * valid_dist
    ce = -tf.reduce_sum(pos_dist * tf.nn.log_softmax(masked_scores, axis=1), axis=1)
    ce = tf.where(any_pos, ce, tf.zeros_like(ce))
    loss = tf.reduce_sum(ce) / tf.maximum(tf.reduce_sum(tf.cast(any_pos, tf.float32)), 1.0)
    top = tf.argmax(masked_scores, axis=1, output_type=tf.int32)
    batch = tf.range(tf.shape(scores)[0], dtype=tf.int32)
    top_label = tf.gather_nd(labels, tf.stack([batch, top], axis=1))
    top_acc = tf.reduce_sum(tf.where(any_pos, top_label, tf.zeros_like(top_label))) / tf.maximum(tf.reduce_sum(tf.cast(any_pos, tf.float32)), 1.0)
    pos_rate = tf.reduce_mean(tf.cast(any_pos, tf.float32))
    return loss, top_acc, pos_rate


def _bit_topk_recall(tf, bit_logits, bit_labels, k: int):
    labels = tf.cast(bit_labels, tf.float32)
    logits = tf.cast(bit_logits, tf.float32)
    kk = tf.minimum(tf.shape(logits)[1], int(k))
    idx = tf.nn.top_k(logits, k=kk).indices
    hits = tf.gather(labels, idx, batch_dims=1)
    denom = tf.maximum(tf.reduce_sum(labels, axis=1), 1.0)
    return tf.reduce_mean(tf.reduce_sum(hits, axis=1) / denom)



def _bit_pairwise_rank_loss(tf, bit_logits, bit_labels, top_neg_k: int = 64, margin: float = 1.0):
    """Listwise/pairwise bit-ordering loss for GRAND pattern search.

    BCE alone can be well calibrated but still weak for query ordering. This
    loss directly encourages the mean positive-target logit to exceed the
    strongest negative logits. It is cheap and aligns the AI head with the
    GRAND objective: put true residual flip bits earlier in the search order.
    """
    logits = tf.cast(bit_logits, tf.float32)
    labels = tf.cast(bit_labels, tf.float32)
    pos_count = tf.reduce_sum(labels, axis=1, keepdims=True)
    has_pos = tf.squeeze(pos_count > 0.0, axis=1)
    pos_mean = tf.reduce_sum(logits * labels, axis=1, keepdims=True) / tf.maximum(pos_count, 1.0)
    neg_logits = logits + labels * tf.constant(-1e9, tf.float32)
    k = tf.minimum(tf.shape(logits)[1], int(top_neg_k))
    top_neg = tf.nn.top_k(neg_logits, k=k).values
    loss_per = tf.reduce_mean(tf.nn.relu(float(margin) + top_neg - pos_mean), axis=1)
    loss_per = tf.where(has_pos, loss_per, tf.zeros_like(loss_per))
    return tf.reduce_sum(loss_per) / tf.maximum(tf.reduce_sum(tf.cast(has_pos, tf.float32)), 1.0)


def _make_dataset(tf, arrs: Dict[str, np.ndarray], batch_size: int, shuffle: bool, seed: int):
    keys = [
        "var_features", "check_features", "global_features", "bit_labels", "segment_labels", "weight_label",
        "standard_reachable", "expanded_reachable", "rescueable", "candidate_features", "candidate_labels", "candidate_valid",
    ]
    data = {k: arrs[k] for k in keys}
    ds = tf.data.Dataset.from_tensor_slices(data)
    if shuffle:
        ds = ds.shuffle(min(len(arrs["weight_label"]), 20000), seed=seed, reshuffle_each_iteration=True)
    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return ds


def train(cfg: Dict[str, Any]) -> None:
    import tensorflow as tf

    tcfg = cfg.get("train", {})
    if bool(tcfg.get("require_gpu", False)) and not tf.config.list_physical_devices("GPU"):
        raise RuntimeError("train.require_gpu=true but TensorFlow sees no GPU")
    try:
        tf.config.threading.set_intra_op_parallelism_threads(int(tcfg.get("cpu_threads", 0)) or 0)
        tf.config.threading.set_inter_op_parallelism_threads(max(1, min(8, int(tcfg.get("cpu_threads", 8)))))
    except Exception:
        pass
    mp = tcfg.get("mixed_precision", False)
    if mp:
        policy = str(mp) if isinstance(mp, str) else "mixed_float16"
        if policy == "bfloat16":
            policy = "mixed_bfloat16"
        elif policy == "float16":
            policy = "mixed_float16"
        tf.keras.mixed_precision.set_global_policy(policy)
    print(f"TensorFlow version={tf.__version__} GPUs={tf.config.list_physical_devices('GPU')} mixed_policy={tf.keras.mixed_precision.global_policy()}")

    out_dir = Path(cfg["project"]["output_dir"])
    code = build_code(cfg)
    write_code_summary(code, out_dir)
    save_resolved_config(cfg, out_dir)
    train_arr = _load_split(out_dir, "train")
    val_arr = _load_split(out_dir, "val")
    batch_size = int(tcfg.get("batch_size", 96))
    seed = int(cfg.get("project", {}).get("seed", 31415))
    train_ds = _make_dataset(tf, train_arr, batch_size, True, seed)
    val_ds = _make_dataset(tf, val_arr, batch_size, False, seed)

    model = build_rescue_net(code, cfg)
    sample = next(iter(train_ds))
    _ = model(sample, training=False)

    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    weights_path = ckpt_dir / "rescue_net_tf.weights.h5"
    best_path = ckpt_dir / "rescue_net_tf.best.weights.h5"
    if bool(tcfg.get("resume", False)) and weights_path.exists():
        model.load_weights(str(weights_path))
        print(f"Resumed weights from {weights_path}")

    lr = float(tcfg.get("lr", 3e-4))
    opt = tf.keras.optimizers.AdamW(
        learning_rate=lr,
        weight_decay=float(tcfg.get("weight_decay", 3e-5)),
        clipnorm=float(tcfg.get("grad_clip", 1.0)),
    )
    lw = {k: float(v) for k, v in cfg["train"].get("loss_weights", {}).items()}
    bit_pos_w = float(tcfg.get("bit_pos_weight", 6.0))
    reach_pos_w = float(tcfg.get("reach_pos_weight", 3.0))
    bce_smooth = float(tcfg.get("label_smoothing", 0.02))
    cand_smooth = float(tcfg.get("candidate_label_smoothing", 0.04))
    cand_temp = float(tcfg.get("candidate_temperature", 1.25))

    def multitask_loss(batch, out):
        losses = {}
        losses["bit"] = _weighted_bce(tf, out["bit_logits"], batch["bit_labels"], bit_pos_w, bce_smooth)
        losses["segment"] = _weighted_bce(tf, out["segment_logits"], batch["segment_labels"], 3.0, bce_smooth)
        losses["weight"] = tf.reduce_mean(tf.keras.losses.sparse_categorical_crossentropy(batch["weight_label"], out["weight_logits"], from_logits=True))
        losses["standard_reachable"] = _weighted_bce(tf, out["standard_logits"], tf.reshape(batch["standard_reachable"], [-1]), reach_pos_w, bce_smooth)
        losses["expanded_reachable"] = _weighted_bce(tf, out["expanded_logits"], tf.reshape(batch["expanded_reachable"], [-1]), reach_pos_w, bce_smooth)
        losses["rescueable"] = _weighted_bce(tf, out["rescue_logits"], tf.reshape(batch["rescueable"], [-1]), reach_pos_w, bce_smooth)
        rerank_loss, cand_top1, cand_pos = _candidate_stats(tf, out["candidate_scores"], batch["candidate_labels"], batch["candidate_valid"], cand_smooth, cand_temp)
        losses["rerank"] = rerank_loss
        losses["rank"] = _bit_pairwise_rank_loss(tf, out["bit_logits"], batch["bit_labels"], top_neg_k=int(tcfg.get("rank_top_neg_k", 64)), margin=float(tcfg.get("rank_margin", 1.0)))
        total = tf.constant(0.0, dtype=tf.float32)
        for k, v in losses.items():
            total = total + float(lw.get(k, 0.0)) * tf.cast(v, tf.float32)
        return total, losses, cand_top1, cand_pos

    @tf.function(jit_compile=False)
    def train_step(batch):
        with tf.GradientTape() as tape:
            out = model(batch, training=True)
            loss, losses, cand_top1, cand_pos = multitask_loss(batch, out)
        grads = tape.gradient(loss, model.trainable_variables)
        opt.apply_gradients(zip(grads, model.trainable_variables))
        return (loss, cand_top1, cand_pos) + tuple(losses[k] for k in LOSS_NAMES)

    @tf.function(jit_compile=False)
    def val_step(batch):
        out = model(batch, training=False)
        loss, losses, cand_top1, cand_pos = multitask_loss(batch, out)
        weight_pred = tf.argmax(out["weight_logits"], axis=1, output_type=tf.int32)
        weight_acc = tf.reduce_mean(tf.cast(tf.equal(weight_pred, tf.cast(batch["weight_label"], tf.int32)), tf.float32))
        rescue_pred = tf.cast(tf.sigmoid(out["rescue_logits"]) > 0.5, tf.float32)
        rescue_acc = tf.reduce_mean(tf.cast(tf.equal(rescue_pred, tf.reshape(tf.cast(batch["rescueable"], tf.float32), [-1])), tf.float32))
        std_p = tf.sigmoid(out["standard_logits"])
        brier = tf.reduce_mean(tf.square(std_p - tf.reshape(tf.cast(batch["standard_reachable"], tf.float32), [-1])))
        r8 = _bit_topk_recall(tf, out["bit_logits"], batch["bit_labels"], 8)
        r16 = _bit_topk_recall(tf, out["bit_logits"], batch["bit_labels"], 16)
        r32 = _bit_topk_recall(tf, out["bit_logits"], batch["bit_labels"], 32)
        r64 = _bit_topk_recall(tf, out["bit_logits"], batch["bit_labels"], 64)
        r128 = _bit_topk_recall(tf, out["bit_logits"], batch["bit_labels"], 128)
        return (loss, weight_acc, rescue_acc, brier, cand_top1, cand_pos, r8, r16, r32, r64, r128) + tuple(losses[k] for k in LOSS_NAMES)

    hist_dir = out_dir / "training"
    hist_dir.mkdir(parents=True, exist_ok=True)
    hist_path = hist_dir / "training_history.csv"
    fieldnames = [
        "epoch", "train_loss", "val_loss", "val_weight_acc", "val_rescue_acc", "val_std_brier",
        "val_candidate_top1_acc", "val_candidate_positive_rate", "val_bit_recall_top8", "val_bit_recall_top16", "val_bit_recall_top32", "val_bit_recall_top64", "val_bit_recall_top128",
    ]
    fieldnames += [f"train_{k}_loss" for k in LOSS_NAMES]
    fieldnames += [f"val_{k}_loss" for k in LOSS_NAMES]
    fieldnames += ["lr", "train_samples_seen", "val_samples_seen", "framework", "num_gpus"]

    best_val = float("inf")
    best_epoch = 0
    no_improve = 0
    epochs = int(tcfg.get("epochs", 24))
    patience = int(tcfg.get("early_stopping_patience", 6))
    min_delta = float(tcfg.get("early_stopping_min_delta", 0.002))
    min_lr_factor = float(tcfg.get("min_lr_factor", 0.10))

    with hist_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        stopped_epoch = epochs
        for epoch in range(1, epochs + 1):
            warmup_epochs = int(tcfg.get("warmup_epochs", 0))
            if warmup_epochs > 0 and epoch <= warmup_epochs:
                lr_now = lr * float(epoch) / float(max(1, warmup_epochs))
            else:
                progress_epoch = epoch - warmup_epochs
                progress_total = max(1, epochs - warmup_epochs)
                lr_now = lr * (min_lr_factor + (1.0 - min_lr_factor) * 0.5 * (1 + np.cos(np.pi * max(0, progress_epoch - 1) / progress_total)))
            opt.learning_rate.assign(float(lr_now))
            train_vals = {"loss": []}
            for k in LOSS_NAMES:
                train_vals[k] = []
            for batch in train_ds:
                outs = train_step(batch)
                train_vals["loss"].append(float(outs[0].numpy()))
                for i, k in enumerate(LOSS_NAMES):
                    train_vals[k].append(float(outs[3 + i].numpy()))

            # Use metric-specific keys that cannot collide with LOSS_NAMES.
            # v15.2 accidentally reused the key "weight" for both weight accuracy
            # and the weight-class loss, which made val_weight_acc impossible (>1).
            val_vals = {
                "loss": [], "weight_acc": [], "rescue_acc": [], "std_brier": [],
                "cand_top1": [], "cand_pos": [], "r8": [], "r16": [], "r32": [], "r64": [], "r128": [],
            }
            for k in LOSS_NAMES:
                val_vals[f"loss_{k}"] = []
            for batch in val_ds:
                outs = val_step(batch)
                val_vals["loss"].append(float(outs[0].numpy()))
                val_vals["weight_acc"].append(float(outs[1].numpy()))
                val_vals["rescue_acc"].append(float(outs[2].numpy()))
                val_vals["std_brier"].append(float(outs[3].numpy()))
                val_vals["cand_top1"].append(float(outs[4].numpy()))
                val_vals["cand_pos"].append(float(outs[5].numpy()))
                val_vals["r8"].append(float(outs[6].numpy()))
                val_vals["r16"].append(float(outs[7].numpy()))
                val_vals["r32"].append(float(outs[8].numpy()))
                val_vals["r64"].append(float(outs[9].numpy()))
                val_vals["r128"].append(float(outs[10].numpy()))
                for i, k in enumerate(LOSS_NAMES):
                    val_vals[f"loss_{k}"].append(float(outs[11 + i].numpy()))

            rec = {
                "epoch": epoch,
                "train_loss": float(np.mean(train_vals["loss"])),
                "val_loss": float(np.mean(val_vals["loss"])),
                "val_weight_acc": float(np.mean(val_vals["weight_acc"])),
                "val_rescue_acc": float(np.mean(val_vals["rescue_acc"])),
                "val_std_brier": float(np.mean(val_vals["std_brier"])),
                "val_candidate_top1_acc": float(np.mean(val_vals["cand_top1"])),
                "val_candidate_positive_rate": float(np.mean(val_vals["cand_pos"])),
                "val_bit_recall_top8": float(np.mean(val_vals["r8"])),
                "val_bit_recall_top16": float(np.mean(val_vals["r16"])),
                "val_bit_recall_top32": float(np.mean(val_vals["r32"])),
                "val_bit_recall_top64": float(np.mean(val_vals["r64"])),
                "val_bit_recall_top128": float(np.mean(val_vals["r128"])),
                "lr": float(lr_now),
                "train_samples_seen": int(train_arr["weight_label"].shape[0]),
                "val_samples_seen": int(val_arr["weight_label"].shape[0]),
                "framework": "tensorflow",
                "num_gpus": len(tf.config.list_physical_devices("GPU")),
            }
            for k in LOSS_NAMES:
                rec[f"train_{k}_loss"] = float(np.mean(train_vals[k]))
                rec[f"val_{k}_loss"] = float(np.mean(val_vals[f"loss_{k}"]))
            writer.writerow(rec)
            f.flush()
            print(
                f"Epoch {epoch} | train_loss={rec['train_loss']:.4f} val_loss={rec['val_loss']:.4f} "
                f"cand_top1={rec['val_candidate_top1_acc']:.4f} rescue_acc={rec['val_rescue_acc']:.4f} "
                f"bitR64={rec['val_bit_recall_top64']:.4f} gpu={rec['num_gpus']}",
                flush=True,
            )
            model.save_weights(str(weights_path))
            if rec["val_loss"] < best_val - min_delta:
                best_val = rec["val_loss"]
                best_epoch = epoch
                no_improve = 0
                model.save_weights(str(best_path))
                print(f"New best checkpoint at epoch {epoch} val_loss={best_val:.6f}", flush=True)
            else:
                no_improve += 1
                if patience > 0 and no_improve >= patience:
                    stopped_epoch = epoch
                    print(f"Early stopping at epoch {epoch}; best_epoch={best_epoch} best_val_loss={best_val:.6f}", flush=True)
                    break

    summary = {
        "epochs_requested": epochs,
        "stopped_epoch": stopped_epoch,
        "framework": "tensorflow",
        "checkpoint": str(weights_path),
        "best_checkpoint": str(best_path),
        "best_val_loss": float(best_val),
        "best_epoch": int(best_epoch),
        "num_gpus": len(tf.config.list_physical_devices("GPU")),
        "notes": "v15.4 adds direct bit-ordering rank loss, top-8/top-16 recall diagnostics, warmup+cosine LR, CDL-C spread resource mapping, and channel-probe slurms.",
    }
    (hist_dir / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
