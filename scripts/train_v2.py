"""
Phase 1 v2 trainer: corrected features, real augmentation, longer schedule,
validation-only model selection, resumable runs.

Examples
--------
Full benchmark (all models x 3 seeds, resumable - rerun the same command after
any interruption and finished runs are skipped):
    python scripts/train_v2.py

Subset / smoke test:
    python scripts/train_v2.py --models BiLSTM_Attention --seeds 42 --epochs 3 --experiment smoke

Ablation example (legacy features, no augmentation, old 40-epoch schedule):
    python scripts/train_v2.py --experiment ablation_A0 --features legacy374 --no-aug --no-gap-fill \
        --set training.epochs=40 training.weight_decay=0.0001 training.warmup_epochs=0

The test split is never touched here. Use scripts/evaluate_v2.py afterwards.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import torch.nn as nn
import yaml

from src import paths
from src.augmentation.torch_aug import AugConfig, LandmarkAugmentTorch
from src.data.features_v2 import fill_short_gaps, make_feature_builder
from src.data.splits import class_list, encode_labels, load_manifest, load_raw_frames, load_split
from src.models.sequence_models import build_model
from src.training.metrics import compute_classification_metrics
from src.training.trainer import seed_everything


# ---------------------------------------------------------------------------
def load_config(path: str, overrides: list[str]) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for ov in overrides or []:
        key, val = ov.split("=", 1)
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            node = node[p]
        node[parts[-1]] = yaml.safe_load(val)
    return cfg


def atomic_json(obj, path: Path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def lr_lambda_factory(epochs: int, warmup: int, min_ratio: float):
    def f(ep: int) -> float:
        if warmup > 0 and ep < warmup:
            return (ep + 1) / warmup
        prog = (ep - warmup) / max(1, epochs - warmup)
        return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * min(1.0, prog)))
    return f


@torch.no_grad()
def evaluate(model, fb, raw, y, idx, criterion, bs=256):
    model.eval()
    logits = []
    for i in range(0, len(idx), bs):
        logits.append(model(fb(raw[idx[i:i + bs]])))
    logits = torch.cat(logits)
    loss = criterion(logits, y[idx]).item()
    probs = torch.softmax(logits, 1)
    return loss, probs


# ---------------------------------------------------------------------------
def train_one(model_name: str, seed: int, cfg: dict, data: dict, out_dirs: dict, log) -> dict:
    dev = data["device"]
    tcfg, mcfg = cfg["training"], cfg["model"]
    seed_everything(seed)
    torch.backends.cudnn.benchmark = False

    fb = make_feature_builder(cfg["data"]["features"]).to(dev)
    fb.fit(data["raw"][data["idx"]["train"]])
    model = build_model(model_name, fb.output_dim, data["num_classes"],
                        hidden=mcfg["hidden"], dropout=mcfg["dropout"],
                        rnn_layers=mcfg["rnn_layers"],
                        **({} if model_name == "CNN" else {"conv_layers": mcfg["conv_layers"]})).to(dev)
    n_params = sum(p.numel() for p in model.parameters())

    aug = LandmarkAugmentTorch(AugConfig(**{k: v for k, v in cfg["augmentation"].items() if k != "enabled"})) \
        if cfg["augmentation"]["enabled"] else None
    criterion = nn.CrossEntropyLoss(label_smoothing=tcfg["label_smoothing"])
    opt = torch.optim.AdamW(model.parameters(), lr=tcfg["lr"], weight_decay=tcfg["weight_decay"])
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lr_lambda_factory(tcfg["epochs"], tcfg["warmup_epochs"], tcfg["min_lr"] / tcfg["lr"]))

    raw, y = data["raw"], data["y"]
    tr_idx = torch.as_tensor(data["idx"]["train"], device=dev)
    va_idx = torch.as_tensor(data["idx"]["val"], device=dev)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    selection = tcfg.get("selection", "f1")

    best = {"score": -float("inf"), "epoch": 0}
    best_state, wait, history = None, 0, []
    t0 = time.time()
    for ep in range(1, tcfg["epochs"] + 1):
        model.train()
        perm = tr_idx[torch.randperm(len(tr_idx), generator=gen).to(dev)]
        tot_loss, correct, seen = 0.0, 0, 0
        for i in range(0, len(perm), tcfg["batch_size"]):
            b = perm[i:i + tcfg["batch_size"]]
            if len(b) < 2:  # BatchNorm needs >1 sample
                continue
            xb = raw[b]
            if aug is not None:
                xb = aug(xb)
            logits = model(fb(xb))
            loss = criterion(logits, y[b])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if tcfg["grad_clip"] > 0:
                nn.utils.clip_grad_norm_(model.parameters(), tcfg["grad_clip"])
            opt.step()
            tot_loss += loss.item() * len(b)
            correct += (logits.argmax(1) == y[b]).sum().item()
            seen += len(b)
        sched.step()

        val_loss, val_probs = evaluate(model, fb, raw, y, va_idx, criterion)
        vm = compute_classification_metrics(y[va_idx].cpu().numpy(), val_probs.argmax(1).cpu().numpy())
        history.append({"epoch": ep, "lr": opt.param_groups[0]["lr"], "train_loss": tot_loss / seen,
                        "train_acc": correct / seen, "val_loss": val_loss,
                        "val_acc": vm["accuracy"], "val_f1_macro": vm["f1_macro"]})
        score = vm["f1_macro"] if selection == "f1" else -val_loss
        if score > best["score"]:
            best = {"score": score, "epoch": ep, "val_loss": val_loss, **{f"val_{k}": v for k, v in vm.items()}}
            best_state = copy.deepcopy(model.state_dict())
            wait = 0
        else:
            wait += 1
        if ep % 10 == 0 or ep == 1 or wait == 0 and ep > 5:
            log(f"  [{model_name} s{seed}] ep {ep:3d} | train {correct/seen*100:5.1f}% loss {tot_loss/seen:.3f} | "
                f"val acc {vm['accuracy']*100:5.1f}% f1 {vm['f1_macro']:.4f} loss {val_loss:.3f}{' *' if wait == 0 else ''}")
        if wait >= tcfg["patience"]:
            log(f"  [{model_name} s{seed}] early stop at epoch {ep} (best {best['epoch']})")
            break
    train_time = time.time() - t0

    ckpt = out_dirs["ckpt"] / f"{model_name}_s{seed}.pth"
    tmp = ckpt.with_suffix(".pth.tmp")
    torch.save({
        "format": "isl-v2",
        "model_name": model_name, "seed": seed,
        "model_kwargs": {"hidden": mcfg["hidden"], "dropout": mcfg["dropout"], "rnn_layers": mcfg["rnn_layers"],
                         **({} if model_name == "CNN" else {"conv_layers": mcfg["conv_layers"]})},
        "input_dim": fb.output_dim, "num_classes": data["num_classes"], "classes": data["classes"],
        "feature_set": cfg["data"]["features"], "fill_gaps": cfg["data"]["fill_gaps"],
        "max_gap": cfg["data"]["max_gap"], "sequence_length": int(raw.shape[1]),
        "feature_builder_state": fb.state_dict(), "model_state_dict": best_state,
        "best_epoch": best["epoch"], "config": cfg,
    }, tmp)
    os.replace(tmp, ckpt)

    record = {
        "model": model_name, "seed": seed, "experiment": cfg["experiment"],
        "params": n_params, "epochs_run": len(history), "best_epoch": best["epoch"],
        "train_time_sec": round(train_time, 1),
        "val_accuracy": best["val_accuracy"], "val_f1_macro": best["val_f1_macro"],
        "val_precision_macro": best["val_precision_macro"], "val_recall_macro": best["val_recall_macro"],
        "val_loss": best["val_loss"], "final_train_acc": history[-1]["train_acc"],
        "checkpoint": str(ckpt.relative_to(paths.PROJECT_ROOT)), "history": history,
    }
    atomic_json(record, out_dirs["runs"] / f"{model_name}_s{seed}.json")
    return record


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(paths.PROJECT_ROOT / "configs" / "phase1_v2.yaml"))
    ap.add_argument("--experiment")
    ap.add_argument("--models", nargs="+")
    ap.add_argument("--seeds", nargs="+", type=int)
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--features", choices=["v2", "v3", "legacy374"])
    ap.add_argument("--no-aug", action="store_true")
    ap.add_argument("--no-gap-fill", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--set", nargs="*", default=[], help="dotted overrides, e.g. training.lr=0.0005")
    ap.add_argument("--force", action="store_true", help="retrain even if a run record exists")
    a = ap.parse_args()

    cfg = load_config(a.config, a.set)
    if a.experiment: cfg["experiment"] = a.experiment
    if a.models: cfg["models"] = a.models
    if a.seeds: cfg["training"]["seeds"] = a.seeds
    if a.epochs: cfg["training"]["epochs"] = a.epochs
    if a.features: cfg["data"]["features"] = a.features
    if a.no_aug: cfg["augmentation"]["enabled"] = False
    if a.no_gap_fill: cfg["data"]["fill_gaps"] = False

    exp = cfg["experiment"]
    out_dirs = {"runs": paths.reports_dir("v2", exp, "runs"), "ckpt": paths.checkpoints_dir("v2", exp)}
    log_path = paths.reports_dir("v2", exp) / "train_log.txt"

    def log(msg: str):
        print(msg, flush=True)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(msg + "\n")

    with open(paths.reports_dir("v2", exp) / "config_used.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    dev = torch.device(a.device)
    manifest = load_manifest()
    classes = class_list(manifest)
    y_np = encode_labels(manifest, classes)
    idx = load_split(manifest, y_np)
    raw_np = load_raw_frames(cfg["data"]["features"])
    assert len(raw_np) == len(manifest), "landmark cache and manifest are not aligned"
    if cfg["data"]["fill_gaps"]:
        raw_np = fill_short_gaps(raw_np, cfg["data"]["max_gap"])

    # raw: (N, 48, 128) hands, or (N, 48, 194) hands + pose for v3
    data = {"device": dev, "raw": torch.from_numpy(raw_np).to(dev), "y": torch.from_numpy(y_np).to(dev),
            "idx": idx, "classes": classes, "num_classes": len(classes)}
    log(f"=== experiment {exp} | device {dev} | features {cfg['data']['features']} | "
        f"aug {cfg['augmentation']['enabled']} | gap-fill {cfg['data']['fill_gaps']} | "
        f"train {len(idx['train'])} val {len(idx['val'])} (test {len(idx['test'])} untouched)")

    for m in cfg["models"]:
        for s in cfg["training"]["seeds"]:
            rec_path = out_dirs["runs"] / f"{m}_s{s}.json"
            if rec_path.exists() and not a.force:
                log(f"skip {m} s{s} (already done)")
                continue
            log(f"--- train {m} seed {s}")
            r = train_one(m, s, cfg, data, out_dirs, log)
            log(f"--- done {m} s{s}: best ep {r['best_epoch']}/{r['epochs_run']} val acc "
                f"{r['val_accuracy']*100:.2f}% f1 {r['val_f1_macro']:.4f} ({r['train_time_sec']:.0f}s, {r['params']:,} params)")
            if dev.type == "cuda":
                torch.cuda.empty_cache()
    log("=== all requested runs complete")
    # Completion marker. Known issue on this Windows setup (PyTorch 2.14.1 + cuDNN 9.10): after
    # training LSTM-family models the process can crash while exiting (status 0xC0000409), even though
    # every output is already written. reproduce_all.py checks this marker to tell that case apart
    # from a real failure. See docs/PHASE1_AUDIT_AND_CORRECTIONS.md (Robust exits).
    atomic_json({"experiment": exp, "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
                 "runs": sorted(p.name for p in out_dirs["runs"].glob("*.json"))},
                paths.reports_dir("v2", exp) / "COMPLETE.json")


if __name__ == "__main__":
    main()
