"""
Build the deployable live-recognition bundle (models/live_bundle/) from Phase 1 v2 checkpoints.

Everything is decided on TRAIN/VALIDATION data; the test split is only used to REPORT the
bundle's accuracy and calibration after the fact.

  members        validation-selected greedy ensemble from reports/v2/v2_main/test_metrics.json
                 (override with --members, e.g. --members CNN_s42 CNN_s123 CNN_s2026)
  temperature    fitted on validation logits (NLL minimisation, Guo et al. 2017)
  open-set gate  max-probability and energy thresholds that keep 95 % of validation samples
                 (Liu et al. 2020 energy score); tightened further by phase2_openset eval
  prototypes     per-class mean embedding over the training split
  exemplars      per class, the training clip closest to its prototype (text-to-sign playback)
  quality stats  hand-size percentiles over training frames (signer guidance)

    python scripts/export_live_bundle.py
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from src import paths
from src.data.features_v2 import fill_short_gaps
from src.data.splits import class_list, encode_labels, load_manifest, load_raw_frames, load_split
from src.realtime.bundle import combine_embeddings
from src.realtime.language import clean_label

OUT = paths.PROJECT_ROOT / "models" / "live_bundle"


def ece(probs: np.ndarray, y: np.ndarray, bins: int = 15) -> float:
    conf, pred = probs.max(1), probs.argmax(1)
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(e)


def fit_temperature(logits: torch.Tensor, y: torch.Tensor) -> float:
    t = torch.zeros(1, requires_grad=True)  # log-temperature
    opt = torch.optim.LBFGS([t], lr=0.1, max_iter=200)

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(logits / t.exp(), y)
        loss.backward()
        return loss
    opt.step(closure)
    return float(t.exp().detach())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--members", nargs="*")
    ap.add_argument("--experiment", default="v2_main")
    ap.add_argument("--out", default=None, help="bundle folder (default models/live_bundle)")
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    global OUT
    if a.out:
        OUT = Path(a.out) if Path(a.out).is_absolute() else paths.PROJECT_ROOT / a.out

    members = a.members or json.loads((paths.reports_dir("v2", a.experiment) / "test_metrics.json")
                                      .read_text())["greedy_ensemble"]["members"]
    print("members:", members)

    m = load_manifest()
    classes = class_list(m)
    y = encode_labels(m, classes)
    idx = load_split(m, y)
    first = torch.load(paths.PROJECT_ROOT / "checkpoints" / "v2" / a.experiment / f"{members[0]}.pth",
                       map_location="cpu", weights_only=False)
    feature_set = first["feature_set"]
    raw = fill_short_gaps(load_raw_frames(feature_set), 6)   # v3: (N, 48, 194) hands + pose
    xr = torch.from_numpy(raw).to(dev)

    from scripts.evaluate_v2 import load_ckpt_model
    OUT.mkdir(parents=True, exist_ok=True)  # files are replaced atomically below (safe while a server runs)

    def save_atomic(obj_writer, name):
        tmp = OUT / (name + ".tmp")
        obj_writer(tmp)
        os.replace(tmp, OUT / name)
    loaded, member_meta = [], []
    for name in members:
        ck_path = paths.PROJECT_ROOT / "checkpoints" / "v2" / a.experiment / f"{name}.pth"
        ck, fb, model = load_ckpt_model(ck_path, dev)
        assert ck["max_gap"] == 6 and ck["fill_gaps"], "bundle assumes the v2 gap-filling setting"
        assert ck["feature_set"] == feature_set, "all ensemble members must use the same feature set"
        payload = {k: ck[k] for k in ["model_name", "seed", "model_kwargs", "input_dim", "num_classes",
                                       "feature_set", "feature_builder_state", "model_state_dict"]}
        save_atomic(lambda p: torch.save(payload, p), f"{name}.pt")
        loaded.append((fb, model))
        member_meta.append({"name": name, "file": f"{name}.pt", "model_name": ck["model_name"], "seed": ck["seed"]})

    @torch.no_grad()
    def run(ids):
        lg, em = [], []
        for i in range(0, len(ids), 256):
            xb = xr[ids[i:i + 256]]
            ls, es = [], []
            for fb, model in loaded:
                f = fb(xb)
                ls.append(model(f)); es.append(model.embed(f))
            lg.append(torch.stack(ls).mean(0).cpu())
            em.append(combine_embeddings(es).cpu())
        return torch.cat(lg), torch.cat(em)

    lv, _ = run(idx["val"])
    lt, _ = run(idx["test"])
    ltr, etr = run(idx["train"])
    yv, yt = torch.from_numpy(y[idx["val"]]), y[idx["test"]]

    T = fit_temperature(lv, yv)
    pv = torch.softmax(lv / T, -1).numpy()
    ev = (-T * torch.logsumexp(lv / T, -1)).numpy()
    tau_p = float(np.percentile(pv.max(1), 5))
    tau_e = float(np.percentile(ev, 95))
    pt_raw, pt = torch.softmax(lt, -1).numpy(), torch.softmax(lt / T, -1).numpy()
    et = (-T * torch.logsumexp(lt / T, -1)).numpy()
    acc = float((pt.argmax(1) == yt).mean())
    # Gate choice is evidence-based: in the held-out-class experiment (phase2_fewshot_openset.py)
    # max softmax probability separated unseen signs better than energy (AUROC 0.92 vs 0.88).
    gate = "max_prob"
    fo = paths.PROJECT_ROOT / "reports" / "phase2" / f"fewshot_openset{'' if feature_set == 'v2' else '_' + feature_set}.json"
    if fo.exists():
        sm = json.loads(fo.read_text())["summary"]
        gate = "energy" if sm["openset_energy_auroc"]["mean"] > sm["openset_msp_temperature_auroc"]["mean"] else "max_prob"
    keep = (pt.max(1) >= tau_p) if gate == "max_prob" else (et <= tau_e)

    # prototypes + exemplars from TRAIN only
    ytr = y[idx["train"]]
    protos = np.zeros((len(classes), etr.shape[1]), np.float32)
    exemplars = np.zeros((len(classes), raw.shape[1], raw.shape[2]), np.float16)
    for c in range(len(classes)):
        mask = ytr == c
        e = etr[mask].numpy()
        p = e.mean(0); p /= np.linalg.norm(p) + 1e-9
        protos[c] = p
        best = np.flatnonzero(mask)[int(np.argmax(e @ p))]
        exemplars[c] = raw[idx["train"][best]].astype(np.float16)
    def npy_writer(arr):
        def write(p):
            with open(p, "wb") as f:  # np.save on a path would append ".npy" to the .tmp name
                np.save(f, arr)
        return write
    save_atomic(npy_writer(protos), "prototypes.npy")
    save_atomic(npy_writer(exemplars), "exemplars.npy")

    # hand-size statistics over training frames (signer guidance)
    tr = raw[idx["train"]]
    scales = []
    for h in range(2):
        pres = tr[..., 126 + h] > 0.5
        pts = tr[..., h * 63:(h + 1) * 63].reshape(*tr.shape[:2], 21, 3)
        s = np.linalg.norm(pts[..., 9, :2] - pts[..., 0, :2], axis=-1)
        scales.append(s[pres])
    scales = np.concatenate(scales)
    quality = {"scale_p05": float(np.percentile(scales, 5)), "scale_p95": float(np.percentile(scales, 95))}
    if feature_set == "v3":
        pose = tr[..., 128:194].reshape(*tr.shape[:2], 33, 2)
        ok = (pose[..., 11, 0] > 0) & (pose[..., 12, 0] > 0)
        sw = np.linalg.norm(pose[..., 11, :] - pose[..., 12, :], axis=-1)[ok]
        quality.update(body_p05=float(np.percentile(sw, 5)), body_p95=float(np.percentile(sw, 95)))

    cats = m.groupby("label")["category"].first()
    adjectives = sorted({clean_label(c) for c in classes if cats[c] in ("Adjectives", "Colours")})
    meta = {
        "format": "isl-live-bundle-v1",
        "source_experiment": a.experiment,
        "members": member_meta,
        "member_selection": "validation greedy forward selection (Phase 1)" if not a.members else "manual --members",
        "classes": classes,
        "display_names": [clean_label(c) for c in classes],
        "categories": [cats[c] for c in classes],
        "adjectives": adjectives,
        "sequence_length": int(raw.shape[1]),
        "max_gap": 6,
        "calibration": {"temperature": T, "fitted_on": "validation", "gate": gate,
                        "max_prob_threshold": tau_p, "energy_threshold": tau_e,
                        "threshold_rule": "keep 95% of validation samples"},
        "feature_set": feature_set,
        "quality": quality,
        "report": {"test_accuracy_logit_average": acc,
                   "test_ece_before": ece(pt_raw, yt), "test_ece_after": ece(pt, yt),
                   "val_ece_before": ece(torch.softmax(lv, -1).numpy(), yv.numpy()), "val_ece_after": ece(pv, yv.numpy()),
                   "test_coverage_at_gate": float(keep.mean()),
                   "test_accuracy_on_accepted": float((pt.argmax(1) == yt)[keep].mean())},
    }
    tag = "" if feature_set == "v2" else f"_{feature_set}"   # tuned settings are specific to the feature set
    for extra in ["fewshot", "stream"]:
        p = paths.PROJECT_ROOT / "reports" / "phase2" / f"bundle_{extra}{tag}.json"
        if p.exists():
            meta[extra] = json.loads(p.read_text())
    save_atomic(lambda p: p.write_text(json.dumps(meta, indent=2), encoding="utf-8"), "bundle.json")
    for stale in OUT.glob("*.pt"):  # members no longer in the bundle
        if stale.name not in {m["file"] for m in member_meta}:
            stale.unlink()
    print(json.dumps({"temperature": T, **meta["calibration"], **meta["report"]}, indent=2))
    print("bundle written to", OUT, f"({sum(f.stat().st_size for f in OUT.iterdir())/1e6:.1f} MB)")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
