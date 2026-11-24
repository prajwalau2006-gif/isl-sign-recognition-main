"""
Phase 2 novelty evaluation on INCLUDE with a held-out-class protocol.

For each class split (3 seeds): 50 of the 262 classes are held out as NOVEL; a CNN (the best
single Phase 1 architecture, same v2 features/augmentation/schedule) is trained on the 212
BASE classes only (base train split; early stopping on base validation).

  N1 open-set rejection   Can the model say "I don't know" to signs it never saw?
                          ID = base test videos, OOD = novel test videos.
                          Scores: max softmax prob (MSP), temperature-scaled MSP, energy.
                          Metrics: AUROC, FPR at 95 % TPR, and rejection at the
                          validation-chosen threshold (keeps 95 % of base validation).
  N2 few-shot enrolment   Can a user teach a new sign with k examples, without retraining?
                          Support: k in {1, 3, 5} videos per novel class from the novel classes'
                          train/val videos; queries: novel TEST videos. 50-way prototype accuracy,
                          5 random support draws per k.
  N2 generalised          Base and novel signs mixed: the PrototypeMemory decision rule
                          (custom prototype overrides the model if similarity >= t and beats the
                          predicted base class prototype by margin m). t and m are chosen on a
                          TUNING set (base validation + novel non-support train videos), then
                          reported on base test + novel test.

Outputs: reports/phase2/fewshot_openset.json (+ per-split detail), and the tuned t/m in
reports/phase2/fewshot_tuning_include.json. Runs in the training environment (GPU).

    python scripts/phase2_fewshot_openset.py
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from src import paths
from src.data.features_v2 import fill_short_gaps
from src.data.splits import class_list, encode_labels, load_manifest, load_raw_frames, load_split
from scripts.train_v2 import load_config, train_one
from scripts.evaluate_v2 import load_ckpt_model


def fpr_at_95tpr(id_scores, ood_scores):
    """Scores: higher = more in-distribution."""
    thr = np.percentile(id_scores, 5)
    return float((ood_scores >= thr).mean())


def fit_temperature(logits, y):
    t = torch.zeros(1, requires_grad=True)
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
    ap.add_argument("--splits", type=int, default=3)
    ap.add_argument("--novel", type=int, default=50)
    ap.add_argument("--model", default="CNN")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--features", choices=["v2", "v3"], default="v2")
    a = ap.parse_args()
    tag = "" if a.features == "v2" else f"_{a.features}"
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    m = load_manifest()
    classes = class_list(m)
    y_all = encode_labels(m, classes)
    idx = load_split(m, y_all)
    raw_np = fill_short_gaps(load_raw_frames(a.features), 6)
    raw = torch.from_numpy(raw_np).to(dev)
    out_root = paths.reports_dir("phase2")
    results = []

    for split_seed in range(a.splits):
        rng = np.random.default_rng(1000 + split_seed)
        novel = np.sort(rng.choice(len(classes), a.novel, replace=False))
        base = np.setdiff1d(np.arange(len(classes)), novel)
        remap = -np.ones(len(classes), np.int64)
        remap[base] = np.arange(len(base))
        y_base = torch.from_numpy(remap[y_all]).to(dev)

        def sel(split, cls):
            ids = idx[split]
            return ids[np.isin(y_all[ids], cls)]

        exp = f"fewshot{tag}_split{split_seed}"
        cfg = load_config(str(paths.PROJECT_ROOT / "configs" / "phase1_v2.yaml"), [])
        cfg["experiment"] = exp
        cfg["data"]["features"] = a.features
        if a.epochs:
            cfg["training"]["epochs"] = a.epochs
        out_dirs = {"runs": paths.reports_dir("phase2", exp, "runs"), "ckpt": paths.checkpoints_dir("phase2", exp)}
        ck_path = out_dirs["ckpt"] / f"{a.model}_s42.pth"
        if not ck_path.exists():
            data = {"device": dev, "raw": raw, "y": y_base,
                    "idx": {"train": sel("train", base), "val": sel("val", base)},
                    "classes": [classes[c] for c in base], "num_classes": len(base)}
            print(f"== split {split_seed}: training {a.model} on {len(base)} base classes", flush=True)
            train_one(a.model, 42, cfg, data, out_dirs, lambda s: print(s, flush=True))
        ck, fb, model = load_ckpt_model(ck_path, dev)

        @torch.no_grad()
        def run(ids):
            lg, em = [], []
            for i in range(0, len(ids), 256):
                f = fb(raw[ids[i:i + 256]])
                lg.append(model(f).cpu()); em.append(model.embed(f).cpu())
            return torch.cat(lg), torch.cat(em).numpy()

        # ---------------- N1 open-set
        lv, _ = run(sel("val", base))
        T = fit_temperature(lv, torch.from_numpy(remap[y_all[sel("val", base)]]))
        lt_id, _ = run(sel("test", base))
        lt_ood, _ = run(sel("test", novel))
        scores = {}
        for name, fn in {"msp": lambda l: torch.softmax(l, -1).max(-1).values,
                         "msp_temperature": lambda l: torch.softmax(l / T, -1).max(-1).values,
                         "energy": lambda l: T * torch.logsumexp(l / T, -1)}.items():  # = -energy
            s_val, s_id, s_ood = fn(lv).numpy(), fn(lt_id).numpy(), fn(lt_ood).numpy()
            thr = np.percentile(s_val, 5)
            yy = np.r_[np.ones(len(s_id)), np.zeros(len(s_ood))]
            scores[name] = {"auroc": float(roc_auc_score(yy, np.r_[s_id, s_ood])),
                            "fpr_at_95tpr": fpr_at_95tpr(s_id, s_ood),
                            "ood_rejected_at_val_threshold": float((s_ood < thr).mean()),
                            "id_accepted_at_val_threshold": float((s_id >= thr).mean())}
        base_test_acc = float((lt_id.argmax(-1).numpy() == remap[y_all[sel("test", base)]]).mean())

        # ---------------- N2 few-shot (novel only)
        pool = np.r_[sel("train", novel), sel("val", novel)]
        q_ids = sel("test", novel)
        _, e_pool = run(pool)
        _, e_q = run(q_ids)
        y_pool, y_q = y_all[pool], y_all[q_ids]
        fewshot = {}
        draw_rng = np.random.default_rng(7 + split_seed)
        for k in (1, 3, 5):
            accs = []
            for _ in range(5):
                support = np.concatenate([draw_rng.choice(np.flatnonzero(y_pool == c), min(k, (y_pool == c).sum()), replace=False)
                                          for c in novel])
                P = np.stack([e_pool[support][y_pool[support] == c].mean(0) for c in novel])
                P /= np.linalg.norm(P, axis=1, keepdims=True)
                pred = novel[np.argmax(e_q @ P.T, 1)]
                accs.append(float((pred == y_q).mean()))
            fewshot[f"{k}_shot"] = {"mean": float(np.mean(accs)), "std": float(np.std(accs))}

        # ---------------- N2 generalised (base + novel), k = 3, rule tuned on a tuning set
        k = 3
        support = np.concatenate([draw_rng.choice(np.flatnonzero(y_pool == c), min(k, (y_pool == c).sum()), replace=False)
                                  for c in novel])
        nonsupport = np.setdiff1d(np.arange(len(pool)), support)
        P_nov = np.stack([e_pool[support][y_pool[support] == c].mean(0) for c in novel])
        P_nov /= np.linalg.norm(P_nov, axis=1, keepdims=True)
        _, e_btr = run(sel("train", base))
        y_btr = remap[y_all[sel("train", base)]]
        P_base = np.stack([e_btr[y_btr == j].mean(0) for j in range(len(base))])
        P_base /= np.linalg.norm(P_base, axis=1, keepdims=True)

        def decide(logits, emb, t, mg):
            pred_base = base[logits.argmax(-1).numpy()]
            s_nov = emb @ P_nov.T
            j = s_nov.argmax(1)
            s_b = (emb * P_base[remap[pred_base]]).sum(1)
            use = (s_nov[np.arange(len(j)), j] >= t) & (s_nov[np.arange(len(j)), j] > s_b + mg)
            return np.where(use, novel[j], pred_base)

        lv_b, ev_b = run(sel("val", base))
        tune_ids_nov = pool[nonsupport]
        lt_n, et_n = run(tune_ids_nov)
        best = None
        for t in np.arange(0.3, 0.96, 0.05):
            for mg in (-0.1, -0.05, 0.0, 0.05, 0.1):
                acc_b = (decide(lv_b, ev_b, t, mg) == y_all[sel("val", base)]).mean()
                acc_n = (decide(lt_n, et_n, t, mg) == y_all[tune_ids_nov]).mean()
                h = 2 * acc_b * acc_n / (acc_b + acc_n + 1e-9)
                if best is None or h > best[0]:
                    best = (h, float(t), float(mg))
        _, t_best, m_best = best
        lt_b, et_b = run(sel("test", base))
        lq, eq = run(q_ids)
        acc_b = float((decide(lt_b, et_b, t_best, m_best) == y_all[sel("test", base)]).mean())
        acc_n = float((decide(lq, eq, t_best, m_best) == y_q).mean())
        generalised = {"k": k, "sim_threshold": t_best, "margin": m_best,
                       "base_test_acc_before_enrolment": base_test_acc,
                       "base_test_acc_after": acc_b, "novel_test_acc": acc_n,
                       "harmonic_mean": 2 * acc_b * acc_n / (acc_b + acc_n + 1e-9)}

        r = {"split_seed": split_seed, "novel_classes": [classes[c] for c in novel], "temperature": T,
             "base_test_accuracy": base_test_acc, "open_set": scores, "fewshot_50way": fewshot,
             "generalised": generalised}
        results.append(r)
        print(json.dumps({k2: v for k2, v in r.items() if k2 != "novel_classes"}, indent=2), flush=True)

    def agg(path):
        vals = [eval_path(r, path) for r in results]
        return {"mean": float(np.mean(vals)), "std": float(np.std(vals))}

    def eval_path(r, path):
        cur = r
        for p in path.split("."):
            cur = cur[p]
        return cur

    summary = {"protocol": f"{a.splits} class splits x {a.novel} held-out classes; model {a.model} trained on base classes",
               "feature_set": a.features,
               "base_test_accuracy": agg("base_test_accuracy")}
    for s in ("msp", "msp_temperature", "energy"):
        for k2 in ("auroc", "fpr_at_95tpr", "ood_rejected_at_val_threshold", "id_accepted_at_val_threshold"):
            summary[f"openset_{s}_{k2}"] = agg(f"open_set.{s}.{k2}")
    for k in (1, 3, 5):
        summary[f"fewshot_{k}shot_50way"] = agg(f"fewshot_50way.{k}_shot.mean")
    for k2 in ("base_test_acc_after", "novel_test_acc", "harmonic_mean", "sim_threshold", "margin"):
        summary[f"generalised_{k2}"] = agg(f"generalised.{k2}")
    (out_root / f"fewshot_openset{tag}.json").write_text(json.dumps({"summary": summary, "splits": results}, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
