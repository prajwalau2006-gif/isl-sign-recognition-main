"""
New-signer evaluation on openly licensed web videos (CC BY 4.0, see data/manifests/test_clips_manifest.json).

Emergency-words dataset (26 signers x 2 takes, 8 words; landmarks via extract_stream_landmarks.py):
  A. Known words from NEW signers: "doctor" and "hot" are in the 262-sign vocabulary.
     -> top-1 / top-5 accuracy (262-way), coverage and accuracy after the deployed gate.
  B. Unknown words from NEW signers: accident, call, help, lose, pain, thief are NOT in the vocabulary.
     -> how often the deployed gate says "not sure" (correct behaviour), and AUROC of the
        calibrated max-probability between known-vocabulary clips (INCLUDE test clips + doctor/hot)
        and these unknown-word clips.
  C. Cross-signer few-shot enrolment of the 6 unknown words with the deployed bundle:
     enrol with clips from k signers (k = 1, 3, 5), test on clips of the held-out signers.
     Signers are split into a TUNING group (chooses the custom-sign threshold / margin used by
     the live Teach feature) and a TEST group (reports results). 6-way accuracy, and the full
     generalised system (262 base signs + 6 custom) on held-out signers.

ISLVT sentences (a different, professional signer; continuous signing):
  D. Recall / precision of in-vocabulary words in each sentence with the deployed sliding decoder
     and segmenter. The sentence glosses come from the dataset's filenames.

Writes reports/phase2/newsigner_eval.json and reports/phase2/bundle_fewshot.json.

    python scripts/phase2_newsigner_eval.py
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from sklearn.metrics import roc_auc_score

from src import paths
from src.realtime.bundle import ModelBundle
from src.realtime.language import clean_label
from src.realtime.session import Recognizer
from src.realtime.stream import SegmenterConfig, SignSegmenter, SlidingConfig, SlidingDecoder

KNOWN = {"doctor", "hot"}
UNKNOWN = ["accident", "call", "help", "lose", "pain", "thief"]


POSE = False  # set in main(): v3 bundles read the *_pose_fullrate.npz variants (hands + body)


def load(name):
    p = paths.data_dir() / "streams" / f"{name}{'_pose' if POSE else ''}_fullrate.npz"
    if not p.exists():  # e.g. hand-cropped clips without a visible body: hands only, the bundle pads the pose
        p = paths.data_dir() / "streams" / f"{name}_fullrate.npz"
    z = np.load(p)
    meta = json.loads(str(z["meta"]))
    return np.split(z["landmarks"], np.cumsum(z["lengths"])[:-1]), meta


def main():
    global POSE
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default="models/live_bundle")
    a = ap.parse_args()
    bundle = ModelBundle(paths.PROJECT_ROOT / a.bundle)
    rec = Recognizer(bundle)
    POSE = bundle.feature_set == "v3"
    tag = "_v3" if POSE else ""
    disp = {d: i for i, d in enumerate(bundle.display)}
    out = {"sources": json.loads((paths.data_dir() / "manifests" / "test_clips_manifest.json").read_text())["sources"]}

    # ------------------------------------------------------------------ emergency clips
    seqs, meta = load("emergency")
    word = np.array([m["video_path"].split("_")[0] for m in meta])
    signer = np.array([int(re.search(r"_(\d{3})_\d{2}\.", m["video_path"]).group(1)) for m in meta])
    preds = bundle.predict_segments(seqs)
    emb = np.stack([p.embedding for p in preds])
    maxp = np.array([p.max_prob for p in preds])
    top1 = np.array([p.top[0][0] for p in preds])
    top5 = [[c for c, _ in p.top] for p in preds]
    acc_gate = np.array([rec.accept(p) for p in preds])

    known_mask = np.isin(word, list(KNOWN))
    y_known = np.array([disp[w] for w in word[known_mask]])
    A = {}
    for w in sorted(KNOWN):
        m = word == w
        yk = disp[w]
        A[w] = {"clips": int(m.sum()), "top1": float((top1[m] == yk).mean()),
                "top5": float(np.mean([yk in t for t, mm in zip(top5, m) if mm])),
                "coverage": float(acc_gate[m].mean()),
                "accuracy_on_accepted": float((top1[m] == yk)[acc_gate[m]].mean()) if acc_gate[m].any() else None,
                "most_common_wrong": [bundle.display[c] for c in np.bincount(top1[m][top1[m] != yk], minlength=len(bundle.classes)).argsort()[::-1][:3]]}
    A["all_known"] = {"clips": int(known_mask.sum()), "top1": float((top1[known_mask] == y_known).mean()),
                      "top5": float(np.mean([y in t for y, t in zip(y_known, [top5[i] for i in np.flatnonzero(known_mask)])])),
                      "coverage": float(acc_gate[known_mask].mean())}
    out["A_known_words_new_signers"] = A
    raw_file = paths.data_dir() / "streams" / f"emergency_raw{'_pose' if POSE else ''}_fullrate.npz"
    if raw_file.exists():
        rseqs, rmeta = load("emergency_raw")
        rword = np.array([Path(m["video_path"]).name.split("_")[0] for m in rmeta])
        rpred = bundle.predict_segments(rseqs)
        A_raw = {}
        for w in sorted(KNOWN):
            mm = rword == w
            yk = disp[w]
            t1 = np.array([p.top[0][0] for p in rpred])[mm]
            A_raw[w] = {"clips": int(mm.sum()), "top1": float((t1 == yk).mean()),
                        "top5": float(np.mean([yk in [c for c, _ in p.top] for p, k in zip(rpred, mm) if k])),
                        "coverage": float(np.mean([rec.accept(p) for p, k in zip(rpred, mm) if k]))}
        allm = np.isin(rword, list(KNOWN))
        A_raw["all_known"] = {"clips": int(allm.sum()),
                              "top1": float(np.mean([p.top[0][0] == disp[w] for p, w in zip(rpred, rword) if w in KNOWN])),
                              "top5": float(np.mean([disp[w] in [c for c, _ in p.top] for p, w in zip(rpred, rword) if w in KNOWN]))}
        out["A2_known_words_new_signers_uncropped"] = A_raw

    unk_mask = np.isin(word, UNKNOWN)
    te_seqs, te_meta = load("include_test_s240")
    te_pred = bundle.predict_segments(te_seqs)
    te_maxp = np.array([p.max_prob for p in te_pred])
    id_scores = np.r_[te_maxp, maxp[known_mask]]
    ood_scores = maxp[unk_mask]
    yy = np.r_[np.ones(len(id_scores)), np.zeros(len(ood_scores))]
    out["B_unknown_words_new_signers"] = {
        "clips": int(unk_mask.sum()),
        "rejected_by_gate": float(1 - acc_gate[unk_mask].mean()),
        "per_word_rejected": {w: float(1 - acc_gate[word == w].mean()) for w in UNKNOWN},
        "auroc_maxprob_known_vs_unknown": float(roc_auc_score(yy, np.r_[id_scores, ood_scores])),
        "known_reference": "INCLUDE test clips (240) + doctor/hot clips from new signers",
        "known_accepted_by_gate": float(np.r_[[rec.accept(p) for p in te_pred], acc_gate[known_mask]].mean()),
        "most_frequent_false_labels": [bundle.display[c] for c in np.bincount(top1[unk_mask & acc_gate], minlength=len(bundle.classes)).argsort()[::-1][:5]],
    }

    # ------------------------------------------------------------------ C. cross-signer few-shot
    signers = np.unique(signer)
    rng = np.random.default_rng(0)
    perm = rng.permutation(signers)
    tune_s, test_s = perm[: len(perm) // 3], perm[len(perm) // 3:]
    C = {"tuning_signers": len(tune_s), "test_signers": len(test_s)}

    def protos(sup_idx):
        P = np.stack([emb[sup_idx][word[sup_idx] == w].mean(0) for w in UNKNOWN])
        return P / np.linalg.norm(P, axis=1, keepdims=True)

    def support_for(k, pool_signers, rng):
        idx = []
        for w in UNKNOWN:
            ss = rng.choice(pool_signers, size=min(k, len(pool_signers)), replace=False)
            for s in ss:
                cand = np.flatnonzero((word == w) & (signer == s))
                if len(cand):
                    idx.append(int(cand[0]))
        return np.array(idx)

    # 6-way accuracy (custom words only), enrol from k test-group signers, query the rest
    for k in (1, 3, 5):
        accs = []
        for rep in range(10):
            r = np.random.default_rng(100 + rep)
            enrol_signers = r.choice(test_s, size=k, replace=False)
            sup = support_for(k, enrol_signers, r)
            q = np.flatnonzero(unk_mask & np.isin(signer, test_s) & ~np.isin(signer, enrol_signers))
            P = protos(sup)
            pred = np.array(UNKNOWN)[np.argmax(emb[q] @ P.T, 1)]
            accs.append(float((pred == word[q]).mean()))
        C[f"{k}_signer_enrolment_6way"] = {"mean": float(np.mean(accs)), "std": float(np.std(accs))}

    # generalised: base vocabulary + 6 custom words, with the Teach-feature decision rule
    base_P = bundle.class_prototypes

    def decide(idx_list, P, t, mg, preds_list, embs):
        outl = []
        for p, e in zip(preds_list, embs):
            c = p.top[0][0]
            s = P @ e
            j = int(np.argmax(s))
            if s[j] >= t and s[j] > float(base_P[c] @ e) + mg:
                outl.append(UNKNOWN[j])
            elif rec.accept(p):
                outl.append(bundle.display[c])
            else:
                outl.append(None)
        return outl

    def gen_eval(sig_group, t, mg, k, seed):
        r = np.random.default_rng(seed)
        enrol_signers = r.choice(sig_group, size=k, replace=False)
        sup = support_for(k, enrol_signers, r)
        P = protos(sup)
        q = np.flatnonzero(np.isin(signer, sig_group) & ~np.isin(signer, enrol_signers))
        dec = decide(q, P, t, mg, [preds[i] for i in q], emb[q])
        truth = word[q]
        unk_acc = np.mean([d == w for d, w in zip(dec, truth) if w in UNKNOWN])
        kn_acc = np.mean([d == w for d, w in zip(dec, truth) if w in KNOWN])
        # base INCLUDE clips must keep their labels (custom signs must not steal them)
        te_dec = decide(None, P, t, mg, te_pred, np.stack([p.embedding for p in te_pred]))
        te_truth = [clean_label(m["label"]) for m in te_meta]
        base_acc = np.mean([d == w for d, w in zip(te_dec, te_truth)])
        return float(unk_acc), float(kn_acc), float(base_acc)

    k = 3
    best = None
    for t in np.arange(0.5, 0.96, 0.05):
        for mg in (-0.05, 0.0, 0.05, 0.1):
            ua, ka, ba = np.mean([gen_eval(tune_s, t, mg, k, 200 + s) for s in range(3)], axis=0)
            h = 2 * ua * ba / (ua + ba + 1e-9)
            if best is None or h > best[0]:
                best = (h, float(t), float(mg))
    _, t_best, m_best = best
    res = np.array([gen_eval(test_s, t_best, m_best, k, 300 + s) for s in range(10)])
    C["generalised_3_signer_enrolment"] = {"sim_threshold": t_best, "margin": m_best,
                                           "custom_words_accuracy": float(res[:, 0].mean()),
                                           "known_words_doctor_hot_accuracy": float(res[:, 1].mean()),
                                           "include_test_clips_accuracy_after_enrolment": float(res[:, 2].mean()),
                                           "include_test_clips_accuracy_before": float(np.mean(
                                               [(bundle.display[p.top[0][0]] if rec.accept(p) else None) == clean_label(m["label"])
                                                for p, m in zip(te_pred, te_meta)]))}
    out["C_cross_signer_fewshot"] = C
    (paths.PROJECT_ROOT / "reports" / "phase2" / f"bundle_fewshot{tag}.json").write_text(
        json.dumps({"sim_threshold": t_best, "margin": m_best, "tuned_on": "emergency dataset tuning signers (k=3)"}, indent=2))

    # ------------------------------------------------------------------ D. ISLVT continuous sentences
    vocab = set(bundle.display)
    syn = {"granfather": "grandfather", "children": "child", "pants": "pant", "clothes": "clothing",
           "color": "colour", "marraige": "marriage", "birds": "bird", "coffe": "coffee"}
    seqs_s, meta_s = load("islvt")
    stream = bundle.meta.get("stream", {})
    D_rows = []
    for x, m in zip(seqs_s, meta_s):
        name = Path(m["video_path"]).stem.lower()
        name = re.sub(r"\(2\)|- copy.*$|-[a-z0-9]{6}$|\b2\b\s*$", "", name).strip()
        name = re.sub(r"^\s*\d+\s+", "", name).replace("grand mother", "grandmother")
        gloss = [syn.get(t, t) for t in name.split()]
        known = sorted({g for g in gloss if g in vocab})
        hyps = {}
        fps = float(m.get("fps", 25.0))
        dec = SlidingDecoder(lambda s: bundle.predict_segments(s), rec.accept, SlidingConfig(**stream.get("sliding", {})))
        hyps["sliding"] = [bundle.display[l] for l in (dec.step(f, i / fps)[0] for i, f in enumerate(x)) if l is not None]
        sg = SignSegmenter(SegmenterConfig(**stream.get("segmenter", {})))
        segs = [s for s in (sg.step(f, i / fps) for i, f in enumerate(x)) if s is not None]
        tail = sg.flush()
        if tail is not None:
            segs.append(tail)
        hyps["segmenter"] = [bundle.display[p.top[0][0]] for p in bundle.predict_segments(segs) if rec.accept(p)] if segs else []
        D_rows.append({"video": m["video_path"], "gloss": gloss, "in_vocabulary": known, **{f"hyp_{k}": v for k, v in hyps.items()}})
    D = {"videos": len(D_rows), "in_vocabulary_words": int(sum(len(r["in_vocabulary"]) for r in D_rows))}
    for mode in ("sliding", "segmenter"):
        tp = sum(len(set(r[f"hyp_{mode}"]) & set(r["in_vocabulary"])) for r in D_rows)
        nh = sum(len(r[f"hyp_{mode}"]) for r in D_rows)
        D[mode] = {"word_recall": tp / max(1, D["in_vocabulary_words"]),
                   "precision": sum(sum(h in r["gloss"] for h in r[f"hyp_{mode}"]) for r in D_rows) / max(1, nh),
                   "emitted_per_video": nh / max(1, len(D_rows))}
    D["examples"] = D_rows[:12]
    out["D_islvt_continuous_sentences"] = D

    out["summary"] = {
        "feature_set": bundle.feature_set,
        "known_words_new_signers_top1": A["all_known"]["top1"],
        "known_words_new_signers_top5": A["all_known"]["top5"],
        **({"known_words_uncropped_top1": out["A2_known_words_new_signers_uncropped"]["all_known"]["top1"],
            "known_words_uncropped_top5": out["A2_known_words_new_signers_uncropped"]["all_known"]["top5"]}
           if "A2_known_words_new_signers_uncropped" in out else {}),
        "unknown_words_rejected": out["B_unknown_words_new_signers"]["rejected_by_gate"],
        "unknown_vs_known_auroc": out["B_unknown_words_new_signers"]["auroc_maxprob_known_vs_unknown"],
        "teach_3_signers_6way": C["3_signer_enrolment_6way"]["mean"],
        "islvt_sentence_word_recall": D["sliding"]["word_recall"],
    }
    (paths.PROJECT_ROOT / "reports" / "phase2" / f"newsigner_eval{tag}.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: v for k, v in out.items() if k not in ("sources",)}, indent=2, default=str)[:6000])


if __name__ == "__main__":
    main()
