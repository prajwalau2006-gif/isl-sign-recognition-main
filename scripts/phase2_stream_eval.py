"""
Continuous-signing evaluation (Phase 2, D2) with simulated streams built from real clips.

Streams are concatenations of full-frame-rate INCLUDE clips (landmarks extracted at every
frame by scripts/extract_stream_landmarks.py), so the ground-truth sign sequence is exact:
  * "with_pauses":   0.5-1.2 s of empty frames (hands lowered) inserted between signs
  * "back_to_back":  clips concatenated directly (only the clips' own start/end rest)

Two decoders (src/realtime/stream.py), each through the live Recognizer (bundle + gate):
  * segmenter: sign-by-sign segmentation by hand motion/pauses, one classification per segment
  * sliding:   overlapping windows + k-consecutive voting + duplicate suppression

Decoder settings are grid-searched on VALIDATION streams (INCLUDE validation clips) and then
applied unchanged to TEST streams (INCLUDE test clips). Metric: sign error rate
SER = (substitutions + deletions + insertions) / reference length, plus precision / recall.

Outputs: reports/phase2/stream_eval.json and reports/phase2/bundle_stream.json (chosen settings,
picked up by scripts/export_live_bundle.py).

    python scripts/phase2_stream_eval.py
"""
from __future__ import annotations

import itertools
import json
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from src import paths
from src.realtime.bundle import ModelBundle
from src.realtime.session import Recognizer
from src.realtime.stream import SegmenterConfig, SignSegmenter, SlidingConfig, SlidingDecoder, edit_distance

CLIPS_PER_STREAM = 8


FPS = 25.0  # INCLUDE clips; streams are replayed with timestamps t = i / FPS (decoders are time-based)


def load_clips(name: str, with_pose: bool):
    z = np.load(paths.data_dir() / "streams" / f"{name}{'_pose' if with_pose else ''}_fullrate.npz")
    meta = json.loads(str(z["meta"]))
    seqs = np.split(z["landmarks"], np.cumsum(z["lengths"])[:-1])
    return seqs, [m["label"] for m in meta]


def make_streams(seqs, labels, classes, setting: str, seed: int):
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(seqs))
    lut = {c: i for i, c in enumerate(classes)}
    streams = []
    for s in range(0, len(order) - CLIPS_PER_STREAM + 1, CLIPS_PER_STREAM):
        parts, ref = [], []
        D = seqs[0].shape[1]
        for j in order[s:s + CLIPS_PER_STREAM]:
            if setting == "with_pauses":
                gap = np.zeros((int(rng.integers(12, 31)), D), np.float32)
                if D > 128:  # the signer stays in view while pausing: keep the body, drop the hands
                    gap[:, 128:] = seqs[j][0, 128:]
                parts.append(gap)
            parts.append(seqs[j])
            ref.append(lut[labels[j]])
        tail = np.zeros((30, D), np.float32)
        if D > 128:
            tail[:, 128:] = parts[-1][-1, 128:]
        parts.append(tail)
        streams.append((np.concatenate(parts), ref))
    return streams


def score(pairs):
    N = H = S = D = I = 0
    for ref, hyp in pairs:
        _, s, d, i = edit_distance(ref, hyp)
        N += len(ref); H += len(hyp); S += s; D += d; I += i
    correct = N - S - D
    return {"ser": (S + D + I) / max(N, 1), "precision": correct / max(H, 1), "recall": correct / max(N, 1),
            "substitutions": S, "deletions": D, "insertions": I, "reference_signs": N, "hypotheses": H}


# --------------------------------------------------------------------------- segmenter
def run_segmenter(streams, rec: Recognizer, cfg: SegmenterConfig, cache: dict):
    pairs = []
    for sid, (x, ref) in enumerate(streams):
        seg = SignSegmenter(cfg)
        segs = []
        for i, f in enumerate(x):
            out = seg.step(f, i / FPS)
            if out is not None:
                segs.append(out)
        tail = seg.flush()
        if tail is not None:
            segs.append(tail)
        hyp = []
        if segs:
            key = (sid, tuple(len(s) for s in segs), tuple(float(s[:, :2].sum()) for s in segs))
            if key not in cache:
                cache[key] = rec.bundle.predict_segments(segs)
            for p in cache[key]:
                if rec.accept(p):
                    hyp.append(p.top[0][0])
        pairs.append((ref, hyp))
    return score(pairs)


# --------------------------------------------------------------------------- sliding
def window_schedule(x, cfg: SlidingConfig):
    """Replicates SlidingDecoder's evaluation schedule; returns (frame_index, window) list."""
    rec = []
    dec = SlidingDecoder(lambda segs: rec.append(segs[0]) or [_DUMMY], lambda p: False, cfg)
    for i, f in enumerate(x):
        dec.step(f, i / FPS)
    return rec


class _Dummy:
    top = [(0, 0.0)]
    max_prob = 0.0


_DUMMY = _Dummy()


def run_sliding(streams, rec: Recognizer, cfg: SlidingConfig, cache: dict):
    pairs = []
    for sid, (x, ref) in enumerate(streams):
        key = (sid, cfg.window_s, cfg.stride_s, cfg.min_hand_frac)
        if key not in cache:
            wins = window_schedule(x, cfg)
            cache[key] = rec.bundle.predict_segments(wins) if wins else []
        preds = iter(cache[key])
        dec = SlidingDecoder(lambda segs: [next(preds)], rec.accept, cfg)
        hyp = []
        for i, f in enumerate(x):
            lab, _ = dec.step(f, i / FPS)
            if lab is not None:
                hyp.append(lab)
        pairs.append((ref, hyp))
    return score(pairs)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default="models/live_bundle")
    a = ap.parse_args()
    bundle = ModelBundle(paths.PROJECT_ROOT / a.bundle)
    rec = Recognizer(bundle)
    pose = bundle.feature_set == "v3"
    tag = "_v3" if pose else ""
    val_seqs, val_labels = load_clips("include_val_s120", pose)
    te_seqs, te_labels = load_clips("include_test_s240", pose)
    out = {"protocol": {"clips_per_stream": CLIPS_PER_STREAM, "val_clips": len(val_seqs), "test_clips": len(te_seqs),
                        "tuned_on": "validation streams only", "bundle_members": [m["name"] for m in bundle.meta["members"]],
                        "gate": rec.gate},
           "val": {}, "test": {}, "isolated_clip_accuracy": {}}

    # Reference point: each clip classified on its own (no segmentation).
    for name, seqs, labels in [("val", val_seqs, val_labels), ("test", te_seqs, te_labels)]:
        preds = bundle.predict_segments(seqs)
        lut = {c: i for i, c in enumerate(bundle.classes)}
        y = np.array([lut[l] for l in labels])
        top = np.array([p.top[0][0] for p in preds])
        acc = np.array([rec.accept(p) for p in preds])
        out["isolated_clip_accuracy"][name] = {"accuracy": float((top == y).mean()), "coverage": float(acc.mean()),
                                               "accuracy_on_accepted": float((top == y)[acc].mean())}

    # Time-based grids (seconds; hand speed in shoulder-widths per second).
    seg_grid = [SegmenterConfig(motion_on=m, end_idle_s=e, min_len_s=l, min_active_s=act)
                for m, e, l, act in itertools.product([0.15, 0.25, 0.35, 0.5, 0.8], [0.3, 0.48, 0.7], [0.4, 0.64], [0.04, 0.12])]
    sld_grid = [SlidingConfig(window_s=w, stride_s=0.2, k_consecutive=k, min_prob=p, cooldown_s=c)
                for w, k, p, c in itertools.product([1.8, 2.4], [2, 3, 4], [0.0, 0.6, 0.8], [0.8, 1.6])]
    best = {}
    for setting in ("with_pauses", "back_to_back"):
        val_streams = make_streams(val_seqs, val_labels, bundle.classes, setting, seed=1)
        cache_s, cache_w = {}, {}
        res_s = [(run_segmenter(val_streams, rec, c, cache_s)["ser"], c) for c in seg_grid]
        res_w = [(run_sliding(val_streams, rec, c, cache_w)["ser"], c) for c in sld_grid]
        bs, bw = min(res_s, key=lambda t: t[0]), min(res_w, key=lambda t: t[0])
        best[setting] = {"segmenter": bs[1], "sliding": bw[1]}
        out["val"][f"segmenter_{setting}"] = {"ser": bs[0], "config": asdict(bs[1])}
        out["val"][f"sliding_{setting}"] = {"ser": bw[0], "config": asdict(bw[1])}
        print(f"[val] {setting}: segmenter SER {bs[0]:.3f} {asdict(bs[1])} | sliding SER {bw[0]:.3f} {asdict(bw[1])}", flush=True)

    # Deployed defaults: segmenter tuned for its intended use (pauses), sliding for back-to-back signing.
    deploy = {"segmenter": asdict(best["with_pauses"]["segmenter"]), "sliding": asdict(best["back_to_back"]["sliding"])}
    for setting in ("with_pauses", "back_to_back"):
        test_streams = make_streams(te_seqs, te_labels, bundle.classes, setting, seed=2)
        out["test"][f"segmenter_{setting}"] = run_segmenter(test_streams, rec, SegmenterConfig(**deploy["segmenter"]), {})
        out["test"][f"sliding_{setting}"] = run_sliding(test_streams, rec, SlidingConfig(**deploy["sliding"]), {})
    out["deployed_settings"] = deploy
    paths.reports_dir("phase2")
    out["protocol"]["fps"] = FPS
    out["protocol"]["feature_set"] = bundle.feature_set
    (paths.PROJECT_ROOT / "reports" / "phase2" / f"stream_eval{tag}.json").write_text(json.dumps(out, indent=2))
    (paths.PROJECT_ROOT / "reports" / "phase2" / f"bundle_stream{tag}.json").write_text(json.dumps(deploy, indent=2))
    print(json.dumps({"isolated": out["isolated_clip_accuracy"], "test": {k: {m: round(v[m], 3) for m in ("ser", "precision", "recall")} for k, v in out["test"].items()}}, indent=2))


if __name__ == "__main__":
    main()
