"""
Extract FULL-FRAME-RATE hand landmarks (every frame, not 48 samples) for continuous-stream
experiments in Phase 2. Run in the MediaPipe environment (Python 3.12):

    D:\\isl_envs\\rt312\\Scripts\\python scripts/extract_stream_landmarks.py --source include-test
    D:\\isl_envs\\rt312\\Scripts\\python scripts/extract_stream_landmarks.py --source folder --folder D:\\isl_testdata\\emergency --name emergency

Resumable: one small .npy per video in the cache dir (ISL_CACHE_DIR, default D:\\isl_cache,
deliberately OUTSIDE the Drive-synced folder); a consolidated .npz is written to data/streams/
at the end. Source videos are only read, never modified.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from src.extraction.hand_landmarks import extract_video_fullrate

VIDEO_EXT = {".mov", ".mp4", ".avi", ".mkv", ".m4v"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["include", "include-test", "folder"], required=True)
    ap.add_argument("--folder", type=Path)
    ap.add_argument("--name", default=None)
    ap.add_argument("--max-side", type=int, default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--split", choices=["test", "val"], default="test",
                    help="for --source include: which v2 split (val is used to TUNE stream settings)")
    ap.add_argument("--sample", type=int, default=None, help="random subset size (seed 0), e.g. for val tuning")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1, help="run several workers in parallel on disjoint shards")
    ap.add_argument("--consolidate-only", action="store_true")
    ap.add_argument("--with-pose", action="store_true", help="also extract 33 body points per frame (v3 features)")
    a = ap.parse_args()

    cache_root = Path(os.environ.get("ISL_CACHE_DIR", r"D:\isl_cache"))
    if a.source in ("include", "include-test"):
        split = "test" if a.source == "include-test" else a.split
        cache_name = f"include_{split}"
        name = cache_name + (f"_s{a.sample}" if a.sample else "")
        m = pd.read_csv(ROOT / "data" / "manifests" / "canonical_manifest.csv")
        sp = pd.read_csv(ROOT / "data" / "manifests" / "split_v2.csv")
        m = m[sp["split"].to_numpy() == split]
        if a.sample:
            # Reading each video from Google Drive can take ~1 min (streamed on demand), so a random
            # subset is used. Videos already extracted are kept first; the rest is a seeded random draw.
            done = {p.stem for p in (cache_root / cache_name).glob("ISL_*.npy")} if (cache_root / cache_name).exists() else set()
            have = m[m["video_id"].isin(done)]
            rest = m[~m["video_id"].isin(done)]
            need = max(0, min(a.sample, len(m)) - len(have))
            m = pd.concat([have.head(a.sample), rest.sample(n=min(need, len(rest)), random_state=0)]).sort_index()
        video_root = Path(os.environ.get("ISL_VIDEO_ROOT",
                                         ROOT.parent / "ISL_Sign_Recognition" / "dataset" / "extracted"))
        items = [(row.video_id, video_root / row.video_path, {"label": row.label, "category": row.category,
                                                                 "video_path": row.video_path})
                 for row in m.itertuples()]
    else:
        name = a.name or a.folder.name
        files = sorted(p for p in a.folder.rglob("*") if p.suffix.lower() in VIDEO_EXT)
        # stable ids from the relative path, so adding files never re-maps cached results
        items = []
        for p in files:
            rel = str(p.relative_to(a.folder)).replace("\\", "/")
            items.append((f"{name}_{hashlib.md5(rel.encode('utf-8')).hexdigest()[:12]}", p, {"video_path": rel}))
    if a.limit:
        items = items[: a.limit]

    if a.with_pose:
        name += "_pose"
    cache = cache_root / ((cache_name + ("_pose" if a.with_pose else "")) if a.source in ("include", "include-test") else name)
    cache.mkdir(parents=True, exist_ok=True)
    t0, errors = time.time(), []
    todo = [] if a.consolidate_only else items[a.shard::a.num_shards]
    for k, (vid, path, meta) in enumerate(todo):
        out = cache / f"{vid}.npy"
        if out.exists():
            continue
        try:
            seq, fps = extract_video_fullrate(path, max_side=a.max_side, with_pose=a.with_pose)
            tmp = cache / f"{vid}.tmp.npy"
            np.save(tmp, seq)
            os.replace(tmp, out)
            (cache / f"{vid}.json").write_text(json.dumps({**meta, "fps": fps, "frames": int(len(seq))}))
        except Exception as e:  # keep going, report at the end
            errors.append({"video_id": vid, "path": str(path), "error": repr(e)})
        if (k + 1) % 25 == 0:
            rate = (time.time() - t0) / (k + 1)
            print(f"[shard {a.shard}] {k+1}/{len(todo)} videos | {rate:.1f}s/video | eta {rate*(len(todo)-k-1)/60:.0f} min", flush=True)

    if a.num_shards > 1 and not a.consolidate_only:
        print(f"shard {a.shard} finished; run again with --consolidate-only to write the .npz")
        if errors:
            (cache / f"errors_shard{a.shard}.json").write_text(json.dumps(errors, indent=2))
        return

    # consolidate
    seqs, metas = [], []
    for vid, _, _ in items:
        p = cache / f"{vid}.npy"
        if p.exists():
            seqs.append(np.load(p))
            metas.append({"video_id": vid, **json.loads((cache / f"{vid}.json").read_text())})
    out_dir = ROOT / "data" / "streams"
    out_dir.mkdir(parents=True, exist_ok=True)
    lengths = np.array([len(s) for s in seqs], np.int64)
    np.savez_compressed(out_dir / f"{name}_fullrate.npz", landmarks=np.concatenate(seqs) if seqs else np.zeros((0, 128)),
                        lengths=lengths, meta=np.array(json.dumps(metas)))
    print(f"done: {len(seqs)}/{len(items)} videos -> data/streams/{name}_fullrate.npz ; errors: {len(errors)}")
    if errors:
        (out_dir / f"{name}_errors.json").write_text(json.dumps(errors, indent=2))


if __name__ == "__main__":
    main()
