"""
End-to-end check of the Live page's recognition path, without a browser.

For every demo video offered by the server (/api/demo-videos) the landmarks are taken exactly as the
browser would send them (hands + body pose, MediaPipe 0.10.21) and streamed over the real WebSocket
(/ws/live, LMK2 frames with the video timestamp), at the full frame rate and at a reduced rate that
mimics a slow laptop. At the end of each video the page's "flush" command is sent.

    D:\isl_envs\rt312\Scripts\python scripts/e2e_live_check.py [--fps 25 8] [--mode sign]
Writes reports/phase2/e2e_live_check.json.
"""
from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from fastapi.testclient import TestClient

from app.server.main import app, demo_list
from src.extraction.hand_landmarks import extract_video_fullrate


def landmarks(d: dict) -> tuple[np.ndarray, float]:
    if d["kind"] == "islvt":   # cached by scripts/extract_stream_landmarks.py --with-pose
        z = np.load(ROOT / "data" / "streams" / "islvt_pose_fullrate.npz")
        meta = json.loads(str(z["meta"]))
        seqs = np.split(z["landmarks"], np.cumsum(z["lengths"])[:-1])
        for m, s in zip(meta, seqs):
            if m["video_path"] == d["path"].name:
                return s, float(m["fps"])
    return extract_video_fullrate(d["path"], with_pose=True)


def run(c: TestClient, seq: np.ndarray, fps: float, target_fps: float, mode: str) -> list[dict]:
    step = max(1, round(fps / target_fps))
    events = []
    with c.websocket_connect(f"/ws/live?mode={mode}&extraction=browser") as ws:
        for i in range(0, len(seq), step):
            ws.send_bytes(b"LMK2" + struct.pack("<d", i / fps) + seq[i].astype("<f4").tobytes())
            r = ws.receive_json()
            if r.get("event"):
                events.append(r["event"])
        ws.send_text(json.dumps({"type": "flush"}))
        while True:
            r = ws.receive_json()
            if r.get("ack") == "flush":
                if r.get("event"):
                    events.append(r["event"])
                break
    return [{"type": e["type"], "label": e.get("label"), "confidence": e.get("confidence"),
             "top5": [t["label"] for t in e.get("top5", [])][:3]} for e in events]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fps", type=float, nargs="*", default=[25, 8])
    ap.add_argument("--mode", default="sign", choices=["sign", "continuous"])
    ap.add_argument("--islvt", type=int, default=8, help="how many ISLVT sentence demos to include")
    a = ap.parse_args()
    demos = demo_list()
    demos = [d for d in demos if d["kind"] == "include"] + [d for d in demos if d["kind"] == "islvt"][: a.islvt]
    rows = []
    with TestClient(app) as c:
        for d in demos:
            seq, fps = landmarks(d)
            row = {"demo": d["name"], "kind": d["kind"], "expected": d["expected"], "frames": len(seq), "fps": fps}
            for f in a.fps:
                ev = run(c, seq, fps, f, a.mode)
                accepted = [e["label"] for e in ev if e["type"] == "sign"]
                row[f"fps{f:g}"] = {"signs": accepted, "not_sure": sum(e["type"] == "unknown" for e in ev), "events": ev}
                if d["kind"] == "include":
                    row[f"fps{f:g}"]["correct"] = accepted == [d["expected"]] or (
                        not accepted and any(d["expected"] in e["top5"] for e in ev))
            print(json.dumps({k: (v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items() if kk != "events"})
                              for k, v in row.items()}), flush=True)
            rows.append(row)
    inc = [r for r in rows if r["kind"] == "include"]
    summary = {}
    for f in a.fps:
        k = f"fps{f:g}"
        summary[k] = {"include_exact_single_correct_sign": sum(r[k]["signs"] == [r["expected"]] for r in inc),
                      "include_clips": len(inc),
                      "include_not_sure": sum(r[k]["not_sure"] > 0 and not r[k]["signs"] for r in inc),
                      "islvt_words_recognised": sum(len(set(r[k]["signs"]) & set(r["expected"].split()))
                                                    for r in rows if r["kind"] == "islvt")}
    out = {"mode": a.mode, "summary": summary, "rows": rows}
    (ROOT / "reports" / "phase2" / f"e2e_live_check_{a.mode}.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
