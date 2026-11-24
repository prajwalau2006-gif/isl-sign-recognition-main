"""
SignBridge ISL — FastAPI backend for the Phase 2 real-time system.

Run (Phase 2 environment, from the repo root):
    D:\\isl_envs\\rt312\\Scripts\\python -m uvicorn app.server.main:app --port 8000
then open http://localhost:8000 (serves the built React UI from app/web/dist).

Endpoints
  WS   /ws/live                 binary JPEG frames in -> JSON results out (one reply per frame)
  GET  /api/info                model, vocabulary, calibration, feature flags
  POST /api/sentence            glosses -> English (rules; optional Claude rewrite)
  POST /api/text-to-sign        English text -> sign sequence with skeleton frames
  GET  /api/custom-signs        few-shot custom signs;  DELETE /api/custom-signs/{label}
  POST /api/video               upload a video -> timeline of recognised signs (file deleted after)
  GET  /api/results             Phase 1 + Phase 2 evaluation results for the Insights page
  GET  /api/dataset             vocabulary by category;  GET /api/dataset/exemplar/{index}

Configuration (environment variables, all optional):
  ISL_BUNDLE_DIR   default <repo>/models/live_bundle
  ISL_USER_DATA    default <repo>/user_data   (custom-sign embeddings; git-ignored)
  ISL_ENABLE_LLM   "1" allows the optional Claude sentence rewrite (needs Anthropic credentials)
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from src.realtime.bundle import ModelBundle
from src.realtime.language import GlossToEnglish, TextToSign
from src.realtime.memory import PrototypeMemory
from src.realtime.session import LiveSession, Recognizer
from src.realtime.stream import SegmenterConfig, SignSegmenter, SlidingConfig, SlidingDecoder

BUNDLE_DIR = Path(os.environ.get("ISL_BUNDLE_DIR", ROOT / "models" / "live_bundle"))
USER_DATA = Path(os.environ.get("ISL_USER_DATA", ROOT / "user_data"))
WEB_DIST = ROOT / "app" / "web" / "dist"
TESTDATA = Path(os.environ.get("ISL_TESTDATA_DIR", r"D:\isl_testdata"))
MAX_UPLOAD_MB = 200
LANDMARK_MAGIC = b"LMK1"  # legacy: magic + 128 float32 (hands only, server clock)
LANDMARK_MAGIC_V2 = b"LMK2"  # magic + float64 capture time (s) + 128 or 194 float32 (hands [+ pose])

app = FastAPI(title="SignBridge ISL", version="2.0")
state: dict = {}


@app.on_event("startup")
def _startup():
    if not (BUNDLE_DIR / "bundle.json").exists():
        raise RuntimeError(f"Model bundle not found at {BUNDLE_DIR}. Run scripts/export_live_bundle.py "
                           "or download it (see docs/PHASE2_USER_GUIDE.md).")
    bundle = ModelBundle(BUNDLE_DIR)
    fs = bundle.meta.get("fewshot", {})
    memory = PrototypeMemory(USER_DATA / "custom_signs", sim_threshold=float(fs.get("sim_threshold", 0.8)),
                             margin=float(fs.get("margin", 0.0)))
    state.update(bundle=bundle, memory=memory,
                 g2e=GlossToEnglish(set(bundle.meta.get("adjectives", []))), t2s=TextToSign(bundle.classes))


def recognizer() -> Recognizer:
    return Recognizer(state["bundle"], state["memory"])


# ------------------------------------------------------------------------------------ info
@app.get("/api/info")
def info():
    b: ModelBundle = state["bundle"]
    return {"feature_set": b.feature_set, "uses_pose": b.feature_set == "v3", "members": b.meta["members"], "member_selection": b.meta["member_selection"],
            "num_classes": len(b.classes), "categories": sorted(set(b.categories)),
            "calibration": b.meta["calibration"], "report": b.meta["report"],
            "stream": b.meta.get("stream", {}), "fewshot": b.meta.get("fewshot", {}),
            "llm_available": os.environ.get("ISL_ENABLE_LLM", "0") == "1"}


# ------------------------------------------------------------------------------------ live
@app.websocket("/ws/live")
async def live(ws: WebSocket):
    await ws.accept()
    # extraction=browser (default): the page runs MediaPipe and sends 128-float landmark frames;
    # extraction=server: the page sends JPEG frames and MediaPipe runs here.
    browser = ws.query_params.get("extraction", "browser") == "browser"
    session = LiveSession(recognizer(), mode=ws.query_params.get("mode", "sign"), server_extraction=not browser)
    try:
        while True:
            msg = await ws.receive()
            if msg.get("type") == "websocket.disconnect":
                break
            if msg.get("bytes") is not None:
                data = msg["bytes"]
                if data[:4] == LANDMARK_MAGIC_V2 and len(data) in (12 + 128 * 4, 12 + 194 * 4):
                    t = float(np.frombuffer(data[4:12], dtype="<f8")[0])
                    frame = np.frombuffer(data[12:], dtype="<f4")
                    result = await asyncio.to_thread(session.process_frame, frame, t)
                elif data[:4] == LANDMARK_MAGIC and len(data) == 4 + 128 * 4:
                    frame = np.frombuffer(data[4:], dtype="<f4")
                    result = await asyncio.to_thread(session.process_frame, frame)
                else:
                    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                    if img is None:
                        await ws.send_json({"error": "could not decode frame"})
                        continue
                    result = await asyncio.to_thread(session.process, img)
                await ws.send_text(json.dumps(result))
            elif msg.get("text"):
                cmd = json.loads(msg["text"])
                t = cmd.get("type")
                if t == "mode":
                    session.set_mode(cmd.get("mode", "sign"))
                elif t == "categories":
                    session.rec.set_categories(cmd.get("categories") or None)
                elif t == "reset":
                    session.reset()
                elif t == "undo" and session.transcript:
                    session.transcript.pop()
                elif t == "enroll":
                    session.enroll_label = (cmd.get("label") or "").strip() or None
                elif t == "flush":   # end of a demo video: classify the open sign now
                    ev = await asyncio.to_thread(session.flush)
                    glosses = [x["label"] for x in session.transcript]
                    await ws.send_json({"ack": "flush", "event": ev, "transcript": session.transcript[-30:],
                                        "sentence": session.sentence(glosses)["sentence"] if glosses else ""})
                    continue
                await ws.send_json({"ack": t, "mode": session.mode, "enrolling": session.enroll_label})
    except WebSocketDisconnect:
        pass
    finally:
        session.close()


# ------------------------------------------------------------------------------------ language
class SentenceIn(BaseModel):
    glosses: list[str]
    use_llm: bool = False


@app.post("/api/sentence")
def sentence(body: SentenceIn):
    return state["g2e"](body.glosses, use_llm=body.use_llm)


class TextIn(BaseModel):
    text: str


def frames_payload(seq: np.ndarray) -> list[dict]:
    """(T, 128|194) -> [{hands: [...], pose: [[x, y] x 33] | None}] for the skeleton / avatar renderer."""
    out = []
    for f in np.asarray(seq, np.float32):
        hands = [{"side": "left" if h == 0 else "right",
                  "points": f[h * 63:(h + 1) * 63].reshape(21, 3)[:, :2].round(4).tolist()}
                 for h in range(2) if f[126 + h] > 0.5]
        pose = f[128:194].reshape(33, 2).round(4).tolist() if f.shape[0] >= 194 and f[128 + 22] > 0 else None
        out.append({"hands": hands, "pose": pose})
    return out


@app.post("/api/text-to-sign")
def text_to_sign(body: TextIn):
    b: ModelBundle = state["bundle"]
    items = state["t2s"](body.text[:500])
    for it in items:
        if it["known"] and b.exemplars is not None:
            it["frames"] = frames_payload(b.exemplars[it["class_index"]])
            it["display"] = b.display[it["class_index"]]
    return {"items": items, "known": sum(i["known"] for i in items), "total": len(items)}


# ------------------------------------------------------------------------------------ few-shot
@app.get("/api/custom-signs")
def custom_signs():
    return state["memory"].summary()


@app.delete("/api/custom-signs/{label}")
def delete_custom(label: str):
    if not state["memory"].remove(label):
        raise HTTPException(404, "no such custom sign")
    return {"deleted": label}


# ------------------------------------------------------------------------------------ video upload
@app.post("/api/video")
async def video(file: UploadFile = File(...), mode: str = "sign"):
    suffix = Path(file.filename or "clip.mp4").suffix.lower() or ".mp4"
    if suffix not in {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}:
        raise HTTPException(400, "unsupported video type")
    data = await file.read()
    if len(data) > MAX_UPLOAD_MB * 1e6:
        raise HTTPException(413, f"video larger than {MAX_UPLOAD_MB} MB")
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    try:
        tmp.write(data)
        tmp.close()
        return await asyncio.to_thread(analyse_video, Path(tmp.name), mode)
    finally:
        os.unlink(tmp.name)  # uploaded videos are never kept


def analyse_video(path: Path, mode: str) -> dict:
    from src.extraction.hand_landmarks import extract_video_fullrate
    b: ModelBundle = state["bundle"]
    seq, fps = extract_video_fullrate(path, with_pose=b.feature_set == "v3", max_side=1280)
    rec = recognizer()
    stream = b.meta.get("stream", {})
    events = []
    if mode == "continuous":
        dec = SlidingDecoder(lambda s: b.predict_segments(s), rec.accept, SlidingConfig(**stream.get("sliding", {})))
        for i, f in enumerate(seq):
            lab, _ = dec.step(f, i / fps)
            if lab is not None:
                win = dec.window()
                r = rec.classify(win, explain=False)
                events.append({"t": round(i / fps, 2), **{k: v for k, v in r.items() if k != "embedding"}})
    else:
        seg = SignSegmenter(SegmenterConfig(**stream.get("segmenter", {})))
        segments = []
        for i, f in enumerate(seq):
            s = seg.step(f, i / fps)
            if s is not None:
                segments.append((i - len(s), s))
        tail = seg.flush()
        if tail is not None:
            segments.append((len(seq) - len(tail), tail))
        if not segments and (seq[:, 126:128].max(1) > 0.5).sum() >= 12:
            segments = [(0, seq)]  # a single pre-cut sign clip
        for start, s in segments:
            r = rec.classify(s, explain=True)
            events.append({"t": round(start / fps, 2), **{k: v for k, v in r.items() if k != "embedding"}})
    glosses = [e["label"] for e in events if e.get("accepted")]
    return {"fps": fps, "frames": int(len(seq)), "duration_s": round(len(seq) / fps, 2), "mode": mode,
            "hand_frames_pct": round(float((seq[:, 126:128].max(1) > 0.5).mean() * 100), 1),
            "events": events, "sentence": state["g2e"](glosses)["sentence"] if glosses else ""}


# ------------------------------------------------------------------------------------ results / dataset
def _read_json(p: Path):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


@app.get("/api/results")
def results():
    rep = ROOT / "reports"
    tag = "" if state["bundle"].feature_set == "v2" else f"_{state['bundle'].feature_set}"
    import csv
    def csv_rows(p):
        if not p.exists():
            return None
        with open(p, newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))
    return {
        "phase1": {"models": csv_rows(rep / "v2" / "v2_main" / "model_summary.csv"),
                   "test_metrics": _read_json(rep / "v2" / "v2_main" / "test_metrics.json"),
                   "legacy": _read_json(rep / "evaluation" / "mandated_models_test_metrics.json"),
                   "ablation": {e: csv_rows(rep / "v2" / e / "model_summary.csv")
                                for e in ["ablation_A0_legacy", "ablation_A1_features", "ablation_A2_features_aug"]},
                   "categories": csv_rows(rep / "v2" / "v2_main" / "ensemble_category_accuracy.csv"),
                   "confusions": csv_rows(rep / "v2" / "v2_main" / "ensemble_top_confusions.csv")},
        # Phase 2 results of the model that is live (v3 files carry a "_v3" suffix); v2 as fallback
        "phase2": {name: _read_json(rep / "phase2" / f"{name}{tag}.json") or _read_json(rep / "phase2" / f"{name}.json")
                   for name in ["fewshot_openset", "stream_eval", "newsigner_eval"]},
        "phase1_v3": {"models": csv_rows(rep / "v2" / "v3_main" / "model_summary.csv"),
                      "test_metrics": _read_json(rep / "v2" / "v3_main" / "test_metrics.json")},
        "feature_set": state["bundle"].feature_set,
        "bundle": state["bundle"].meta["report"],
    }


@app.get("/api/dataset")
def dataset():
    b: ModelBundle = state["bundle"]
    by_cat: dict[str, list] = {}
    for i, (name, cat) in enumerate(zip(b.display, b.categories)):
        by_cat.setdefault(cat, []).append({"index": i, "label": name})
    return {"categories": [{"name": k, "signs": v} for k, v in sorted(by_cat.items())]}


@app.get("/api/dataset/exemplar/{index}")
def exemplar(index: int):
    b: ModelBundle = state["bundle"]
    if b.exemplars is None or not 0 <= index < len(b.classes):
        raise HTTPException(404, "no exemplar")
    return {"label": b.display[index], "category": b.categories[index], "frames": frames_payload(b.exemplars[index])}


@app.get("/models/hand_landmarker.task")
def hand_model():
    """Same MediaPipe model file the training data was extracted with (downloaded on first use)."""
    from src.extraction.hand_landmarks import ensure_model
    return FileResponse(ensure_model(), media_type="application/octet-stream")


@app.get("/models/pose_landmarker_full.task")
def pose_model():
    """MediaPipe pose model for body-relative (v3) recognition in the browser."""
    from src.extraction.hand_landmarks import ensure_pose_model
    return FileResponse(ensure_pose_model(), media_type="application/octet-stream")


VIDEO_ROOT = Path(os.environ.get("ISL_VIDEO_ROOT", ROOT.parent / "ISL_Sign_Recognition" / "dataset" / "extracted"))
DEMO_MANIFEST = ROOT / "data" / "manifests" / "include_demo_clips.json"
MEDIA_TYPES = {".mov": "video/quicktime", ".mp4": "video/mp4", ".webm": "video/webm"}


def demo_list() -> list[dict]:
    """Camera substitutes for the Live page, in this order:
      1. held-out INCLUDE *test* clips (never used for training or tuning) read straight from the
         dataset folder (nothing is copied); listed in data/manifests/include_demo_clips.json
      2. ISLVT continuous sentences from a new signer (CC BY 4.0, scripts/download_test_clips.py)
    Each entry has the expected words so the UI can show whether the output is right."""
    out = []
    if DEMO_MANIFEST.exists() and VIDEO_ROOT.exists():
        for c in json.loads(DEMO_MANIFEST.read_text(encoding="utf-8")):
            p = VIDEO_ROOT / c["video_path"]
            if p.exists():
                out.append({"name": c["label"], "source": "INCLUDE test clip (held out)", "expected": c["label"],
                            "path": p, "kind": "include"})
    if TESTDATA.exists():
        for p in sorted((TESTDATA / "islvt").glob("*.MOV"))[:60]:
            name = p.stem.strip()
            out.append({"name": name, "source": "ISLVT sentence, new signer (CC BY 4.0)",
                        "expected": " ".join(w for w in name.split() if not w.isdigit() and not w.startswith("(")),
                        "path": p, "kind": "islvt"})
    return out


@app.get("/api/demo-videos")
def demo_videos():
    return [{"id": i, **{k: v for k, v in d.items() if k != "path"}} for i, d in enumerate(demo_list())]


def _demo(vid: int) -> dict:
    ds = demo_list()
    if not 0 <= vid < len(ds):
        raise HTTPException(404, "no such demo video")
    return ds[vid]


@app.get("/api/demo-videos/{vid}")
def demo_video(vid: int):
    p = _demo(vid)["path"]
    return FileResponse(p, media_type=MEDIA_TYPES.get(p.suffix.lower(), "application/octet-stream"))


@app.get("/api/demo-videos/{vid}/landmarks")
def demo_video_landmarks(vid: int):
    """Python-extracted full-rate landmarks of a demo video (if cached), used by the browser
    parity check to compare in-browser MediaPipe output with the evaluation pipeline."""
    d = _demo(vid)
    npz = ROOT / "data" / "streams" / ("islvt_fullrate.npz" if d["kind"] == "islvt" else "include_test_s240_fullrate.npz")
    if not npz.exists():
        raise HTTPException(404, "no cached landmarks")
    key = d["path"].name if d["kind"] == "islvt" else str(d["path"].relative_to(VIDEO_ROOT)).replace("\\", "/")
    z = np.load(npz)
    meta = json.loads(str(z["meta"]))
    seqs = np.split(z["landmarks"], np.cumsum(z["lengths"])[:-1])
    for m, s in zip(meta, seqs):
        if m["video_path"].replace("\\", "/") == key:
            return {"fps": m["fps"], "frames": s.round(5).tolist()}
    raise HTTPException(404, "video not in landmark cache")


@app.get("/api/health")
def health():
    return {"ok": True, "bundle": str(BUNDLE_DIR), "classes": len(state["bundle"].classes)}


# ------------------------------------------------------------------------------------ frontend
if WEB_DIST.exists():
    app.mount("/assets", StaticFiles(directory=WEB_DIST / "assets"), name="assets")
    if (WEB_DIST / "mediapipe").exists():
        app.mount("/mediapipe", StaticFiles(directory=WEB_DIST / "mediapipe"), name="mediapipe")

    @app.get("/{path:path}")
    def spa(path: str):
        f = WEB_DIST / path
        if path and f.is_file() and WEB_DIST in f.resolve().parents:
            return FileResponse(f)
        return FileResponse(WEB_DIST / "index.html")
else:
    @app.get("/")
    def no_ui():
        return JSONResponse({"message": "UI not built. Run `npm install && npm run build` in app/web, "
                                        "or use the Vite dev server (npm run dev)."})
