"""
Unit tests for the Phase 2 real-time components.  python -m pytest tests -q

Bundle- and server-dependent tests skip automatically when the model bundle or the FastAPI
stack (Phase 2 environment) is not available.
"""
import importlib.util
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src import paths
from src.realtime.language import GlossToEnglish, TextToSign, clean_label
from src.realtime.memory import PrototypeMemory
from src.realtime.stream import (QualityMonitor, SegmenterConfig, SignSegmenter, SlidingConfig, SlidingDecoder,
                                 edit_distance)

BUNDLE = paths.PROJECT_ROOT / "models" / "live_bundle"
HAS_BUNDLE = (BUNDLE / "bundle.json").exists()


def hand_frame(x=0.5, y=0.5, present=True):
    f = np.zeros(128, np.float32)
    if present:
        pts = np.zeros((21, 3), np.float32)
        pts[:, 0], pts[:, 1] = x + np.linspace(0, 0.05, 21), y - np.linspace(0, 0.08, 21)
        f[63:126] = pts.ravel()
        f[127] = 1.0
    return f


def moving_sign(n=30, start=0.4):
    return [hand_frame(start + 0.01 * i, 0.5) for i in range(n)]


def test_edit_distance():
    assert edit_distance([1, 2, 3], [1, 2, 3])[0] == 0
    d, s, dl, ins = edit_distance([1, 2, 3], [1, 4, 3, 5])
    assert (d, s, dl, ins) == (2, 1, 0, 1)
    assert edit_distance([1, 2], [])[2] == 2


def run_seg(cfg, frames, fps):
    seg = SignSegmenter(cfg)
    return [s for s in (seg.step(f, i / fps) for i, f in enumerate(frames)) if s is not None]


def test_segmenter_splits_signs_at_pauses():
    cfg = SegmenterConfig(motion_on=0.3, end_idle_s=0.25, min_len_s=0.4)
    stream = [hand_frame(present=False)] * 10 + moving_sign() + [hand_frame(present=False)] * 15 \
        + moving_sign() + [hand_frame(present=False)] * 15
    out = run_seg(cfg, stream, 25.0)
    assert len(out) == 2
    assert all(12 <= len(s) <= 40 for s in out)


def test_segmenter_is_frame_rate_independent():
    """The same 1.2 s signs and 0.6 s pauses at 25 fps and at 10 fps give the same segmentation."""
    cfg = SegmenterConfig(motion_on=0.3, end_idle_s=0.25, min_len_s=0.4)

    def stream(fps):
        n_sign, n_pause = int(1.2 * fps), int(0.6 * fps)
        step = 0.3 / n_sign   # same physical speed regardless of the frame rate
        sign = [hand_frame(0.4 + step * i, 0.5) for i in range(n_sign)]
        pause = [hand_frame(present=False)] * n_pause
        return pause + sign + pause + sign + pause

    a, b = run_seg(cfg, stream(25.0), 25.0), run_seg(cfg, stream(10.0), 10.0)
    assert len(a) == len(b) == 2


def test_segmenter_ignores_still_hands():
    seg = SignSegmenter(SegmenterConfig(motion_on=0.3))
    out = [s for s in (seg.step(hand_frame(0.5, 0.5), i / 25) for i in range(80)) if s is not None]
    assert out == [] and seg.flush() is None


class FakePred:
    def __init__(self, label, p):
        self.top = [(label, p)]
        self.max_prob = p


def test_sliding_decoder_votes_and_deduplicates():
    labels = iter([7] * 6 + [3] * 6)
    dec = SlidingDecoder(lambda segs: [FakePred(next(labels), 0.9)], lambda p: True,
                         SlidingConfig(window_s=0.4, stride_s=0.2, k_consecutive=3, cooldown_s=10 ** 6))
    frames = moving_sign(10 + 5 * 11, 0.1)
    emitted = [l for l in (dec.step(f, i / 25)[0] for i, f in enumerate(frames)) if l is not None]
    assert emitted == [7, 3]


def test_sliding_decoder_respects_gate():
    dec = SlidingDecoder(lambda segs: [FakePred(5, 0.95)], lambda p: False, SlidingConfig(window_s=0.4, stride_s=0.2))
    assert all(dec.step(f, i / 25)[0] is None for i, f in enumerate(moving_sign(80, 0.1)))


def test_quality_monitor_guidance():
    qm = QualityMonitor()
    r = None
    for _ in range(30):
        r = qm.step(hand_frame(present=False))
    assert any("Raise" in t for t in r["tips"]) and r["score"] < 0.3


def test_gloss_to_english_rules():
    g = GlossToEnglish(adjectives={"big large", "happy"})
    assert g.rule_based(["3. Family", "big large"]) == "The family is big."
    assert g.rule_based(["48. Hello", "how are you"]) == "Hello. How are you?"
    assert g.rule_based(["i", "i", "happy"]) == "I am happy."
    assert g([], use_llm=False)["sentence"] == ""


def test_llm_disabled_by_default_falls_back():
    os.environ.pop("ISL_ENABLE_LLM", None)
    r = GlossToEnglish()(["you", "good"], use_llm=True)
    assert r["method"] == "rules"


def test_text_to_sign_mapping():
    classes = ["1. Good Morning", "2. mother", "3. happy", "4. big large", "5. store or shop", "6. I"]
    t2s = TextToSign(classes)
    items = t2s("Good morning! My mother is happy at the shop, the elephant is big")
    words = [(i["word"], i["known"]) for i in items]
    assert ("good morning", True) in words and ("mother", True) in words and ("elephant", False) in words
    assert next(i for i in items if i["word"] == "shop")["label"] == "5. store or shop"
    assert next(i for i in items if i["word"] == "my")["label"] == "6. I"
    assert clean_label("48. Hello") == "hello"


def test_prototype_memory_roundtrip(tmp_path):
    mem = PrototypeMemory(tmp_path, sim_threshold=0.8, margin=0.0)
    e = np.zeros(8, np.float32); e[0] = 1
    assert mem.add_example("help", e) == 1
    mem.add_example("help", e)
    again = PrototypeMemory(tmp_path, sim_threshold=0.8)
    assert again.summary() == [{"label": "help", "examples": 2}]
    base = np.zeros(8, np.float32); base[1] = 1
    assert again.match(e, base)[0] == "help"
    far = np.zeros(8, np.float32); far[2] = 1
    assert again.match(far, base) is None
    assert again.remove("help") and again.summary() == []
    assert not any(p.suffix == ".npy" for p in tmp_path.iterdir())


@pytest.mark.skipif(not HAS_BUNDLE, reason="model bundle not built (scripts/export_live_bundle.py)")
def test_bundle_predicts_training_exemplar():
    from src.realtime.bundle import ModelBundle, resample_to_len
    b = ModelBundle(BUNDLE)
    assert len(b.classes) == 262 and b.temperature > 0
    i = 10
    ex = np.asarray(b.exemplars[i], np.float32)
    assert resample_to_len(ex).shape == (48, b.raw_dim)
    pred = b.predict_segments([ex])[0]
    assert pred.top[0][0] == i, "a typical training clip should be recognised"
    exp = b.explain(ex)
    assert len(exp["frame_importance"]) == 48 and abs(sum(exp["joint_groups"].values()) - 1) < 1e-3


@pytest.mark.skipif(not (HAS_BUNDLE and importlib.util.find_spec("fastapi") and importlib.util.find_spec("mediapipe")),
                    reason="Phase 2 server environment not available")
def test_server_endpoints():
    from fastapi.testclient import TestClient
    from app.server.main import app
    with TestClient(app) as c:
        assert c.get("/api/health").json()["classes"] == 262
        r = c.post("/api/text-to-sign", json={"text": "hello mother"}).json()
        assert r["known"] == 2 and len(r["items"][0]["frames"]) == 48
        assert c.post("/api/sentence", json={"glosses": ["you", "happy"]}).json()["sentence"]
        cats = c.get("/api/dataset").json()["categories"]
        base_cats = [x for x in cats if x["name"] != "Custom Signs (Taught)"]
        assert len(base_cats) == 15
        assert len(c.get("/api/demo-videos").json()) >= 10
        assert c.delete("/api/custom-signs/__does_not_exist__").status_code == 404


@pytest.mark.skipif(not (HAS_BUNDLE and importlib.util.find_spec("mediapipe")), reason="Phase 2 environment not available")
def test_live_session_survives_video_loop():
    """A demo video that loops (or is replayed) makes its clock jump back to 0. The session must keep a
    monotonic clock and classify the sign that was open, not stall for a whole clip length."""
    from src.realtime.bundle import ModelBundle
    from src.realtime.session import LiveSession, Recognizer
    b = ModelBundle(BUNDLE)
    s = LiveSession(Recognizer(b), mode="sign", server_extraction=False)
    ex = np.asarray(b.exemplars[10], np.float32)
    rest = np.zeros_like(ex[0])
    rest[128:] = ex[0, 128:]          # body visible, hands down
    clip = [rest] * 10 + list(ex) + list(ex[::-1])   # clip ends while the hands are still up
    events = []
    for rep in range(2):              # play, then the video clock restarts at 0
        for k, f in enumerate(clip):
            r = s.process_frame(f, t=k / 25)
            if r["event"]:
                events.append((rep, k, r["event"]["type"]))
    assert any(rep == 1 and k == 0 for rep, k, _ in events), "the open sign must be flushed when the clock jumps back"
    assert s.last_t > len(clip) / 25, "session clock must stay monotonic across the loop"
    tail = s.flush()
    assert tail is not None and tail["type"] in ("sign", "unknown")
