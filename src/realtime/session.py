"""
LiveSession: one webcam connection = one session (one MediaPipe tracker, one stream state).

Per frame:  BGR image -> MediaPipe (training settings) -> 128-D landmark frame ->
            signer guidance (QualityMonitor) ->
            mode "sign":        SignSegmenter closes a segment -> classify once
            mode "continuous":  SlidingDecoder emits labels from overlapping windows
            classification ->   calibrated probabilities -> open-set gate ("unknown sign") ->
                                custom-sign memory (few-shot) -> explanation -> transcript.

Video frames are processed in memory and never written to disk.
"""
from __future__ import annotations

import time
from collections import deque

import numpy as np

from src.extraction.hand_landmarks import HandLandmarkExtractor, PoseExtractor, assign_slots
from src.realtime.bundle import ModelBundle
from src.realtime.language import GlossToEnglish
from src.realtime.memory import PrototypeMemory
from src.realtime.stream import (QualityConfig, QualityMonitor, SegmenterConfig, SignSegmenter, SlidingConfig,
                                 SlidingDecoder)


def frame_from_hands(hands, handedness) -> np.ndarray:
    f, fl, _ = assign_slots(hands, handedness)
    return np.concatenate([f.reshape(126), fl.astype(np.float32)]).astype(np.float32)


class Recognizer:
    """Stateless classification policy shared by live, video-upload and offline evaluation."""

    def __init__(self, bundle: ModelBundle, memory: PrototypeMemory | None = None):
        self.bundle = bundle
        self.memory = memory
        cal = bundle.meta["calibration"]
        # Balanced default for live / cross-dataset interaction (bundle 0.802 was in-domain only)
        self.tau_p = 0.45
        self.tau_e = float(cal["energy_threshold"])
        self.gate = cal.get("gate", "max_prob")
        self.mask = None

    def set_threshold(self, tau_p: float):
        self.tau_p = max(0.15, min(0.95, float(tau_p)))

    def set_categories(self, categories: list[str] | None):
        if not categories:
            self.mask = None
        else:
            cats = set(categories)
            self.mask = np.array([c in cats for c in self.bundle.categories])

    def accept(self, pred) -> bool:
        # Primary check against configured threshold
        if pred.max_prob >= self.tau_p:
            return True
        # Margin rule: if top candidate has clear dominance (>= 0.32 and >= 1.65x runner-up)
        if len(pred.top) >= 2 and pred.top[0][1] >= 0.32 and pred.top[0][1] >= 1.65 * pred.top[1][1]:
            return True
        return False

    def classify(self, segment: np.ndarray, explain: bool = True) -> dict:
        t0 = time.perf_counter()
        pred = self.bundle.predict_segments([segment], self.mask)[0]
        c, p = pred.top[0]
        result = {"top5": [{"index": i, "label": self.bundle.display[i], "category": self.bundle.categories[i],
                            "prob": round(q, 4)} for i, q in pred.top],
                  "max_prob": round(pred.max_prob, 4), "energy": round(pred.energy, 3),
                  "frames": int(len(segment))}
        custom = None
        if self.memory is not None and self.bundle.class_prototypes is not None:
            custom = self.memory.match(pred.embedding, self.bundle.class_prototypes[c])
        if custom:
            result.update(label=custom[0], source="custom", confidence=round(custom[1], 4), accepted=True)
        elif self.accept(pred):
            result.update(label=self.bundle.display[c], index=c, source="model", confidence=round(p, 4), accepted=True)
        else:
            best_cand = self.bundle.display[c] if len(pred.top) else None
            result.update(label=None, best_candidate=best_cand, source="rejected", confidence=round(p, 4), accepted=False,
                          reason=f"low confidence ({round(p * 100, 1)}% < {round(self.tau_p * 100, 0)}%)")
        if explain and (result.get("source") == "model" or result.get("accepted")):
            result["explanation"] = self.bundle.explain(segment, c)
        result["embedding"] = pred.embedding
        result["latency_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        return result


class LiveSession:
    def __init__(self, recognizer: Recognizer, mode: str = "sign", crop_fallback: bool = False,
                 server_extraction: bool = True):
        b = recognizer.bundle
        self.rec = recognizer
        self.mode = mode
        # MediaPipe in Python is only needed when the browser sends images instead of landmarks.
        self.extractor = HandLandmarkExtractor(crop_fallback=crop_fallback) if server_extraction else None
        self.pose_extractor = None
        self.use_pose = b.feature_set == "v3"
        stream_cfg = b.meta.get("stream", {})
        self.segmenter = SignSegmenter(SegmenterConfig(**stream_cfg.get("segmenter", {})))
        self.slider = SlidingDecoder(lambda segs: b.predict_segments(segs, self.rec.mask), self.rec.accept,
                                     SlidingConfig(**stream_cfg.get("sliding", {})))
        self.quality = QualityMonitor(QualityConfig(**{k: v for k, v in b.meta["quality"].items()
                                                      if k in ("scale_p05", "scale_p95", "body_p05", "body_p95")}))
        self.sentence = GlossToEnglish(set(b.meta.get("adjectives", [])))
        self.transcript: list[dict] = []
        self.enroll_label: str | None = None
        self.t0 = time.perf_counter()
        self.last_ts = -1
        self.t_offset, self.last_raw_t, self.last_t = 0.0, None, None   # monotonic stream clock
        self.frame_times = deque(maxlen=30)
        self.last_segment: np.ndarray | None = None

    def close(self):
        if self.extractor is not None:
            self.extractor.close()
        if self.pose_extractor is not None:
            self.pose_extractor.close()

    def set_mode(self, mode: str):
        if mode in ("sign", "continuous") and mode != self.mode:
            self.mode = mode
            self.segmenter.reset()
            self.slider.reset()

    def reset(self):
        self.transcript.clear()
        self.segmenter.reset()
        self.slider.reset()

    def flush(self) -> dict | None:
        """End of input (a demo video finished, or its clock jumped back): classify the sign that is
        still open instead of waiting for the hands to drop."""
        if self.mode == "continuous":
            lab, win = self.slider.flush()
            if lab is not None and win is not None:
                self.last_segment = win
                return self._emit(self.rec.classify(win, explain=not self.enroll_label))
            return None
        seg = self.segmenter.flush()
        self.slider.reset()
        if seg is None:
            return None
        self.last_segment = seg
        return self._emit(self.rec.classify(seg, explain=not self.enroll_label))

    def _clock(self, t: float) -> tuple[float, bool]:
        """Map capture times to a monotonic clock. A looping/seeking video makes its timestamps jump
        back; the time-based stream logic would then see negative durations and stall for a whole
        clip length. Returns (monotonic t, jumped_back)."""
        jumped = self.last_raw_t is not None and t < self.last_raw_t - 1e-6
        if jumped:
            self.t_offset = self.last_t + 0.04 - t
        self.last_raw_t, self.last_t = t, t + self.t_offset
        return self.last_t, jumped

    def _timestamp(self) -> int:
        ts = int((time.perf_counter() - self.t0) * 1000) * 2   # MediaPipe VIDEO mode needs increasing ms
        if ts <= self.last_ts:
            ts = self.last_ts + 2
        self.last_ts = ts
        return ts

    def _emit(self, result: dict) -> dict:
        if self.enroll_label:
            n = self.rec.memory.add_example(self.enroll_label, result["embedding"], segment=self.last_segment)
            ev = {"type": "enrolled", "label": self.enroll_label, "examples": n}
            return ev
        if result["accepted"]:
            self.transcript.append({"label": result["label"], "confidence": result["confidence"],
                                    "source": result["source"], "t": round(time.perf_counter() - self.t0, 2)})
        clean = {k: v for k, v in result.items() if k != "embedding"}
        return {"type": "sign" if result["accepted"] else "unknown", **clean}

    def process(self, bgr: np.ndarray) -> dict:
        """Server-side extraction: a BGR image -> MediaPipe (Python) -> recognition."""
        t_start = time.perf_counter()
        if self.extractor is None:
            self.extractor = HandLandmarkExtractor(crop_fallback=False)
        ts = self._timestamp()
        hands, handed, _ = self.extractor.detect(bgr, ts)
        frame = frame_from_hands(hands, handed)
        if self.use_pose:
            if self.pose_extractor is None:
                self.pose_extractor = PoseExtractor()
            frame = np.concatenate([frame, self.pose_extractor.detect(bgr, ts)])
        return self.process_frame(frame, None, t_start, time.perf_counter())

    def process_frame(self, frame: np.ndarray, t: float | None = None, t_start: float | None = None,
                      t_mp: float | None = None) -> dict:
        """Recognition from one landmark frame: 128 (hands) or 194 (hands + pose) floats.

        t: capture time in seconds (from the browser); defaults to the arrival time. All stream
        logic is time-based, so the result does not depend on the camera's frame rate.
        """
        t_start = t_start or time.perf_counter()
        t_mp = t_mp or t_start
        frame = np.asarray(frame, np.float32)
        if frame.shape not in ((128,), (194,)) or not np.isfinite(frame).all():
            raise ValueError("landmark frame must be 128 or 194 finite floats")
        frame = self.rec.bundle.fit_frame(frame)
        t, jumped = self._clock((time.perf_counter() - self.t0) if t is None else float(t))
        quality = self.quality.step(frame)
        event, live = (self.flush() if jumped else None), None
        if self.mode == "sign":
            seg = self.segmenter.step(frame, t)
            if seg is not None and event is None:
                self.last_segment = seg
                event = self._emit(self.rec.classify(seg, explain=not self.enroll_label))
        else:
            lab, pred = self.slider.step(frame, t)
            if pred is not None:
                live = {"label": self.rec.bundle.display[pred.top[0][0]], "prob": round(pred.max_prob, 3),
                        "accepted": self.rec.accept(pred)}
            if lab is not None and event is None:
                win = self.slider.window()
                self.last_segment = win
                event = self._emit(self.rec.classify(win, explain=not self.enroll_label))
        now = time.perf_counter()
        self.frame_times.append(now)
        fps = (len(self.frame_times) - 1) / (self.frame_times[-1] - self.frame_times[0]) \
            if len(self.frame_times) > 1 else 0.0
        glosses = [t["label"] for t in self.transcript]
        return {
            "hands": [{"side": "left" if h == 0 else "right",
                       "points": frame[h * 63:(h + 1) * 63].reshape(21, 3)[:, :2].round(4).tolist()}
                      for h in range(2) if frame[126 + h] > 0.5],
            "pose": frame[128:194].reshape(33, 2).round(4).tolist() if frame.shape[0] >= 194 and frame[128 + 22] > 0 else None,
            "quality": quality, "state": self.segmenter.state if self.mode == "sign" else "streaming",
            "mode": self.mode, "event": event, "live": live, "enrolling": self.enroll_label,
            "transcript": self.transcript[-30:],
            "sentence": self.sentence(glosses)["sentence"] if glosses else "",
            "timing": {"mediapipe_ms": round((t_mp - t_start) * 1000, 1),
                       "total_ms": round((now - t_start) * 1000, 1), "fps": round(fps, 1)},
        }
