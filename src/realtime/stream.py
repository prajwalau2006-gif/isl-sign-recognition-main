"""
Streaming components shared by the live server and the offline evaluators.

Everything here is TIME-BASED (seconds), not frame-based. Live webcams deliver 8-30 frames/s
depending on the device, while training clips are 25 frames/s; frame-count settings would make a
"2.4 s" window last 6 s on a slow laptop (the cause of merged signs and slow responses in the first
Phase 2 build). Every frame is passed with its timestamp t (seconds).

Hand speed is measured in shoulder-widths per second when the body pose is available (v3 frames
of 194 values), so motion thresholds do not depend on camera distance either.

  * SignSegmenter  ("sign-by-sign"): a sign starts when a hand moves, ends after a pause.
  * SlidingDecoder ("continuous", after Zuo, Wei & Mak, EMNLP 2024): overlapping windows,
    k-consecutive voting, duplicate suppression.
  * QualityMonitor: signer guidance (visibility, distance, framing).
Thresholds are tuned on VALIDATION streams (scripts/phase2_stream_eval.py) and stored in the bundle.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

DEFAULT_BODY_SCALE = 0.136   # median shoulder width in INCLUDE training frames (image units)


def body_scale(frame: np.ndarray) -> float | None:
    """Shoulder width of a 194-value frame, or None without pose, clamped for profile/tilted views."""
    if frame.shape[0] < 194:
        return None
    ls, rs = frame[128 + 22:128 + 24], frame[128 + 24:128 + 26]
    if ls[0] <= 0 or rs[0] <= 0:
        return None
    w = float(np.linalg.norm(ls - rs))
    if w < 0.05:  # profile angle or obscured shoulder: fall back to default
        return DEFAULT_BODY_SCALE
    return float(np.clip(w, 0.08, 0.38))


def wrist_displacement(prev: np.ndarray | None, cur: np.ndarray) -> float:
    """Mean wrist displacement (image units) over hands present in both frames."""
    if prev is None:
        return 0.0
    m = [float(np.linalg.norm(prev[h * 63:h * 63 + 2] - cur[h * 63:h * 63 + 2]))
         for h in range(2) if prev[126 + h] > 0.5 and cur[126 + h] > 0.5]
    return float(np.mean(m)) if m else 0.0


def edit_distance(ref: list, hyp: list) -> tuple[int, int, int, int]:
    """Levenshtein alignment -> (distance, substitutions, deletions, insertions)."""
    R, H = len(ref), len(hyp)
    d = np.zeros((R + 1, H + 1), dtype=np.int64)
    d[:, 0] = np.arange(R + 1)
    d[0, :] = np.arange(H + 1)
    for i in range(1, R + 1):
        for j in range(1, H + 1):
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1, d[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]))
    i, j, s, dl, ins = R, H, 0, 0, 0
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i, j] == d[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]):
            s += int(ref[i - 1] != hyp[j - 1]); i -= 1; j -= 1
        elif i > 0 and d[i, j] == d[i - 1, j] + 1:
            dl += 1; i -= 1
        else:
            ins += 1; j -= 1
    return int(d[R, H]), s, dl, ins


# --------------------------------------------------------------------------- segmenter
@dataclass
class SegmenterConfig:
    motion_on: float = 0.35        # hand speed (shoulder-widths per second) that counts as signing
    ema: float = 0.5               # smoothing of the speed signal
    min_active_s: float = 0.08     # activity needed to open a segment
    end_idle_s: float = 0.48       # pause that closes a segment
    min_len_s: float = 0.64        # shorter segments are discarded (noise)
    max_len_s: float = 6.0         # force-close very long segments
    pre_roll_s: float = 0.16       # context kept before the detected start


class SignSegmenter:
    """Online sign-by-sign segmentation from hand presence + hand speed (time-based)."""

    def __init__(self, cfg: SegmenterConfig | None = None):
        self.cfg = cfg or SegmenterConfig()
        self.reset()

    def reset(self):
        self.prev, self.prev_t = None, None
        self.speed = 0.0
        self.active_since = None
        self.idle_since = None
        self.in_seg = False
        self.buf: list[tuple[float, np.ndarray]] = []
        self.history: deque = deque()

    @property
    def state(self) -> str:
        return "signing" if self.in_seg else "idle"

    def step(self, frame: np.ndarray, t: float) -> np.ndarray | None:
        """Feed one frame and its timestamp; returns a finished (T, D) segment or None."""
        c = self.cfg
        present = frame[126] > 0.5 or frame[127] > 0.5
        if self.prev is not None and self.prev_t is not None and t > self.prev_t:
            sc = body_scale(frame) or DEFAULT_BODY_SCALE
            inst = wrist_displacement(self.prev, frame) / sc / (t - self.prev_t)
        else:
            inst = 0.0
        self.speed = c.ema * self.speed + (1 - c.ema) * inst
        self.prev, self.prev_t = (frame if present else None), t
        active = present and self.speed >= c.motion_on
        done = None
        if not self.in_seg:
            self.history.append((t, frame))
            while self.history and t - self.history[0][0] > c.pre_roll_s:
                self.history.popleft()
            if active:
                self.active_since = self.active_since if self.active_since is not None else t
                if t - self.active_since >= c.min_active_s:
                    self.in_seg, self.idle_since = True, None
                    self.buf = list(self.history)
            else:
                self.active_since = None
        else:
            self.buf.append((t, frame))
            if active:
                self.idle_since = None
            elif self.idle_since is None:
                self.idle_since = t
            idle = (t - self.idle_since) if self.idle_since is not None else 0.0
            if idle >= c.end_idle_s or t - self.buf[0][0] >= c.max_len_s:
                end_t = self.idle_since if self.idle_since is not None else t
                seg = [f for tt, f in self.buf if tt <= end_t] or [self.buf[0][1]]
                dur = (self.buf[-1][0] if self.idle_since is None else end_t) - self.buf[0][0]
                self.in_seg, self.active_since, self.buf = False, None, []
                self.history.clear()
                if dur >= c.min_len_s:
                    done = np.stack(seg)
        return done

    def flush(self) -> np.ndarray | None:
        if self.in_seg and self.buf and self.buf[-1][0] - self.buf[0][0] >= self.cfg.min_len_s:
            seg = np.stack([f for _, f in self.buf])
            self.reset()
            return seg
        self.reset()
        return None


# --------------------------------------------------------------------------- sliding decoder
@dataclass
class SlidingConfig:
    window_s: float = 1.4          # 1.4s window captures active sign in continuous stream
    stride_s: float = 0.15         # 150ms evaluation cadence
    k_consecutive: int = 2         # responsive 2-window consensus for live signing
    min_prob: float = 0.28         # calibrated probability needed to count a window
    cooldown_s: float = 0.8        # before the same label may be emitted again
    min_hand_frac: float = 0.45    # window must contain hands in at least this fraction of frames
    min_motion: float = 0.20       # hands must be actively moving (prevents resting hands hallucinations)


@dataclass
class SlidingState:
    frames: deque = field(default_factory=deque)
    last_eval_t: float = -1e9
    run_label: int = -1
    run_len: int = 0
    last_emit: int = -1
    last_emit_t: float = -1e9


class SlidingDecoder:
    """Continuous mode. ``predict_fn(list_of_segments) -> list[Prediction]`` is injected."""

    def __init__(self, predict_fn, accept_fn, cfg: SlidingConfig | None = None):
        self.cfg = cfg or SlidingConfig()
        self.predict_fn = predict_fn
        self.accept_fn = accept_fn   # Prediction -> bool (open-set gate)
        self.s = SlidingState()

    def reset(self):
        self.s = SlidingState()

    def window(self) -> np.ndarray:
        return np.stack([f for _, f in self.s.frames])

    def step(self, frame: np.ndarray, t: float):
        """Returns (emitted_label_or_None, last_window_prediction_or_None)."""
        c, s = self.cfg, self.s
        s.frames.append((t, frame))
        while s.frames and t - s.frames[0][0] > c.window_s:
            s.frames.popleft()
        if t - s.frames[0][0] < 0.85 * c.window_s or t - s.last_eval_t < c.stride_s:
            return None, None
        s.last_eval_t = t
        win = self.window()
        if (win[:, 126:128].max(1) > 0.5).mean() < c.min_hand_frac:
            s.run_label, s.run_len = -1, 0
            return None, None
        if c.min_motion > 0 and len(s.frames) >= 2:
            sc = body_scale(win[-1]) or DEFAULT_BODY_SCALE
            dt = max(1e-3, s.frames[-1][0] - s.frames[0][0])
            total_disp = 0.0
            for k in range(1, len(s.frames)):
                total_disp += wrist_displacement(s.frames[k - 1][1], s.frames[k][1])
            mean_speed = (total_disp / sc) / dt
            if mean_speed < c.min_motion:
                s.run_label, s.run_len = -1, 0
                return None, None
        pred = self.predict_fn([win])[0]
        lab = pred.top[0][0]
        ok = pred.max_prob >= c.min_prob and self.accept_fn(pred)
        if ok and lab == s.run_label:
            s.run_len += 1
        elif ok:
            s.run_label, s.run_len = lab, 1
        else:
            s.run_label, s.run_len = -1, 0
        emitted = None
        if s.run_len >= c.k_consecutive and (lab != s.last_emit or t - s.last_emit_t >= c.cooldown_s):
            emitted = lab
            s.last_emit, s.last_emit_t = lab, t
            s.run_len = -10 ** 6  # one emission per run
        return emitted, pred

    def flush(self) -> tuple[int | None, np.ndarray | None]:
        """When input stops or jumps, emit top candidate if current window is valid."""
        c, s = self.cfg, self.s
        if not s.frames or (s.frames[-1][0] - s.frames[0][0]) < 0.6 * c.window_s:
            self.reset()
            return None, None
        win = self.window()
        if (win[:, 126:128].max(1) > 0.5).mean() < c.min_hand_frac:
            self.reset()
            return None, None
        pred = self.predict_fn([win])[0]
        lab = pred.top[0][0]
        ok = pred.max_prob >= c.min_prob and self.accept_fn(pred)
        emitted = None
        if ok and lab != s.last_emit:
            emitted = lab
            s.last_emit = lab
        self.reset()
        return emitted, (win if emitted is not None else None)


# --------------------------------------------------------------------------- quality / guidance
@dataclass
class QualityConfig:
    scale_p05: float = 0.04        # hand-size range seen in training (from bundle.json)
    scale_p95: float = 0.15
    body_p05: float | None = None  # shoulder-width range seen in training (v3 bundles)
    body_p95: float | None = None
    border: float = 0.02
    window: int = 30


class QualityMonitor:
    """Real-time signer guidance: visibility, distance to camera, framing."""

    def __init__(self, cfg: QualityConfig | None = None):
        self.cfg = cfg or QualityConfig()
        self.present = deque(maxlen=self.cfg.window)
        self.scales = deque(maxlen=self.cfg.window)
        self.bodies = deque(maxlen=self.cfg.window)
        self.edge = deque(maxlen=self.cfg.window)

    def step(self, frame: np.ndarray) -> dict:
        c = self.cfg
        hands = [h for h in range(2) if frame[126 + h] > 0.5]
        self.present.append(1.0 if hands else 0.0)
        for h in hands:
            pts = frame[h * 63:(h + 1) * 63].reshape(21, 3)
            self.scales.append(float(np.linalg.norm(pts[9, :2] - pts[0, :2])))
            self.edge.append(float(((pts[:, :2] < c.border) | (pts[:, :2] > 1 - c.border)).any()))
        b = body_scale(frame)
        has_pose_input = frame.shape[0] >= 194
        if b is not None:
            self.bodies.append(b)
        vis = float(np.mean(self.present)) if self.present else 0.0
        tips = []
        if vis < 0.3:
            tips.append("Raise your hands into the camera view")
        # Distance: shoulder width when the body is visible (robust), otherwise hand size.
        if c.body_p05 and self.bodies:
            body = float(np.median(self.bodies))
            far, near = body < c.body_p05 * 0.8, body > c.body_p95 * 1.25
        elif self.scales:
            hs = float(np.median(self.scales))
            far, near = hs < c.scale_p05 * 0.8, hs > c.scale_p95 * 1.25
        else:
            far = near = False
        if near:
            tips.append("Move a little further from the camera")
        if far:
            tips.append("Move a little closer to the camera")
        if has_pose_input and not self.bodies:
            tips.append("Make sure your head and shoulders are visible")
        if self.edge and np.mean(self.edge) > 0.3:
            tips.append("Keep both hands inside the frame")
        score = vis * (0.6 if (near or far) else 1.0)
        if self.edge:
            score *= 1.0 - 0.5 * float(np.mean(self.edge))
        if has_pose_input and not self.bodies:
            score *= 0.7
        return {"visibility": round(vis, 3), "hand_scale": round(float(np.median(self.scales)), 4) if self.scales else None,
                "body_scale": round(float(np.median(self.bodies)), 4) if self.bodies else None,
                "score": round(float(score), 3), "tips": tips}
