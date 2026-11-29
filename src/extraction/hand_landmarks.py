"""
MediaPipe hand-landmark extraction — faithful port of the extractor that produced
the training data (Colab notebook ISL_INCLUDE_Master_Evaluation.ipynb, cell
"16-FRAME AUDIT + RESUMABLE 32/48-FRAME EXTRACTION").

Kept identical on purpose (any change alters the landmark distribution):
  * mediapipe 0.10.21, HandLandmarker float16 v1 model
  * VIDEO running mode, num_hands=2, detection/presence/tracking confidence 0.3
  * EVERY frame is passed to the landmarker (tracking state), timestamps = 2 x ms
  * if the full frame finds no hand: retry on the central crop x in [0.175w, 0.825w]
    resized to fit 640 px, at timestamp + 1; crop x-coordinates mapped back
  * 48 frames selected with np.linspace(0, total-1, 48).round()
  * slot 0 = MediaPipe "Left", slot 1 = "Right"; ambiguous assignments left empty

Requires a Python 3.11/3.12 environment with mediapipe (no 3.14 wheels):
    py -3.12 -m venv D:\\isl_envs\\rt312   (outside the Drive-synced folder)
    D:\\isl_envs\\rt312\\Scripts\\pip install mediapipe==0.10.21 opencv-python numpy pandas
"""
from __future__ import annotations

import urllib.request
from pathlib import Path

import numpy as np

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/"
             "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task")
DEFAULT_MODEL_PATH = Path(__file__).resolve().parents[2] / "assets" / "hand_landmarker.task"
MP_VERSION_USED_FOR_TRAINING = "0.10.21"


def ensure_model(path: Path = DEFAULT_MODEL_PATH) -> Path:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        urllib.request.urlretrieve(MODEL_URL, tmp)
        tmp.replace(path)
    return path


def _convert(hand, z_scale: float = 1.0) -> np.ndarray:
    return np.asarray([[p.x, p.y, p.z * z_scale] for p in hand], dtype=np.float32)


class HandLandmarkExtractor:
    """Wraps a MediaPipe HandLandmarker in VIDEO mode with the training-time settings."""

    def __init__(self, model_path: Path | None = None, crop_fallback: bool = True):
        import mediapipe as mp  # imported lazily so the training env does not need mediapipe
        self.mp = mp
        self.crop_fallback = crop_fallback
        opts = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path or ensure_model())),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.3,
            min_hand_presence_confidence=0.3,
            min_tracking_confidence=0.3,
        )
        self.landmarker = mp.tasks.vision.HandLandmarker.create_from_options(opts)

    def close(self):
        self.landmarker.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def detect(self, frame_bgr: np.ndarray, timestamp_ms: int):
        """Returns (list of (21,3) arrays, handedness list, used_crop)."""
        import cv2
        mp = self.mp
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        res = self.landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), timestamp_ms)
        hands, handed = list(res.hand_landmarks), list(res.handedness)
        if hands or not self.crop_fallback:
            return [_convert(hd) for hd in hands], handed, False
        x1, x2 = int(0.175 * w), int(0.825 * w)
        crop = frame_bgr[:, x1:x2]
        scale = min(640 / crop.shape[1], 640 / crop.shape[0])
        rw, rh = max(1, int(crop.shape[1] * scale)), max(1, int(crop.shape[0] * scale))
        crop_rgb = cv2.cvtColor(cv2.resize(crop, (rw, rh)), cv2.COLOR_BGR2RGB)
        res = self.landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=crop_rgb),
                                               timestamp_ms + 1)
        out = []
        for hd in res.hand_landmarks:
            pts = _convert(hd, z_scale=scale)
            pts[:, 0] = x1 / w + ((x2 - x1) / w) * pts[:, 0]
            out.append(pts)
        return out, list(res.handedness), True


def assign_slots(hands, handedness):
    """Left/right slot policy with spatial-position fallback for live/unseen signers."""
    feat = np.zeros((2, 21, 3), np.float32)
    flag = np.zeros(2, np.uint8)
    labels = [h[0].category_name if h and len(h) else "Unknown" for h in handedness]
    if len(hands) == 1:
        lab = labels[0] if labels else "Unknown"
        if lab in ("Left", "Right"):
            s = 0 if lab == "Left" else 1
            feat[s], flag[s] = hands[0], 1
            return feat, flag, False
        # Spatial fallback for single hand with unknown handedness
        s = 0 if hands[0][0, 0] < 0.5 else 1
        feat[s], flag[s] = hands[0], 1
        return feat, flag, True
    if len(hands) >= 2:
        a = labels[0] if labels else "Unknown"
        b = labels[1] if len(labels) > 1 else "Unknown"
        if a in ("Left", "Right") and b in ("Left", "Right") and a != b:
            sa, sb = (0 if a == "Left" else 1), (0 if b == "Left" else 1)
            feat[sa], feat[sb] = hands[0], hands[1]
            flag[sa] = flag[sb] = 1
            return feat, flag, False
        # Spatial fallback: left-most hand in camera frame to slot 0, right-most to slot 1
        hands_sorted = sorted(hands[:2], key=lambda h: h[0, 0])
        feat[0], feat[1] = hands_sorted[0], hands_sorted[1]
        flag[0] = flag[1] = 1
        return feat, flag, True
    return feat, flag, False


def extract_video(video_path: str | Path, n_frames: int = 48, model_path: Path | None = None):
    """Extract (n_frames, 2, 21, 3) landmarks + (n_frames, 2) flags + stats from one video file."""
    import cv2
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video {video_path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if total <= 0:
        cap.release()
        raise RuntimeError("Video has no frames")
    selected = np.linspace(0, total - 1, n_frames).round().astype(int)
    pos = {int(f): p for p, f in enumerate(selected)}
    feats = np.zeros((n_frames, 2, 21, 3), np.float32)
    flags = np.zeros((n_frames, 2), np.uint8)
    stats = {"frames_with_any_hand": 0, "frames_with_two_hands": 0, "ambiguous_handedness_frames": 0,
             "crop_fallback_frames": 0}
    frame_no = 0
    try:
        with HandLandmarkExtractor(model_path) as ex:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                ts = int(frame_no * 1000 / fps)
                hands, handed, used_crop = ex.detect(frame, ts * 2)
                stats["crop_fallback_frames"] += int(used_crop)
                if frame_no in pos:
                    t = pos[frame_no]
                    stats["frames_with_any_hand"] += int(len(hands) > 0)
                    stats["frames_with_two_hands"] += int(len(hands) >= 2)
                    f, fl, amb = assign_slots(hands, handed)
                    feats[t], flags[t] = f, fl
                    stats["ambiguous_handedness_frames"] += int(amb)
                frame_no += 1
    finally:
        cap.release()
    if frame_no == 0:
        raise RuntimeError("No frames decoded")
    stats["total_video_frames"] = frame_no
    return feats, flags, stats


POSE_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
                  "pose_landmarker_full/float16/latest/pose_landmarker_full.task")
DEFAULT_POSE_MODEL_PATH = DEFAULT_MODEL_PATH.parent / "pose_landmarker_full.task"


def ensure_pose_model(path: Path = DEFAULT_POSE_MODEL_PATH) -> Path:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        urllib.request.urlretrieve(POSE_MODEL_URL, tmp)
        tmp.replace(path)
    return path


class PoseExtractor:
    """MediaPipe PoseLandmarker (BlazePose full, VIDEO mode): 33 body points (x, y) per frame.

    v3 features use the shoulders, nose, elbows and wrists as a body reference frame. The training
    pose comes from the AI4Bharat MediaPipe keypoints of the same INCLUDE videos (BlazePose family).
    """

    def __init__(self, model_path: Path | None = None):
        import mediapipe as mp
        self.mp = mp
        opts = mp.tasks.vision.PoseLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path or ensure_pose_model())),
            running_mode=mp.tasks.vision.RunningMode.VIDEO, num_poses=1,
            min_pose_detection_confidence=0.5, min_pose_presence_confidence=0.5, min_tracking_confidence=0.5)
        self.landmarker = mp.tasks.vision.PoseLandmarker.create_from_options(opts)

    def close(self):
        self.landmarker.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def detect(self, frame_bgr: np.ndarray, timestamp_ms: int) -> np.ndarray:
        """Returns (66,) = 33 x (x, y); zeros when no person is detected."""
        import cv2
        mp = self.mp
        res = self.landmarker.detect_for_video(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)), timestamp_ms)
        out = np.zeros(66, np.float32)
        if res.pose_landmarks:
            out[:] = np.asarray([[p.x, p.y] for p in res.pose_landmarks[0]], np.float32).ravel()
        return out


def extract_video_fullrate(video_path: str | Path, model_path: Path | None = None, max_side: int | None = None,
                           with_pose: bool = False):
    """Landmarks for EVERY frame (for continuous-stream experiments).

    Returns (seq, fps): seq is (T, 128) hands, or (T, 194) hands + 33 pose points when with_pose.
    Same detector settings and slot policy as training. ``max_side`` optionally downsizes large
    frames first (normalised coordinates are unaffected).
    """
    import cv2
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    rows = []
    frame_no = 0
    pose_ex = PoseExtractor() if with_pose else None
    try:
        with HandLandmarkExtractor(model_path) as ex:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if max_side and max(frame.shape[:2]) > max_side:
                    s = max_side / max(frame.shape[:2])
                    frame = cv2.resize(frame, (int(frame.shape[1] * s), int(frame.shape[0] * s)))
                ts = int(frame_no * 1000 / fps) * 2
                hands, handed, _ = ex.detect(frame, ts)
                f, fl, _ = assign_slots(hands, handed)
                row = [f.reshape(126), fl.astype(np.float32)]
                if pose_ex is not None:
                    row.append(pose_ex.detect(frame, ts))
                rows.append(np.concatenate(row))
                frame_no += 1
    finally:
        cap.release()
        if pose_ex is not None:
            pose_ex.close()
    if not rows:
        raise RuntimeError("No frames decoded")
    return np.stack(rows).astype(np.float32), float(fps)


def to_sequence(feats: np.ndarray, flags: np.ndarray) -> np.ndarray:
    """(T,2,21,3)+(T,2) -> (T,128), the layout of data/features_48_flattened.npy."""
    T = feats.shape[0]
    return np.concatenate([feats.reshape(T, 126), flags.reshape(T, 2).astype(np.float32)], 1)
