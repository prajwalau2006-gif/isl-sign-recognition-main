# SignBridge ISL — User & Setup Guide (Phase 2)

## 1. What you need

| Item | Where it comes from |
|---|---|
| Phase 2 Python environment (Python 3.10–3.12, MediaPipe, FastAPI, PyTorch, MLflow UI) | `requirements-rt.txt` (cross-platform: macOS, Linux, Windows) |
| Model bundle `models/live_bundle/` (14 MB, v3 hands + body) | Included directly in git (can also be fetched with `python scripts/fetch_model.py --no-pose` or rebuilt via `python scripts/export_live_bundle.py --experiment v3_main`) |
| Web UI | already built in `app/web/dist/` (committed): no Node.js needed |
| A webcam and Chrome or Edge | for the Live / Converse / Teach pages |
| Demo videos | Portable verified single-word, external-web-dataset (ISLRTC), and continuous demos are included in `data/demo_videos/` |

Keep virtual environments, `node_modules` and caches **outside** the Google-Drive-synced folder. They contain thousands of files that would otherwise be uploaded to Drive.

## 2. One-time setup (macOS / Linux / Windows)

```bash
# macOS / Linux (Python 3.10–3.12 recommended):
python3 -m venv .venv_isl
source .venv_isl/bin/activate
pip install -r requirements-rt.txt
```

```powershell
# Windows PowerShell (keep env outside Drive):
py -3.12 -m venv D:\isl_envs\rt312
D:\isl_envs\rt312\Scripts\Activate.ps1
pip install -r requirements-rt.txt
```

## 3. Start the app & MLflow

```bash
# SignBridge web dashboard (http://localhost:8000)
python -m uvicorn app.server.main:app --host 127.0.0.1 --port 8000

# MLflow experiment tracking UI (http://localhost:5001)
python scripts/setup_mlflow.py --ui --port 5001
```

Open **http://localhost:8000** in Chrome or Edge. `localhost` counts as a secure origin, so camera access works without HTTPS.

Optional settings (environment variables):

| Variable | Effect |
|---|---|
| `ISL_BUNDLE_DIR` | another model bundle folder |
| `ISL_USER_DATA` | where custom ("taught") signs are stored (default `user_data/`, git-ignored) |
| `ISL_TESTDATA_DIR` | folder with the downloaded CC BY test videos (default `D:\isl_testdata`), used as demo inputs |
| `ISL_VIDEO_ROOT` | INCLUDE `dataset/extracted` folder (default: next to this repo on the shared Drive). The 10 held-out demo clips listed in `data/manifests/include_demo_clips.json` are played from here; nothing is copied |
| `ISL_ENABLE_LLM=1` | enables the **Polish** button (Claude rewrite of the sentence). Requires Anthropic credentials (`ANTHROPIC_API_KEY` or an `ant auth login` profile). Only gloss words are sent. |

## 4. Using the pages

| Page | How to use it |
|---|---|
| **Live** | Pick an input: Webcam, a **held-out INCLUDE test clip** (the model never saw these: they show what it can do), or an **ISLVT sentence** from a new signer (a known limitation, so expect *Not sure*). For demos the expected words are shown under the video. Demo videos are analysed frame by frame: on a slow laptop they play in slow motion so that no part of the sign is skipped. They play once; **Play again** repeats them. Then pick the mode (*Sign-by-sign*: lower your hands briefly between signs; *Continuous*: sign naturally) and the hand-tracking engine. Press **Start**. Recognised signs appear in the transcript and form an English sentence; **Speak** reads it aloud. "Last sign" shows the top-5 candidates and confidence, or *Not sure* when the model refuses to guess. "Why this prediction" shows which frames and fingers mattered. "Signer guidance" tells you to move closer or further away, or to keep your hands in frame. The vocabulary filter limits recognition to chosen categories. |
| **Converse** | Left: the signer signs; after a 3-second pause the sentence is posted and spoken. Right: the hearing person types (or speaks, using the microphone button) and the words are shown as animated signs. |
| **Teach a sign** | Start the camera, type a name, press **Start teaching**, then perform the sign 3 times, lowering your hands after each. The sign is then recognised on the Live page. Delete it from the list at any time. |
| **Video** | Upload a clip (MP4/MOV/AVI/WebM, ≤ 200 MB). It is analysed and then deleted. |
| **Insights** | All Phase 1 and Phase 2 results with interactive charts. |
| **Dictionary** | Browse and animate all 262 signs. |
| **About** | Pipeline, novelties, model in use, data credits. |

**Hand-tracking engine:** *In browser* (default) is fastest and keeps video in the page. *On server* gives exact parity with the training data, at about 10 FPS on a laptop CPU. The small text under the video shows the engine and its per-frame time.

**Tips for best recognition:** the model uses your **shoulders** as the reference, so keep your head, both shoulders and your hands in view (about 1.5–2 m from the camera, as in a video call), with good front lighting and a plain background. Keep the SignBridge tab in the foreground: browsers slow down background tabs. In *Sign-by-sign* mode, lower your hands briefly after each sign. Use **Teach a sign** to add your own version of a sign if it is misrecognised: this is currently the most effective way to adapt the system to a new signer (3 examples reach about 85–92 %). What works and what does not: [`KNOWN_ISSUES_AND_SOLUTIONS.md`](KNOWN_ISSUES_AND_SOLUTIONS.md).

## 5. Developing the UI

```powershell
python scripts/build_web.py          # production build -> app/web/dist (runs npm outside the Drive folder)
python scripts/build_web.py --dev    # Vite dev server on :5173 with hot reload (backend must run on :8000)
```

## 6. Reproducing the Phase 2 evaluation

```powershell
python scripts/reproduce_phase2.py --skip-extract   # minutes, reuses data/streams/*.npz
python scripts/reproduce_phase2.py                  # full: downloads CC BY clips, extracts landmarks (hours)
```

Results land in `reports/phase2/` (`*_v3.json` for the current body-relative model; files without the suffix are the earlier hands-only v2 model) and in the Insights page.

Two extra checks of the live system (Phase 2 environment):

```powershell
D:\isl_envs\rt312\Scripts\python scripts/pose_parity_check.py --n 12    # browser/live body pose vs training pose
D:\isl_envs\rt312\Scripts\python scripts/e2e_live_check.py --fps 25 8   # demo videos through the real /ws/live path
```

## 7. Troubleshooting

| Symptom | Fix |
|---|---|
| "Connection to the recognition server failed" | Start the backend (section 3) and open the page from `http://localhost:8000` |
| Camera permission denied | Allow the camera for localhost in the browser's site settings |
| Very low FPS | Switch the engine to *In browser*, close other GPU-heavy tabs, or use a demo video |
| `Model bundle not found` at startup | `python scripts/fetch_model.py --no-pose` (section 1) |
| No INCLUDE clips in the demo list | The dataset folder is not found: set `ISL_VIDEO_ROOT` to `...\ISL_Sign_Recognition\dataset\extracted` |
| A demo clip takes a minute to start | Google Drive is streaming the video for the first time; later plays are instant |
| Everything shows *Not sure* for your own signing | See [`KNOWN_ISSUES_AND_SOLUTIONS.md`](KNOWN_ISSUES_AND_SOLUTIONS.md) §2.4 / §3.1: check framing, then teach your versions of the signs |
| `pip` takes very long | Add `--only-binary=:all:` |
