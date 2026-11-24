# Phase 2 — Real-Time Sign Detection & Dashboard: Research Overview and Proposed Plan

**Status:** approved and **implemented**. Results and the decisions actually taken are in `docs/PHASE2_TECHNICAL_REPORT.md`.

**Decisions taken (2026-11-22):**
1. UI: FastAPI + React instead of Streamlit (rationale in technical report, section 3).
2. Continuous approach as proposed (segmentation + sliding window).
3. No team recordings: openly licensed CC BY 4.0 web videos (emergency words, 26 signers; ISLVT sentences) were used instead.
4. Novelty features researched and integrated (technical report, section 4).
5. Pose landmarks: deferred, then shown to be important by the new-signer evaluation. Recommended as the next step.
**Builds on:** the corrected Phase 1 v2 pipeline (`docs/PHASE1_AUDIT_AND_CORRECTIONS.md`).
**Matches the proposal deck:** Objective 4 (*"integrate the suitable approach into a webcam-based recognition system"*), Methodology stages 7–8 (*Real-Time Testing*, *Deployment / Streamlit UI*), and the expected outcome *"real-time recognition through a webcam and sequential sign output"*.

---

## 1. What Phase 2 must deliver

| # | Deliverable | Acceptance check |
|---|---|---|
| D1 | A live webcam pipeline: camera → MediaPipe hand landmarks → v2 features → trained model → sign label + confidence | Runs at ≥ 15 FPS on the team laptop (i5-12450HX, RTX 2050); end-to-end prediction delay ≤ 0.5 s after a sign ends |
| D2 | **Sequential (continuous) output**: several signs in a row turn into a running text transcript | Simulated-stream sign error rate measured on held-out test clips (section 6) |
| D3 | A **Streamlit dashboard** (tool named in the proposal): live view, predictions, transcript, model-comparison and dataset pages | Teammates can launch it with one command from the README |
| D4 | Offline video-upload mode (same pipeline on a recorded file) for demos and repeatable testing | Gives the same label as the batch evaluator on INCLUDE test videos |
| D5 | Evaluation report: latency, FPS, live accuracy on new signers, failure analysis | Documented in `docs/` like Phase 1 |

---

## 2. Key research findings that shape the design

### 2.1 Landmark-based models are the right fit for real time
Keypoint pipelines (MediaPipe → small temporal model) are the standard choice for consumer-hardware sign recognition. Srivastava et al. (2024, in our references) use MediaPipe Holistic landmarks with an LSTM for continuous real-time ISL. SLRNet does the same for ASL and reports that the design suits consumer-grade hardware. Phase 1 measured all v2 models at **a few milliseconds per 48-frame sequence on the CPU** (see `reports/v2/v2_main/comparison_table.md`). The per-frame cost is dominated by MediaPipe, not by our model, so the classifier is no bottleneck.

### 2.2 Continuous recognition: the practical path is "isolated model + segmentation"
- **Online CSLR by sliding windows** (Zuo, Wei & Mak, EMNLP 2024): run an *isolated* recognizer over a sliding window on the live stream, then post-process to remove duplicate and background predictions. Their main lessons: (a) a small stride re-detects the same sign many times, so duplicates must be suppressed; (b) a fixed window catches the transition movements between signs (co-articulation), so the isolated model has to tolerate imperfect boundaries.
- **Boundary detection** (MHB, 2025) and **Begin-In-Out frame tagging** (2025) split continuous signing into sign segments first, then recognise each one. This is the same two-stage idea with a learned segmenter.
- **True CTC-based CSLR** needs sentence-level gloss annotations. INCLUDE only has isolated words, and the ISL sentence corpora are small (**ISL-CSLTR**: 700 videos, 100 sentences, 7 signers) or translation-oriented and very large (**iSign**, ACL Findings 2024: 118k video–sentence pairs). Training CSLR on them is a separate research project, outside a semester Phase 2.

**Conclusion:** use our Phase 1 isolated model inside a segmentation and sliding-window decoder. This is exactly the "sequential sign output" the proposal asks for. True CTC-based CSLR stays as a stretch goal or future work.

### 2.3 Training clips tell us the live window size
INCLUDE clips average **≈ 63 frames (≈ 2.5 s at 25 fps)**, range 39–123 frames, and each is resampled to 48 frames in training. A live sign window should therefore cover roughly **1.5–3 s** of frames, resampled to 48, so the live input matches the training input.

### 2.4 Tooling constraints
- **MediaPipe on Python 3.14:** Google's setup page lists 3.9–3.14, but third-party checks and GitHub issues report missing Windows wheels for newer Pythons. Our laptop runs Python 3.14.2. **Already set up:** a separate Python 3.12 environment at `D:\isl_envs\rt312`, outside the Drive-synced folder, with MediaPipe 0.10.21 (the version that produced the training data). Exact lock: `requirements-rt.txt`. Training stays in the existing environment; PyTorch would be added to the 3.12 env for live inference.
- **Browser webcam:** `streamlit-webrtc` streams webcam frames into Python callbacks and is the common way to do real-time CV in Streamlit. Browsers only allow camera access in a secure context: `localhost` qualifies, but a hosted demo needs HTTPS and possibly a STUN/TURN server. **Plan:** run locally (localhost), with an OpenCV desktop fallback (`cv2.VideoCapture`) if WebRTC causes trouble.
- **Handedness and mirroring (critical detail):** training landmarks came from *unmirrored* camera frames, with left/right slots taken from MediaPipe's handedness output. A selfie-view webcam is usually mirrored for display. The pipeline must run MediaPipe on the **unmirrored** frame and mirror only the displayed image. Otherwise left and right hands swap, which changes the meaning of many signs.
- **Same extractor settings as training:** HandLandmarker, `num_hands=2`, detection, presence and tracking confidence 0.3, VIDEO/LIVE_STREAM mode. The central-crop fallback was designed for INCLUDE's camera framing. It can stay as an option, but is probably unnecessary for a close-up webcam (we'll measure this).

---

## 3. Proposed architecture

```
 Webcam (streamlit-webrtc / OpenCV)
        │  BGR frames ~25-30 fps (unmirrored for inference, mirrored only for display)
        ▼
 MediaPipe HandLandmarker (VIDEO mode, 2 hands, conf 0.3)  ──►  (2, 21, 3) + presence flags per frame
        ▼
 Ring buffer (last ~4 s of frames)  +  short-gap filling (same rule as training, ≤ 6 frames)
        ▼
 Segmenter  ───────────────────────────────────────────────────────────────┐
   • Mode A "sign-by-sign" (default): start when hands appear and motion   │
     energy rises; end when hands rest or leave for N frames                │
   • Mode B "continuous": sliding window 2.0 s, stride 0.25 s               │
        ▼                                                                   │
 Resample segment to 48 frames → FeatureBuilderV2 (train-fitted stats from  │
 the checkpoint) → Phase 1 model (or the validation-chosen ensemble)        │
        ▼                                                                   │
 Decoder: confidence threshold + temporal smoothing (majority over k       │
 windows) + duplicate suppression + "no-sign" rejection                     │
        ▼                                                                   │
 Transcript builder (gloss list → readable text; undo / clear)  ◄──────────┘
        ▼
 Streamlit dashboard
```

**Shared code with Phase 1:** `src/data/features_v2.py` (same feature builder object, stored in each checkpoint), `src/models/sequence_models.py`, and the class list stored in the checkpoint. New code goes in `src/realtime/` (capture, landmarker wrapper, buffer, segmenter, decoder) and `app/` (Streamlit pages).

### 3.1 A "no-sign" (background) class
A live stream contains long stretches of *no* signing: resting hands, adjusting posture, transitions. Today's 262-class model must pick a sign for every window. Planned approach:
1. Collect background windows from the INCLUDE clips themselves: the leading and trailing frames before and after the sign. These are free labels.
2. Add short team recordings of idle and transition movement.
3. Either train a 263rd "background" class, or a separate small binary sign/no-sign detector, plus confidence-threshold rejection. We'd pick between them on validation data, the same way as in Phase 1.

### 3.2 Vocabulary filter (practical accuracy lever)
262 classes is a hard open-vocabulary live task. The dashboard will let the user restrict predictions to one or more **categories** (e.g. Greetings, Days and Time) by masking logits. This is a common and honest way to raise live accuracy for demos, and it would be reported separately from the full 262-class number.

---

## 4. Dashboard design (Streamlit, multipage)

| Page | Contents |
|---|---|
| **Live Recognition** | Webcam with landmark overlay · current top-5 predictions with confidence bars · per-frame attention weights (the attention models expose them) · running transcript with undo/clear · FPS and latency readouts · segmentation mode toggle (sign-by-sign / continuous) · category vocabulary filter · confidence threshold slider |
| **Video Upload** | Upload a clip → same pipeline offline → timeline of detected signs with confidence; a repeatable demo that needs no live signer |
| **Model Comparison** | Phase 1 tables and figures (accuracy, macro-F1, latency, ablation), per-class accuracy explorer, confusion pairs |
| **Dataset Explorer** | Classes per category, samples per class, an animated landmark skeleton playback of any training sample |
| **Session Log** | Every prediction with timestamp/confidence, exportable to CSV for the Phase 2 evaluation report |

Optional add-ons, each behind a toggle: text-to-speech of the transcript, and a gloss-to-sentence rewriter. ISL gloss order differs from English, so a small language model can turn "ME GO SCHOOL TOMORROW" into "I will go to school tomorrow". That would be off by default and clearly labeled as post-processing.

---

## 5. Implementation plan (milestones)

| Step | Work | Output |
|---|---|---|
| P2.1 | ✅ **Done during the Phase 1 reproducibility work:** Python 3.12 env (`D:\isl_envs\rt312`, `requirements-rt.txt`), extractor ported to `src/extraction/hand_landmarks.py`, parity on 24 videos: 98.5 % flag agreement, median coordinate difference 6×10⁻⁵, 98.3 % identical model predictions | Live features proven equivalent to the training features |
| P2.2 | Offline stream simulator: concatenate held-out test clips (with background gaps) into long streams; implement the segmenter and decoder; tune thresholds on **validation** streams only | Sign error rate and segmentation F1 on test streams |
| P2.3 | Background / no-sign handling (section 3.1), chosen on validation | Lower false-positive rate during idle periods |
| P2.4 | Live capture loop (OpenCV), then `streamlit-webrtc` integration; mirroring handled correctly | Live demo at ≥ 15 FPS |
| P2.5 | Dashboard pages (section 4) | `streamlit run app/Home.py` |
| P2.6 | Evaluation: latency/FPS profiling; small consented recording session with teammates as **new signers** (e.g. 20 signs × 3 people × 3 repetitions) | Phase 2 evaluation report |
| P2.7 | Docs: user guide, architecture, results, limitations; README update | Reproducible Phase 2 |

---

## 6. How Phase 2 will be evaluated (keeping the Phase 1 rigour)

1. **Simulated continuous streams** built only from the locked test clips. Signs are concatenated with random idle gaps, so the ground-truth sequence is known exactly. Metrics: sign error rate (insertions + deletions + substitutions ÷ reference length, the WER-style metric used in CSLR), segmentation precision/recall, and latency from the end of a sign to the output.
2. **Live new-signer test:** INCLUDE has no signer IDs, so Phase 1 could not measure signer independence. Recording teammates gives the first real out-of-distribution number. It will likely be lower than the Phase 1 test accuracy, and we'd report it honestly.
3. **System metrics:** FPS, per-stage latency (capture, MediaPipe, model, UI), CPU and GPU utilisation.

---

## 7. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Domain shift (webcam distance, angle, lighting, new signers) | v2 features are already translation/scale-normalised; augmentation covers rotation/scale/shift and dropped detections; optional light fine-tuning on consented team recordings (kept separate from the INCLUDE test set) |
| Left/right swap from mirroring | Inference on unmirrored frames + a unit test with a known one-handed sign |
| MediaPipe version differences change the landmark distribution | P2.1 parity test; pin the MediaPipe version in `requirements-rt.txt` |
| Python 3.14 has no MediaPipe wheel | Separate 3.12 venv (decided up front) |
| False detections between signs | Background class + confidence threshold + smoothing (sections 3.1, 2.2) |
| 262-way live confusion | Category vocabulary filter; top-5 display |

---

## 8. Decisions needed from the team before starting

1. **UI stack:** Streamlit + `streamlit-webrtc` as the proposal states (recommended), or a FastAPI + web front end (more work, more control)?
2. **Continuous approach:** segmentation + sliding window with the Phase 1 model (recommended), keeping CTC-based CSLR as optional future work?
3. **Team recordings:** can 2–3 teammates record short consented clips for the new-signer test and background class? The recordings stay local and out of git.
4. **Optional extras:** include the gloss-to-sentence rewriter and/or text-to-speech toggles?
5. **Pose landmarks** (MediaPipe Holistic: body/face context) would likely help ambiguous signs, but they require re-extracting all 4,257 videos (reading the ~56 GB of extracted videos from Drive) and retraining. Recommendation: **not now**; revisit after the Phase 2 baseline works.

---

## Sources
- Zuo, Wei & Mak, *Towards Online Continuous Sign Language Recognition and Translation*, EMNLP 2024 — https://aclanthology.org/2024.emnlp-main.619.pdf · https://arxiv.org/html/2401.05336v2
- *MHB: Multimodal Handshape-aware Boundary Detection for CSLR* (2025) — https://arxiv.org/pdf/2511.19907
- Transformer-based sign segmentation with Begin-In-Out tagging (2025) — https://arxiv.org/abs/2504.08593v1
- Sign-Lookup / sign spotting with sliding windows — https://arxiv.org/pdf/2108.04229v1
- Joshi et al., *iSign: A Benchmark for Indian Sign Language Processing*, ACL Findings 2024 — https://arxiv.org/html/2407.05404 · https://aclanthology.org/2024.findings-acl.643.pdf
- *ISL-CSLTR* dataset (Mendeley Data) — https://data.mendeley.com/datasets/kcmpdxky7p/1
- ISLTranslate (2023) — https://arxiv.org/pdf/2307.05440
- SLRNet (MediaPipe Holistic + LSTM, consumer hardware) — https://arxiv.org/pdf/2506.11154v1
- Srivastava et al., *Continuous SLR using MediaPipe Holistic* (2024) — https://arxiv.org/abs/2411.04517
- streamlit-webrtc — https://pypi.org/project/streamlit-webrtc · tutorial: https://dev.to/whitphx/build-a-web-based-real-time-computer-vision-app-with-streamlit-57l2
- MediaPipe Python setup / version support — https://developers.google.cn/edge/mediapipe/solutions/setup_python · https://pypi.org/project/mediapipe · https://github.com/google-ai-edge/mediapipe/issues/5708
