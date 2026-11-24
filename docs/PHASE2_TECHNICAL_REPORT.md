# Phase 2 — Real-Time Sign Recognition System: Technical Report

**Project:** Real-Time and Continuous Sign Language Recognition (RVCE, EL III Semester, ANN & DL)
**Date:** 2026-11-22, updated 2026-11-24 (v3 body-relative model, live fixes, avatar) · **Status:** implemented, evaluated, documented.
**What works / what does not, with solutions:** `docs/KNOWN_ISSUES_AND_SOLUTIONS.md`.
**Builds on:** the corrected Phase 1 v2 pipeline (`docs/PHASE1_AUDIT_AND_CORRECTIONS.md`).
**How to run it:** `docs/PHASE2_USER_GUIDE.md`.

---

## 1. Summary

Phase 2 delivers **SignBridge**, a working real-time ISL recognition system:

* **Live recognition from a webcam** (or a demo video), in two modes: *sign-by-sign* (motion/pause segmentation) and *continuous* (sliding-window decoding).
* **Recognised signs become an English sentence**, which can be spoken aloud. An optional Claude rewrite produces more fluent sentences.
* **A web UI with seven pages:** Live, Converse, Teach a sign, Video, Insights, Dictionary, About. It is built on a FastAPI + React stack instead of Streamlit (section 3).
* **Six novelty features** (section 4). Each is backed by recent research and, where measurable, evaluated quantitatively.
* **A full evaluation:**
  * continuous streams built from held-out test clips;
  * open-set rejection and few-shot learning with held-out classes;
  * **new signers** from openly licensed (CC BY 4.0) web videos.

### Update 2026-11-24: v3 model and live-system fixes

* **v3 features (`src/data/features_v3.py`):** hands relative to the **body**. Origin at the shoulder midpoint, unit = shoulder width, plus wrist-to-nose vectors, elbow and arm angles, and their velocities (395-D). The 33-point pose comes from the AI4Bharat MediaPipe keypoints on Drive (`scripts/build_pose_cache.py`); live, from MediaPipe PoseLandmarker.
  * **Live pose parity:** 0.024 shoulder widths mean difference; identical predictions on 12/12 clips (`scripts/pose_parity_check.py`).
  * **Results:** six models × 3 seeds, all improved by 1.5–2.6 pp (CNN 96.7 %, ensemble 96.45 %).
* **Time-based streaming (`src/realtime/stream.py`):** all windows and pauses are in seconds, and the browser sends capture timestamps. This fixed merged signs and repeated words ("WE WE") at live frame rates.
  * Re-tuned on validation streams: sign error rate 11.7 % with pauses (was 16.7 %), 12.9 % back-to-back (was 15.4 %).
* **Demo videos:**
  * Held-out INCLUDE test clips were added, with the expected answer shown.
  * Videos are stepped frame by frame, so none are skipped on slow machines.
  * A monotonic clock and a flush at the end replace looping, which used to stall the segmenter.
  * Through the real WebSocket path: 8/10 correct at 25 fps, 9/10 at 8 fps (`scripts/e2e_live_check.py`).
* **Avatar:** a human figure driven by the recorded body and hand landmarks, drawn in true 16:9 proportions (Dictionary, Converse).
* **New signers:** still unsolved. Known words 0–1 % top-1, but unknown words are now rejected 94.8 % of the time (was 63.6 %). Analysis and solutions: `docs/KNOWN_ISSUES_AND_SOLUTIONS.md` §3.

The tables below show the original v2 results; the v3 values are in `reports/phase2/*_v3.json` and in the README.

### Headline results

| What | Result |
|---|---|
| Live bundle (validation-selected ensemble MLP + CNN-LSTM), isolated INCLUDE test signs | 94.98 % accuracy (logit averaging); calibrated confidence ECE 10.4 % → **2.4 %** |
| Confidence gate on INCLUDE test | accepts 95.1 %, accuracy on accepted **97.4 %** |
| Continuous signing, held-out test streams, sliding decoder, **no pauses** | sign error rate **15.4 %** (precision 94.1 %, recall 85.8 %) |
| Sign-by-sign mode, test streams **with pauses** | sign error rate 16.7 % |
| Teach a new sign (few-shot, no retraining), 50 never-seen INCLUDE signs | **77.8 % / 89.3 % / 92.1 %** with 1 / 3 / 5 examples |
| Teach new signs from **new signers** (web videos, 6 words, 18 held-out signers) | **79.2 % / 87.0 % / 89.7 %** with 1 / 3 / 5 enrolling signers |
| Unseen-sign rejection (held-out INCLUDE classes) | AUROC **0.924** (max-probability), 60 % of unknown signs rejected at 96 % acceptance of known signs |
| Model latency (CPU, per sign) | 12 ms prediction, 34 ms with explanation |
| **Known words from new signers** (web videos) | **4.8 % top-1**: the system does **not** yet generalise to new signers / recording setups (section 6.4) |

The last row is the most important *honest* finding of Phase 2. It confirms the limitation stated in Phase 1: INCLUDE accuracy is measured on a random split that cannot be checked for signer overlap, so it does not carry over to new signers and recording setups. Section 7 explains the cause and the proposed fix, which is body-relative pose features, already available on Drive for all INCLUDE videos.

---

## 2. Architecture

```
Browser (React)                                   Server (FastAPI, Python 3.12)
──────────────────────────────────────            ─────────────────────────────────────────────────
camera / demo video ──► MediaPipe Tasks (WASM/GPU) ─ "LMK1"+128 float32 ─►┐
   │  (or JPEG frames, "server" engine) ───────────────────────────────────►┤ MediaPipe 0.10.21 (server engine)
   │                                                                        ▼
   │                                           LiveSession (one per WebSocket)
   │                                             ├─ QualityMonitor  → signer guidance
   │                                             ├─ SignSegmenter / SlidingDecoder (tuned on val streams)
   │                                             └─ Recognizer
   │                                                  ├─ ModelBundle: resample 48 → gap-fill → FeatureBuilderV2
   │                                                  │   → MLP + CNN-LSTM (logit average) / T  (temperature)
   │                                                  ├─ open-set gate (calibrated max-probability)
   │                                                  ├─ PrototypeMemory (custom signs, few-shot)
   │                                                  └─ explain(): gradient × input saliency
   ◄──────────────── JSON per frame: hands, state, sign event, top-5, explanation, transcript, sentence, timing
```

| Component | File |
|---|---|
| Deployable model bundle (members, calibration, prototypes, exemplars, stream & few-shot settings) | `models/live_bundle/` built by `scripts/export_live_bundle.py`; loaded by `src/realtime/bundle.py` |
| Segmenter, sliding decoder, signer guidance, edit distance | `src/realtime/stream.py` |
| Recognition policy + live session | `src/realtime/session.py` |
| Few-shot custom-sign memory | `src/realtime/memory.py` |
| Gloss → English, text → sign | `src/realtime/language.py` |
| MediaPipe extractor (training-identical) | `src/extraction/hand_landmarks.py` |
| REST + WebSocket API, static UI hosting | `app/server/main.py` |
| Web UI (React 18 + TypeScript + Vite 6 + Tailwind CSS 4) | `app/web/src/` → built to `app/web/dist/` |

**One recognition path everywhere.** The live server, the video-upload endpoint and every offline evaluation script call the same `Recognizer` / `SignSegmenter` / `SlidingDecoder` classes. The numbers in this report therefore describe the code that runs live.

---

## 3. UI technology: why FastAPI + React instead of Streamlit

The proposal named Streamlit. On request, a stronger stack was chosen and documented here.

| Requirement | Streamlit | FastAPI + React (chosen) |
|---|---|---|
| Per-frame webcam loop | Script re-runs on interaction; webcam needs the third-party `streamlit-webrtc` component, plus STUN/HTTPS when not on localhost | A native WebSocket with a back-pressure loop (the next frame is sent only after the previous result arrives) |
| Run hand tracking in the browser (fast, private) | Not practical | MediaPipe Tasks for Web (WebAssembly + GPU); only 512-byte landmark frames leave the page |
| Custom, accessible UI (animated skeletons, timelines, explanation overlays) | Limited to Streamlit widgets | Full control: React components, Tailwind design system, ARIA labels, keyboard focus, responsive layout |
| Teammates without Node.js | Python only | The built UI (`app/web/dist`) is committed and served by FastAPI, so running it needs Python only |
| Testability | UI logic tied to reruns | API tested with FastAPI `TestClient`; UI type-checked with TypeScript `strict` |

**Two hand-tracking engines** (selectable on the Live page):
* **In browser (default):** fastest, and video never leaves the page. Parity with the training extractor on a demo clip: hand-presence agreement **86.7 %**, mean landmark difference **0.0053** (normalised image units). It uses the same model and library version, but with no crop fallback, GPU numerics and 640 px input.
* **On server:** exact training parity (MediaPipe 0.10.21 in Python, re-extraction parity 98.5 % / 6×10⁻⁵, 98.3 % identical predictions; Phase 1 audit). On this laptop's CPU, MediaPipe needs about **96 ms per frame** (≈ 10 FPS), measured with `HandLandmarker` at `num_hands = 2`. Windows Python MediaPipe has no GPU delegate.

The built-in preview browser used during development throttles rendering to about 4 frames/s even when idle, so real frame rates must be read in a normal Chrome/Edge window. The UI shows a live "hand tracking X ms/frame" readout for exactly this check.

---

## 4. Novelty features (research-backed)

The proposal had no explicit novelty. These were chosen because they (a) address known open problems in sign-language recognition, (b) integrate with the Phase 1 model without retraining, and (c) can be evaluated.

### N1 — Trustworthy output: calibrated confidence + "I'm not sure"
* **Problem:** a closed-set classifier always outputs one of 262 signs, even for an unknown sign or a transition movement. In assistive communication a confident wrong word is worse than no word.
* **Method:**
  * Temperature scaling of the ensemble logits, fitted on validation (Guo et al., 2017).
  * An open-set gate whose threshold keeps 95 % of validation samples.
  * The gate's score was **selected by experiment.** Calibrated max-probability (AUROC 0.924 / 0.922) beat the popular energy score (0.878) on held-out classes, so energy is not used in the live gate. This is consistent with reports that score rankings depend on the setting (OOD/open-set literature, 2024–25).
* **Result:**
  * Test ECE falls from 10.4 % to 2.4 %.
  * On INCLUDE, the gate keeps 95 % of signs at 97.4 % accuracy.
  * 60 % of never-seen signs are rejected while 96 % of known signs are accepted.
  * On new-signer web videos, 64 % of unknown words are rejected (AUROC 0.73), so the gate is weaker under domain shift.

### N2 — Teach a sign: few-shot enrolment without retraining
* **Problem:** a fixed vocabulary can't cover personal, regional or new signs. Retraining needs data and a GPU.
* **Method:**
  * Prototypical-network enrolment (Snell et al., 2017; recent skeleton-based few-shot SLR, e.g. arXiv 2512.10562, 2603.09213).
  * Each recorded example is embedded by the frozen ensemble, and the sign's prototype is the normalised mean.
  * A custom sign overrides the model only if it is closer than the predicted class's own prototype (threshold and margin tuned on *tuning signers*, reported on *held-out signers*).
  * Only embeddings are stored, never video.
* **Results:**
  * INCLUDE held-out-class protocol, 3 splits × 50 classes: **77.8 / 89.3 / 92.1 %** 50-way accuracy with 1 / 3 / 5 shots.
  * Enrolling all 50 at once alongside the 212 base classes: base 90.1 %, new 86.1 % (harmonic mean 0.88).
  * New signers (CC BY 4.0 emergency dataset, 6 unseen words, 18 held-out signers): **79.2 / 87.0 / 89.7 %** 6-way with 1 / 3 / 5 enrolling signers.
  * Enrolment does not change accuracy on INCLUDE clips (89.2 % before and after).

### N3 — Explainable predictions
* **Problem:** users and evaluators cannot see *why* a sign was chosen. Skeleton-SLR papers visualise attention or joint importance only qualitatively (e.g. arXiv 2505.02304; CVPR 2025 VSNet).
* **Method:** gradient × input saliency of the predicted class with respect to the raw landmarks. It is reported per frame (a curve over the 48 frames) and per hand part (left/right × wrist, thumb, index, middle, ring, pinky), and is drawn as a joint heat overlay on the live skeleton.
* **Caveat:** gradient saliency is not guaranteed to be faithful. It is presented as a visual aid, not as proof.

### N4 — Two-way conversation
* **Problem:** most SLR systems are one-way (sign → text). Bidirectional systems such as "Beyond Words" (arXiv 2501.00765) argue for a complete accessibility loop.
* **Method:**
  * Text or speech from the hearing person (Web Speech API) is mapped to the 262-sign vocabulary (phrases, synonyms, plurals).
  * Each known word is shown as an animated hand skeleton of its most typical training clip: the clip closest to the class prototype.
  * Words without a sign are shown crossed out, not invented.

### N5 — Gloss → English + speech
* **Method:**
  * An offline rule builder (deduplication, greetings, copula insertion for the ISL *topic–comment* pattern, e.g. FAMILY BIG → "The family is big.", question words).
  * Optional **Claude** rewrite (`claude-opus-5-5`, low effort, server-side refusal fallback), in line with gloss-to-text work with LLMs (Gloss2Text, EMNLP Findings 2024). It is off unless `ISL_ENABLE_LLM=1`, sends only gloss words, and falls back to the rules on any error or refusal.
  * Browser speech synthesis reads the sentence aloud.

### N6 — Signer guidance + privacy by design
* **Real-time guidance:** hand visibility, distance to camera (hand size versus the 5th–95th percentile seen in training) and framing (hands near the border).
* **Privacy:** in the default engine, video never leaves the browser, and uploaded clips are deleted after analysis.

---

## 5. Continuous recognition (deliverable D2)

* **Decoders:**
  * The **sign-by-sign segmenter** opens a segment on hand presence plus wrist motion and closes it after idle frames.
  * The **sliding decoder** follows Zuo, Wei & Mak (EMNLP 2024): a fixed window, k-consecutive voting and duplicate suppression.
* **Evaluation design:**
  * Streams are concatenations of 8 real clips with landmarks extracted at full frame rate, so the ground truth is exact.
  * Two conditions: *with pauses* (0.5–1.2 s of empty frames between signs) and *back-to-back* (only the clips' own rest frames).
  * Settings were **grid-searched on validation streams** (119 INCLUDE validation clips) and reported once on **test streams** (240 INCLUDE test clips).
  * Sign error rate = (substitutions + deletions + insertions) / reference length, the metric used in continuous SLR.

| Decoder | Test streams with pauses | Test streams back-to-back |
|---|---|---|
| Sign-by-sign segmenter | **SER 16.7 %** (P 91.4 %, R 84.6 %) | SER 70.4 % (R 29.6 %): needs pauses, as designed |
| Sliding decoder | SER 17.9 % (P 89.0 %, R 87.5 %) | **SER 15.4 %** (P 94.1 %, R 85.8 %) |

* **Deployed settings:**
  * Segmenter: motion ≥ 0.002, ≥ 2 active frames to start, 12 idle frames to end, minimum 16 frames.
  * Sliding decoder: 60-frame window, stride 5, 3 consecutive agreeing windows, probability ≥ 0.8, cooldown 20 frames.
* **Isolated-clip accuracy at full frame rate:** 91.7 % on the 240 test clips, versus 95.0 % on the 48-frame cache. The difference comes from re-extraction on Windows versus the original Colab Linux extraction, plus 25 fps resampling.
* **Limitation:** INCLUDE validation provided only 119 clips (Drive streaming made full extraction take hours), and the segmenter's motion threshold sits at the edge of the grid.

---

## 6. Evaluation on new signers (web videos, CC BY 4.0)

Team recordings were not possible, so two openly licensed datasets were used:

* *Emergency words* (Mendeley, DOI 10.17632/2vfdm42337.1): 26 signers × 2 takes × 8 words.
* *ISLVT sentences* (Mendeley, DOI 10.17632/98mzk82wbb.1): a professional signer, continuous sentences.

Download and verification: `scripts/download_test_clips.py`. Attribution is in the UI's About page and in `data/manifests/test_clips_manifest.json`.

| Test | Result |
|---|---|
| 6.1 Known words *doctor*, *hot* from 26 new signers (262-way) | top-1 **4.8 %**, top-5 19.2 % |
| 6.2 Unknown words (accident, call, help, lose, pain, thief) rejected by the gate | 63.6 % (AUROC 0.73 vs known clips) |
| 6.3 Teach the 6 unknown words, enrolling signers ≠ test signers (18 held-out signers) | 1 / 3 / 5 signers: **79.2 / 87.0 / 89.7 %** |
| 6.4 ISLVT continuous sentences: in-vocabulary word recall | sliding 2.4 %, segmenter 2.4 % |
| 6.4b ISLVT, oracle check (best window per word) | correct word top-1 in 12 %, top-5 in 29 % |

### 6.5 Diagnosis
1. **Emergency "Cropped" clips are cropped around the signing hand.**
   * Median hand size is 0.32 of the frame, versus 0.06 in INCLUDE, and the hand sits off-centre.
   * Two hands appear in only 8 % of frames (62 % in INCLUDE).
   * The body and face context is gone, so the position cues the model learned are absent. Re-normalising scale and position does not recover accuracy.
   * These clips are a severe domain-shift test; the uncropped "Raw" versions would be fairer.
2. **ISLVT framing is similar to INCLUDE** (hand size 0.073 vs 0.059), yet recall is near zero even with oracle windowing.
   * So the issue is not decoding but recognition of a different signer, plus probable regional and lexical variation (ISLVT is from Maharashtra; INCLUDE was recorded at one Chennai school) and co-articulation in sentences.
3. **Hands-only features have no body reference.**
   * Many ISL signs are distinguished by *where* they are made relative to the face and chest.
   * v2 features encode hand position relative to the *image*, which changes with camera framing, distance and signer height.
4. **The Phase 1 split cannot be checked for signer overlap**, so 95 % reflects seen-signer performance.

**What already works under this shift:** the embeddings transfer well enough that **Teach mode reaches 87 % with 3 example signers**. Personal enrolment is therefore the practical mitigation available today.

---

## 7. Body-relative pose features (implemented 2026-11-24 as v3)

The plan below was carried out (section 1, "Update"). It improved INCLUDE accuracy, streaming and unknown-word rejection, but **not** recognition of known words from new signers. Framing was therefore not the limiting factor. The remaining gap is signer and regional variation, which needs multi-signer data (`docs/KNOWN_ISSUES_AND_SOLUTIONS.md` §3.1). The original plan:

Body-relative pose features. The AI4Bharat keypoints already extracted on Drive (`ISL_Sign_Recognition/AI4Bharat_Experiments/extracted_keypoints/ai4bharat_json/`, **4,284 videos, all completed**) contain 25 upper-body pose points plus both hands at full frame rate, so **no video re-extraction is needed**. Plan:

1. Align the keypoints with the canonical manifest, and build features relative to the shoulders and neck (translation and scale normalised by shoulder width) plus hand-to-face and hand-to-chest distances.
2. Retrain the Phase 1 model suite on the same splits, with signer-robust augmentation (scale and position jitter, frame-rate jitter).
3. In the live system, use MediaPipe Holistic (pose + hands), with a parity test against the AI4Bharat keypoints.
4. Re-run the new-signer evaluation using the emergency **Raw** clips, which are uncropped and fairer, plus ISLVT.

---

## 8. Testing and quality

* `tests/test_realtime.py` covers:
  * segmenter, sliding decoder (voting, deduplication, gate), edit distance, signer guidance;
  * gloss → English rules and LLM-off fallback, text → sign mapping, custom-sign persistence;
  * bundle prediction and explanation, and server endpoints (Phase 2 environment).
* **Phase 2 environment:** 30 passed. **Training environment:** 32 passed, 1 skipped (server test needs FastAPI).
* The UI is type-checked (TypeScript strict) and was exercised in a browser:
  * dictionary playback and text → sign;
  * the live loop on a demo video, with browser engine status "Signing…";
  * the parity check.
* A real webcam could not be tested in the development preview. **Please test the Live page in Chrome or Edge with a webcam** (user guide, section 4).

## 9. Limitations (honest list)

1. Poor generalisation to new signers (section 6), still present with v3. This is the main open problem; solutions are in `docs/KNOWN_ISSUES_AND_SOLUTIONS.md`.
2. The browser engine is only approximately equivalent to the training extractor (86.7 % presence agreement); use the server engine for exact parity.
3. On this laptop the server engine reaches about 10 FPS. Browser-engine speed depends on the user's GPU and was not measurable in the throttled preview.
4. Continuous evaluation uses concatenated isolated clips, not natural sentences. Natural sentences (ISLVT) currently fail (section 6.4).
5. Vocabulary is limited to 262 INCLUDE signs; there is no fingerspelling.
6. The licence of INCLUDE-derived artefacts (model bundle, exemplar skeletons) follows INCLUDE's terms (reported as CC BY-NC-SA 4.0, unverified). Keep releases private until confirmed.

## 10. References (Phase 2)
* Zuo, Wei & Mak, *Towards Online Continuous Sign Language Recognition and Translation*, EMNLP 2024. https://aclanthology.org/2024.emnlp-main.619.pdf
* Guo et al., *On Calibration of Modern Neural Networks*, ICML 2017 (temperature scaling).
* Liu et al., *Energy-based Out-of-distribution Detection*, NeurIPS 2020.
* Snell et al., *Prototypical Networks for Few-shot Learning*, NeurIPS 2017.
* Saad, *Data-Efficient ASL Recognition via Few-Shot Prototypical Networks*, arXiv 2512.10562 (2025). https://arxiv.org/abs/2512.10562v1
* Chamachot & Lertniphonphan, *Cross-lingual few-shot SLR with MediaPipe prototypes*, arXiv 2603.09213 (2026). https://arxiv.org/html/2603.09213
* *Beyond Words: AuralLLM and SignMST-C for Sign Language Production and Bidirectional Accessibility*, arXiv 2501.00765. https://arxiv.org/html/2501.00765v2
* Fayyazsanavi et al., *Gloss2Text: Sign Language Gloss translation using LLMs*, EMNLP Findings 2024. https://arxiv.org/abs/2407.01394
* GSP-MC (joint attention visualisation), arXiv 2505.02304; VSNet, CVPR 2025.
* Joshi et al., *iSign*, ACL Findings 2024; ISL-CSLTR (Mendeley); CISLR, EMNLP 2022.
* MediaPipe Tasks (Python and Web), Google AI Edge; streamlit-webrtc (for comparison).
