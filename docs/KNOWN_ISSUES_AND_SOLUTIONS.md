# Known issues and solutions (Phase 2, 2026-11-24)

This document answers three questions:

1. What did not work in the first version of SignBridge, and why?
2. What was fixed, and what is the evidence?
3. What cannot be fixed with the current data, and what would fix it?

All numbers come from files in `reports/` and can be reproduced (section 5).

---

## 1. Status at a glance

| Area | Status | Evidence |
|---|---|---|
| Recognising INCLUDE signs (held-out test clips, 262 words) | ✅ **Works well** | 96.4 % test accuracy (v3 ensemble); 98.1 % on the signs it accepts |
| Live page with demo videos (held-out INCLUDE clips) | ✅ **Fixed** | 8/10 correct at 25 fps, 9/10 at 8 fps through the real WebSocket path; verified in the browser |
| Slow or stuck "redo" of demo videos | ✅ **Fixed** | Monotonic clock + flush; regression test `test_live_session_survives_video_loop` |
| Same word repeated ("WE WE"), merged signs, slow answers | ✅ **Fixed** | Stream logic now in seconds, not frames; test `test_segmenter_is_frame_rate_independent` |
| Only hand dots in Dictionary / Converse | ✅ **Fixed** | Human avatar (head, face, torso, arms, hands) driven by the recorded body pose, drawn in true proportions |
| Camera framing / distance sensitivity | ✅ **Improved** | v3 body-relative features: invariant to zoom and shift (difference 3·10⁻⁶) |
| Rejecting words the model does not know | ✅ **Improved** | Unknown words from new signers rejected 94.8 % (was 63.6 %) |
| Recognising **known words from new signers** (other people, other places) | ❌ **Not solved** | 0–1 % top-1 on 26 web signers; see section 3.1 |
| **Natural continuous sentences** from a new signer (ISLVT) | ❌ **Not solved** | 0 % word recall; see section 3.2 |
| Facial expressions, mouthing, fingerspelling | ❌ Not modelled | Section 3.3 |

---

## 2. Problems that were reported and fixed

### 2.1 "Live signer is not working properly" / "WE WE" / slow answers

**Cause.** All stream settings were counted in *frames*: window length, idle frames needed to end a sign, minimum sign length. Training clips run at 25 fps, but the live page analysed about 11 frames per second. So:

* a "60-frame window" lasted 5.5 s instead of 2.4 s;
* consecutive signs merged into one long segment;
* the decoder repeated the same word ("WE WE");
* answers came several seconds late.

**Fix.**

* `src/realtime/stream.py` now works in **seconds**: window 2.4 s, end-of-sign pause 0.48 s, minimum sign 0.64 s.
* Hand speed is measured in **shoulder widths per second**.
* The browser sends each frame's capture time (`LMK2` frames), so the result no longer depends on the laptop's speed.
* Settings were re-tuned on validation streams only.

**Evidence.**

* Test streams with pauses: sign error rate **16.7 % → 11.7 %**.
* Precision on those streams rose from 91.4 % to 97.7 %.
* End-to-end live check: the same results at 25 fps and at 8 fps (`reports/phase2/e2e_live_check_sign.json`).

### 2.2 "People can't understand only hand dots": add a human avatar

**Fix.** `app/web/src/lib/skeleton.ts → drawAvatar` draws a person: head with eyes and mouth, neck, shirt torso, upper arms, forearms, and filled hands with fingers. It is driven by the 33 MediaPipe body points and the 2 × 21 hand points of a real training recording.

The first version looked stretched (narrow shoulders, long neck). MediaPipe normalises x by the image width and y by the image height, and INCLUDE videos are 1920 × 1080. Frames are now converted to true proportions (`withAspect`) before drawing.

The hands are drawn 1.6× larger so that handshapes are readable; the caption says so. The same avatar is used on the Dictionary page and for text → sign on the Converse page.

### 2.3 Demo videos: "Not sure", wrong answers, slow to redo

Three separate causes:

1. **All demo videos were new-signer sentence videos (ISLVT).**
   * Different signers, a different region, and full sentences: the hardest case, which the model cannot handle yet (section 3).
   * **Fix:** the demo list now starts with **held-out INCLUDE test clips** (never used for training or tuning). They are played straight from the dataset folder; nothing is copied.
   * ISLVT clips are still offered, clearly labelled as a known limitation. The page shows the **expected words** next to the output.
2. **Looping videos stalled the recogniser.**
   * When a looping video restarted, its clock jumped from the end back to 0.
   * The time-based segmenter then saw negative durations, so a sign could not finish until the clock passed the old end time again: a whole clip later.
   * **Fix:**
     * The session keeps a monotonic clock, and the open sign is classified ("flushed") when the clock jumps back or the video ends.
     * Demos play once; a **Play again** button replays them in the same session.
3. **Frames were skipped on slow machines and in background tabs.**
   * Videos played in real time, so when analysis was slower, parts of the sign were never seen. In one test, 3 frames of a 2.9 s clip were analysed.
   * **Fix:** demo videos are now **stepped**:
     1. analyse the frame;
     2. wait for the answer;
     3. seek 1/15 s ahead.

     This never runs faster than real time. The same clip now gets 44 analysed frames, and a slow laptop simply shows it in slow motion.

**Evidence:**

* Browser test: "thick" recognised at 100 % confidence, and again after **Play again**.
* WebSocket end-to-end check: **8/10** held-out clips correct at 25 fps, **9/10** at 8 fps.
* The misses are close calls:
  * *loud* answered "Not sure", with *loud* in its top 5;
  * *dress* answered *clothing* at 25 fps. These are related signs; the 8 fps run got *dress* right.

### 2.4 "Live camera answers some signs and not others"

| Cause | Fixed? | What was done / what to do |
|---|---|---|
| Hand position was measured relative to the **image**, so it changed with camera distance, framing and the signer's height | ✅ | **v3 features**: hand position relative to the **shoulders** (origin at the shoulder midpoint, unit = shoulder width), hand-to-face distance, elbow/arm angles, from MediaPipe Pose |
| Frame-rate dependence | ✅ | Section 2.1 |
| The live pose detector differs from the one used for training | ✅ checked | Training pose came from the AI4Bharat MediaPipe keypoints. The live MediaPipe PoseLandmarker agrees within **0.024 shoulder widths** and gave **identical predictions on 12/12 clips** (`reports/phase2/pose_parity.json`) |
| The person signs differently from the INCLUDE signers (style, regional variant) | ❌ | Section 3.1. Use **Teach a sign** for the words you need |
| Signs that differ mainly in facial expression or mouthing | ❌ | Section 3.3 |
| Poor framing | user | Upper body and both shoulders visible, front light, about 1.5–2 m from the camera, plain background. The **Signer guidance** card checks body and hand size |

---

## 3. What cannot be fixed now, and the solutions

### 3.1 New signers (the main open problem)

**Measured** (`reports/phase2/newsigner_eval_v3.json`, CC BY 4.0 clips from 26 signers):

| Test | v2 (hands only) | v3 (hands + body) |
|---|---:|---:|
| Known words *doctor* / *hot*, cropped clips: top-1 | 4.8 % | 0 % |
| Same words, uncropped "Raw" clips: top-1 | n/a | 1.0 % |
| Unknown words correctly rejected | 63.6 % | **94.8 %** |
| Known-vs-unknown AUROC | 0.73 | **0.85** |
| Teach 6 new words from 3 other signers (6-way) | 87.0 % | 84.7 % |

**Why this cannot be fixed by tuning:**

* **INCLUDE comes from a small group of signers at one school.** It has no signer IDs, so the Phase 1 split certainly shares signers between train and test. The 96 % accuracy therefore means "recognises these signers", not "recognises anyone".
* **Regional and personal variation.** ISL is not standardised across India: the same word can be signed differently in Chennai (INCLUDE), Maharashtra (ISLVT) or elsewhere. Some web-clip words may simply be a different sign. This could not be checked without a native signer.
* **v3 removed the camera-framing problem** (section 2.4), yet accuracy on new signers did not rise. So framing was not the limiting factor; the variation between signers is. v3 does make the system **safer**: it says "Not sure" instead of guessing (94.8 % of unknown words rejected).

**Solutions, from cheapest to most effective:**

1. **Teach a sign (available now).** 3 examples of a word reach 85–92 % (`fewshot_openset_v3.json`: 82.9 / 92.0 / 93.9 % with 1 / 3 / 5 examples, 50-way). Each user can add their own versions without retraining.
2. **Record a small multi-signer set** (about 2 days of team effort):
   * 8–10 people × the 50 most useful words × 3 repetitions, using the Teach page or a phone;
   * use it for a **signer-independent** test split, and for fine-tuning.
   * This is the single most valuable next step.
3. **Pre-train on larger ISL data:** iSign (ACL 2024), CISLR (EMNLP 2022), ISL-CSLTR. Pose-based pre-training such as SignBERT+ or Uni-Sign style models.
4. **Signer-normalisation augmentations:** arm-length and handedness mirroring, speed perturbation. These are already partly in place (body-size jitter) and could be extended.

### 3.2 Natural continuous sentences

* The model was trained on **isolated** words. In real sentences, signs blend into each other (co-articulation) and there are no pauses.
* The continuous decoder works on concatenated isolated clips: sign error rate **12.9 %** back-to-back.
* It fails on real sentences from a new signer: **0 %** ISLVT word recall, also because of section 3.1.

**Solution:** sentence-level training with a CTC loss, as in continuous sign language recognition, on ISL-CSLTR or iSign sentences, starting from the current encoder. This is a project of its own (several weeks).

### 3.3 Not modelled: face, mouth, fingerspelling

* Facial expressions and mouthing carry meaning in ISL (questions, negation, some word pairs). The pose model gives only 5 coarse face points.
  * **Solution:** add MediaPipe Face Landmarker (blendshapes) as a third stream.
* Fingerspelling (names, new words) is not in INCLUDE.
  * **Solution:** a separate letter recogniser on single-hand shapes, combined with the word model.

### 3.4 Smaller technical limits

| Limit | Impact | Workaround / solution |
|---|---|---|
| The browser's hand tracker matches the Python one in 86.7 % of frames (hand present / absent) | Small accuracy loss in the default *In browser* mode | Choose *On server* for exact parity (slower, about 10 FPS) |
| **Webcam** mode cannot be stepped like demo videos; in a background tab the browser throttles it | Missed frames if the tab is hidden | Keep the SignBridge tab in the foreground while signing |
| Some INCLUDE videos are truncated (5–9 frames) | Those clips are unrecognisable | Excluded from demos (≥ 30 frames); a dataset issue, documented |
| The *CNN-BiLSTM-Attention* CPU latency measured 126 ms (others 5–18 ms) | Only a measurement on a busy laptop | Not used in the live bundle |
| Licence of INCLUDE-derived files (model, exemplar skeletons): reported as CC BY-NC-SA 4.0, not verified | Do not publish publicly | Releases are **private** to the repository |

---

## 4. What the user should expect today

* **Works:** the 262 INCLUDE words, signed clearly with the upper body in view. Held-out INCLUDE demo clips are recognised about 9 times out of 10.
* **Works with setup:** words taught on the **Teach** page by the person who will use them (3 examples each).
* **Does not work yet:** arbitrary people signing arbitrary sentences. The system answers *Not sure* rather than inventing words, which is the intended safe behaviour.

## 5. Reproducing every number here

```powershell
python scripts/reproduce_phase2.py --skip-extract                             # evaluations + bundle (training env)
D:\isl_envs\rt312\Scripts\python scripts/pose_parity_check.py --n 12          # live pose vs training pose
D:\isl_envs\rt312\Scripts\python scripts/e2e_live_check.py --fps 25 8         # demo videos through /ws/live
D:\isl_envs\rt312\Scripts\python -m pytest tests/test_realtime.py -q          # includes the loop/flush regression test
```
