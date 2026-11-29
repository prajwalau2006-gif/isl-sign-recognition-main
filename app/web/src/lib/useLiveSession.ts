import { useCallback, useEffect, useRef, useState } from "react";
import type { LiveResult, SignEvent } from "./api";
import { getHandLandmarker, getPoseLandmarker, packFrame, poseToArray, toFrame, trackerDelegate } from "./handTracker";

export type Source = { kind: "camera" } | { kind: "video"; url: string; name: string };
export type Extraction = "browser" | "server";

/**
 * Camera (or demo video) -> hand landmarks -> WebSocket -> recognition results.
 *
 * extraction "browser" (default): MediaPipe runs in the page (WebAssembly/GPU) and only 512-byte
 *   landmark frames are sent: fastest, and video never leaves the browser.
 * extraction "server": JPEG frames are sent and MediaPipe runs in Python (fallback).
 * Frames are taken from the UNMIRRORED image (training convention); the camera preview is mirrored
 * with CSS only. Back-pressure: the next frame is sent only after the previous result arrives.
 */
export function useLiveSession(opts: { width?: number; jpegQuality?: number } = {}) {
  const width = opts.width ?? 640;
  const quality = opts.jpegQuality ?? 0.7;
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const wsRef = useRef<WebSocket | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const canvasRef = useRef<HTMLCanvasElement>(document.createElement("canvas"));
  const busy = useRef(false);
  const running = useRef(false);
  const extractionRef = useRef<Extraction>("browser");
  const lastVideoTime = useRef(-1);
  const usePose = useRef(false);
  const lastPose = useRef<Float32Array>(new Float32Array(66));
  const frameCount = useRef(0);
  const t0 = useRef(0);
  const modeRef = useRef<"sign" | "continuous">("sign");
  const sourceRef = useRef<Source>({ kind: "camera" });
  const resultWaiter = useRef<(() => void) | null>(null);   // resolves when the server answers a frame
  const DEMO_STEP_S = 1 / 15;   // demo videos are analysed at 15 frames per video-second
  const [result, setResult] = useState<LiveResult | null>(null);
  const [events, setEvents] = useState<SignEvent[]>([]);
  const [status, setStatus] = useState<"idle" | "connecting" | "live" | "ended" | "error">("idle");
  const [error, setError] = useState<string | null>(null);
  const [engine, setEngine] = useState<string>("");
  const [source, setSource] = useState<Source>({ kind: "camera" });
  const [detectMs, setDetectMs] = useState<number | null>(null);

  const sendFrame = useCallback(async (): Promise<boolean> => {
    const v = videoRef.current, ws = wsRef.current;
    if (!running.current || !v || !ws || ws.readyState !== WebSocket.OPEN || busy.current || v.readyState < 2) return false;
    if (v.currentTime === lastVideoTime.current) return false; // no new frame yet
    lastVideoTime.current = v.currentTime;
    busy.current = true;
    // Downscale once to `width` px: MediaPipe resizes internally anyway, and normalised landmark
    // coordinates do not depend on the input resolution, so this only saves GPU/CPU time.
    const c = canvasRef.current;
    const h = Math.round((v.videoHeight / v.videoWidth) * width) || 480;
    if (c.width !== width || c.height !== h) { c.width = width; c.height = h; }
    c.getContext("2d")!.drawImage(v, 0, 0, width, h);
    if (extractionRef.current === "browser") {
      const lm = await getHandLandmarker();
      const now = performance.now();
      const res = lm.detectForVideo(c, now);
      let frame = toFrame(res);
      if (usePose.current) {
        // the body moves slowly: refresh the pose every 2nd frame and reuse it in between
        if (frameCount.current++ % 2 === 0) lastPose.current = poseToArray((await getPoseLandmarker()).detectForVideo(c, now + 0.5));
        const full = new Float32Array(194);
        full.set(frame, 0);
        full.set(lastPose.current, 128);
        frame = full;
      }
      const dt = performance.now() - now;
      const st = ((window as any).__islStats ??= { n: 0, detectMs: 0 });
      st.n += 1;
      st.detectMs = st.detectMs * 0.9 + dt * 0.1;  // smoothed, shown in the UI and used for diagnostics
      setDetectMs(st.detectMs);
      // capture time from the video clock (seconds): stream logic on the server is time-based
      const tSec = sourceRef.current.kind === "video" ? v.currentTime : (now - t0.current) / 1000;
      ws.send(packFrame(frame, tSec));
      return true;
    }
    c.toBlob((blob) => {
      if (blob && ws.readyState === WebSocket.OPEN) blob.arrayBuffer().then((buf) => ws.send(buf));
      else { busy.current = false; resultWaiter.current?.(); }
    }, "image/jpeg", quality);
    return true;
  }, [width, quality]);

  // camera: analyse the newest frame whenever the previous result has arrived
  const tick = useCallback(() => {
    if (!running.current) return;
    sendFrame().catch((e) => { busy.current = false; setError(String(e)); });
    requestAnimationFrame(tick);
  }, [sendFrame]);

  const endVideo = useCallback(() => {
    if (!running.current) return;
    running.current = false;
    wsRef.current?.send(JSON.stringify({ type: "flush" }));  // classify the sign still in progress
    setStatus("ended");
  }, []);

  /**
   * Demo videos are STEPPED, not played: analyse the shown frame, wait for the server's answer, seek
   * DEMO_STEP_S ahead, repeat (never faster than real time). Unlike real-time playback this never
   * skips parts of a sign on a slow laptop or in a throttled background tab: a slow machine simply
   * shows the clip in slow motion. Timestamps are the video's own clock.
   */
  const runVideo = useCallback(async () => {
    const v = videoRef.current;
    if (!v) return;
    v.pause();
    const wall0 = performance.now(), vt0 = v.currentTime;
    try {
      while (running.current) {
        busy.current = false;
        lastVideoTime.current = -1;
        const answered = new Promise<void>((r) => { resultWaiter.current = r; });
        if (await sendFrame()) await answered;
        if (!running.current) return;
        const next = v.currentTime + DEMO_STEP_S;
        if (!(next < v.duration)) { endVideo(); return; }
        const ahead = (next - vt0) * 1000 - (performance.now() - wall0);
        if (ahead > 0) await new Promise((r) => setTimeout(r, ahead));
        const seeked = new Promise((r) => v.addEventListener("seeked", r, { once: true }));
        v.currentTime = next;
        await seeked;
      }
    } catch (e) { busy.current = false; setError(String(e)); }
  }, [sendFrame, endVideo]);

  const start = useCallback(
    async (mode: "sign" | "continuous", src: Source = { kind: "camera" }, extraction: Extraction = "browser") => {
      setError(null);
      setStatus("connecting");
      setSource(src);
      modeRef.current = mode;
      sourceRef.current = src;
      extractionRef.current = extraction;
      lastVideoTime.current = -1;
      frameCount.current = 0;
      t0.current = performance.now();
      try { usePose.current = !!(await fetch("/api/info").then((r) => r.json())).uses_pose; } catch { usePose.current = false; }
      try {
        const v = videoRef.current!;
        if (src.kind === "camera") {
          const stream = await navigator.mediaDevices.getUserMedia({
            video: { width: { ideal: 960 }, height: { ideal: 540 }, facingMode: "user" }, audio: false,
          });
          streamRef.current = stream;
          v.srcObject = stream;
        } else {
          v.srcObject = null;
          v.src = src.url;
          // play once: at the end the open sign is classified ("flush") and the user can replay.
          // (Looping made the video clock jump back, which used to stall the time-based segmenter.)
          v.loop = false;
        }
        v.muted = true;
        if (src.kind === "camera") await v.play();
        else await new Promise<void>((resolve, reject) => {
          if (v.readyState >= 2) return resolve();
          v.addEventListener("loadeddata", () => resolve(), { once: true });
          v.addEventListener("error", () => reject(new Error("could not load the demo video")), { once: true });
        });
        if (extraction === "browser") {
          await getHandLandmarker();
          if (usePose.current) await getPoseLandmarker();
          setEngine(`MediaPipe in browser (${trackerDelegate})${usePose.current ? " · hands + body" : ""}`);
        } else setEngine("MediaPipe on server");
        const proto = location.protocol === "https:" ? "wss" : "ws";
        const ws = new WebSocket(`${proto}://${location.host}/ws/live?mode=${mode}&extraction=${extraction}`);
        ws.binaryType = "arraybuffer";
        ws.onopen = () => {
          running.current = true;
          setStatus("live");
          if (src.kind === "video") runVideo(); else requestAnimationFrame(tick);
        };
        ws.onmessage = (m) => {
          const data = JSON.parse(m.data);
          if (data.ack === "flush") {
            busy.current = false;
            if (data.event) setEvents((e) => [data.event as SignEvent, ...e].slice(0, 50));
            setResult((r) => (r ? { ...r, state: "idle", event: data.event, transcript: data.transcript, sentence: data.sentence } : r));
            resultWaiter.current?.();
            return;
          }
          if (data.ack !== undefined) return;
          busy.current = false;
          if (!data.error) {
            setResult(data as LiveResult);
            if (data.event) setEvents((e) => [data.event as SignEvent, ...e].slice(0, 50));
          }
          const w = resultWaiter.current;
          resultWaiter.current = null;
          w?.();
        };
        ws.onerror = () => {
          setError("Connection to the recognition server failed. Is the backend running on port 8000?");
          setStatus("error");
        };
        ws.onclose = () => {
          running.current = false;
          resultWaiter.current?.();
          setStatus((s) => (s === "error" || s === "ended" ? s : "idle"));
        };
        wsRef.current = ws;
      } catch (e: any) {
        setError(e?.name === "NotAllowedError" ? "Camera permission was denied." : String(e?.message ?? e));
        setStatus("error");
      }
    },
    [tick, runVideo],
  );

  /** Replay the demo video in the same session (transcript kept; the server clock stays monotonic). */
  const replay = useCallback(async () => {
    const v = videoRef.current;
    if (!v || wsRef.current?.readyState !== WebSocket.OPEN) {
      await start(modeRef.current, sourceRef.current, extractionRef.current);
      return;
    }
    const seeked = new Promise((r) => v.addEventListener("seeked", r, { once: true }));
    v.currentTime = 0;
    await seeked;
    running.current = true;
    setStatus("live");
    runVideo();
  }, [runVideo, start]);

  const stop = useCallback(() => {
    running.current = false;
    resultWaiter.current?.();
    resultWaiter.current = null;
    wsRef.current?.close();
    wsRef.current = null;
    streamRef.current?.getTracks().forEach((t) => t.stop());
    streamRef.current = null;
    if (videoRef.current) { videoRef.current.pause(); videoRef.current.removeAttribute("src"); videoRef.current.srcObject = null; }
    busy.current = false;
    setStatus("idle");
  }, []);

  const send = useCallback((cmd: Record<string, unknown>) => {
    if (wsRef.current?.readyState === WebSocket.OPEN) wsRef.current.send(JSON.stringify(cmd));
  }, []);

  const appendManual = useCallback((label: string, confidence: number = 1.0) => {
    setResult((prev) => {
      if (!prev) return prev;
      const transcript = [...prev.transcript, { label, confidence, source: "model" as const, t: 0 }];
      return {
        ...prev,
        transcript,
        sentence: transcript.map((t) => t.label).join(" "),
      };
    });
  }, []);

  useEffect(() => () => stop(), [stop]);

  return { videoRef, result, events, status, error, engine, detectMs, source, start, stop, replay, send, appendManual, clearEvents: () => setEvents([]) };
}
