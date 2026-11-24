import { useEffect, useRef, type RefObject } from "react";
import type { LiveResult } from "../lib/api";
import { drawHands } from "../lib/skeleton";

/** Mirrored selfie video + landmark overlay + live status badges. */
export function CameraStage({ videoRef, result, status, jointHeat, mirror = true, engine }: {
  videoRef: RefObject<HTMLVideoElement>;
  result: LiveResult | null;
  status: string;
  jointHeat?: number[][];
  mirror?: boolean;      // selfie view for the camera; demo videos are shown as recorded
  engine?: string;
}) {
  const overlay = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const c = overlay.current, v = videoRef.current;
    if (!c || !v) return;
    c.width = c.clientWidth;
    c.height = c.clientHeight;
    drawHands(c.getContext("2d")!, result?.hands ?? [], { mirror, jointHeat, pose: result?.pose });
  }, [result, videoRef, jointHeat, mirror]);

  const signing = result?.state === "signing";
  return (
    <div className="relative aspect-video w-full overflow-hidden rounded-2xl bg-[#1a1a19]">
      <video ref={videoRef} className={`h-full w-full object-contain ${mirror ? "-scale-x-100" : ""}`} playsInline muted />
      <canvas ref={overlay} className="pointer-events-none absolute inset-0 h-full w-full" />
      {status !== "live" && status !== "ended" && (
        <div className="absolute inset-0 grid place-items-center text-center text-sm text-white/80">
          <div>
            <div className="text-4xl">🤟</div>
            <p className="mt-2">{status === "connecting" ? "Connecting to camera and server…" : "Press Start to begin recognising signs"}</p>
          </div>
        </div>
      )}
      {(status === "live" || status === "ended") && result && (
        <>
          <div className="absolute left-3 top-3 flex gap-2">
            <span className={`chip ${signing ? "bg-accent text-white" : "bg-white/90 text-ink"}`}>
              <span className={`h-2 w-2 rounded-full ${signing ? "animate-pulse bg-white" : "bg-good"}`} />
              {result.mode === "continuous" ? "Continuous" : signing ? "Signing…" : "Ready"}
            </span>
            {result.enrolling && <span className="chip bg-warn text-ink">Teaching “{result.enrolling}”</span>}
          </div>
          <div className="absolute right-3 top-3 chip bg-black/50 text-white tabular" title={engine}>
            {result.timing.fps.toFixed(0)} fps · {result.timing.total_ms.toFixed(0)} ms server
          </div>
          {result.live && (
            <div className="absolute bottom-3 left-3 chip bg-white/90 text-ink">
              {result.live.accepted ? "→" : "?"} {result.live.label} <span className="text-ink-2 tabular">{(result.live.prob * 100).toFixed(0)}%</span>
            </div>
          )}
        </>
      )}
    </div>
  );
}
