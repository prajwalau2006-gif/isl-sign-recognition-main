"""
Build the React UI without putting node_modules inside the Google-Drive-synced workspace.

The source lives in app/web. It is mirrored to ISL_BUILD_DIR (default D:\\isl_build\\web), where
`npm ci` / `npm install` and `npm run build` run. The small production build (app/web/dist) and
package-lock.json are copied back, so teammates can run the UI with only Python (no Node).

    python scripts/build_web.py            # build once
    python scripts/build_web.py --dev      # start the Vite dev server (hot reload) in the build dir
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "app" / "web"
BUILD = Path(os.environ.get("ISL_BUILD_DIR", r"D:\isl_build\web"))
SKIP = {"node_modules", "dist", ".vite"}


def sync():
    BUILD.mkdir(parents=True, exist_ok=True)
    for item in BUILD.iterdir():  # remove stale source files (keep node_modules)
        if item.name not in SKIP | {"package-lock.json"}:
            shutil.rmtree(item) if item.is_dir() else item.unlink()
    for item in SRC.iterdir():
        if item.name in SKIP:
            continue
        dst = BUILD / item.name
        shutil.copytree(item, dst) if item.is_dir() else shutil.copy2(item, dst)


def npm(*args):
    exe = shutil.which("npm") or shutil.which("npm.cmd")
    if not exe:
        sys.exit("Node.js/npm not found. Install Node 20+ or use the committed app/web/dist build.")
    subprocess.run([exe, *args], cwd=BUILD, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", action="store_true")
    a = ap.parse_args()
    sync()
    lock = BUILD / "package-lock.json"
    pkg_changed = not lock.exists() or (SRC / "package.json").stat().st_mtime > lock.stat().st_mtime
    npm("install" if pkg_changed else "ci", "--no-audit", "--no-fund")
    shutil.copy2(lock, SRC / "package-lock.json")
    # MediaPipe Tasks WASM runtime is served locally (no CDN needed at runtime, works offline).
    wasm_src = BUILD / "node_modules" / "@mediapipe" / "tasks-vision" / "wasm"
    wasm_dst = BUILD / "public" / "mediapipe"
    if wasm_dst.exists():
        shutil.rmtree(wasm_dst)
    # Only the SIMD build is shipped (all current browsers support WebAssembly SIMD); halves the size.
    shutil.copytree(wasm_src, wasm_dst, ignore=shutil.ignore_patterns("*nosimd*"))
    if a.dev:
        npm("run", "dev")
        return
    npm("run", "build")
    out = SRC / "dist"
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(BUILD / "dist", out)
    size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file()) / 1e3
    print(f"UI built -> {out} ({size:.0f} KB)")


if __name__ == "__main__":
    main()
