"""
Get the trained live-recognition model (and the v3 body-pose cache) onto a new machine.

GitHub Release "model-v3" of the private repo (needs repo access + `gh auth login`):
    python scripts/fetch_model.py               # model bundle -> models/live_bundle/, pose cache -> data/pose_48.npy
    python scripts/fetch_model.py --no-pose     # only the model bundle (enough to run the app)
    python scripts/fetch_model.py --dir <folder with the zips downloaded from the Releases page>

Assets (checked by SHA-256 before anything is written):
  isl_live_bundle_v3.zip   13 MB  v3 ensemble (BiLSTM+Attention, LSTM), calibration, prototypes, exemplars
  isl_pose_48_v1.zip       47 MB  data/pose_48.npy: 33 body points x 48 frames for all 4,257 INCLUDE videos
                                  (only needed to retrain/evaluate v3; built by scripts/build_pose_cache.py)

The bundle can also be rebuilt from checkpoints: python scripts/export_live_bundle.py --experiment v3_main
Existing files are never overwritten unless they are byte-identical or --force is given.
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = "prajwalau2006-gif/isl-sign-recognition-main"
TAG = "model-v3"
ASSETS = {
    "isl_live_bundle_v3.zip": ("33de1347f2439e9521d40fba59a9a9efe94c42499e3dae2283f963f4b6b2bbd0", ROOT / "models"),
    "isl_pose_48_v1.zip": ("7c01bf3352fe8fa8bd400b8d646d7837859c52aae20c6acc84c9f00c9805bb7e", ROOT / "data"),
}


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def find_gh() -> str | None:
    gh = shutil.which("gh")
    if gh:
        return gh
    # winget installs often are not on the PATH of an already-open terminal
    for p in Path.home().glob("AppData/Local/Microsoft/WinGet/Packages/GitHub.cli_*/bin/gh.exe"):
        return str(p)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, help="folder that already contains the release zips")
    ap.add_argument("--no-pose", action="store_true", help="skip the 47 MB pose cache")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    wanted = [n for n in ASSETS if not (a.no_pose and "pose" in n)]

    tmpdir = Path(tempfile.mkdtemp())
    try:
        src = a.dir
        if src is None:
            gh = find_gh()
            if gh is None:
                sys.exit("GitHub CLI not found. Install it (https://cli.github.com), run `gh auth login`, "
                         "or download the zips from the repo's Releases page and pass --dir.")
            src = tmpdir
            for n in wanted:
                subprocess.run([gh, "release", "download", TAG, "--repo", REPO, "--pattern", n, "--dir", str(src)],
                               check=True)
        for n in wanted:
            z = src / n
            digest, dest_root = ASSETS[n]
            if not z.exists():
                sys.exit(f"{z} not found")
            if sha256(z) != digest:
                sys.exit(f"Checksum mismatch for {z}; the download is corrupt or a different version.")
            with zipfile.ZipFile(z) as zf:
                for name in zf.namelist():
                    dest = dest_root / name
                    tmp = tmpdir / "x" / name
                    tmp.parent.mkdir(parents=True, exist_ok=True)
                    with zf.open(name) as s, open(tmp, "wb") as d:
                        shutil.copyfileobj(s, d)
                    if dest.exists() and not a.force:
                        if sha256(dest) == sha256(tmp):
                            print(f"same     {dest.relative_to(ROOT)}")
                            continue
                        sys.exit(f"{dest} exists and differs; rerun with --force to replace it.")
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(tmp), dest)
                    print(f"written  {dest.relative_to(ROOT)}")
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
    print("done. Start the app:  D:\\isl_envs\\rt312\\Scripts\\python -m uvicorn app.server.main:app --port 8000")


if __name__ == "__main__":
    main()
