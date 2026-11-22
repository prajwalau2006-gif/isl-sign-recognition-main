"""
Get the landmark data onto a new machine from either of its two homes, then verify it.

  Option A - shared Google Drive (no tools needed):
      copy  ISL_Antigravity_Workspace/data/features_48_flattened.npy  into  <repo>/data/
      python scripts/verify_data.py

  Option B - GitHub Release "data-v1" (private repo: needs repo access + GitHub CLI login):
      python scripts/fetch_data.py                 # downloads with `gh release download`, extracts, verifies
      python scripts/fetch_data.py --zip <path>    # use a zip you downloaded from the Releases page

The release zip contains features_48_flattened.npy plus the manifest, split and checksum files.
Existing files are never overwritten unless they are byte-identical or --force is given.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = "prajwalau2006-gif/isl-sign-recognition-main"
TAG = "data-v1"
ASSET = "isl_landmarks_48f_v1.zip"
ZIP_SHA256 = "cecaca77a7c30b3a87ba731a21792fe0a2d7c4c139ebd752dcab5a6668b015ff"


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", type=Path)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    tmpdir = Path(tempfile.mkdtemp())
    try:
        z = a.zip
        if z is None:
            if shutil.which("gh") is None:
                sys.exit("GitHub CLI not found. Install it (https://cli.github.com), run `gh auth login`, "
                         "or download the zip from the repo's Releases page and pass --zip.")
            subprocess.run(["gh", "release", "download", TAG, "--repo", REPO, "--pattern", ASSET,
                            "--dir", str(tmpdir)], check=True)
            z = tmpdir / ASSET
        if sha256(z) != ZIP_SHA256:
            sys.exit(f"Checksum mismatch for {z}; the download is corrupt or a different version.")
        with zipfile.ZipFile(z) as zf:
            for name in zf.namelist():
                dest = ROOT / "data" / name
                tmp = tmpdir / "x" / name
                tmp.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(name) as src, open(tmp, "wb") as dst:
                    shutil.copyfileobj(src, dst)
                if dest.exists() and not a.force:
                    if sha256(dest) == sha256(tmp):
                        print(f"same     {name}")
                        continue
                    sys.exit(f"{dest} exists and differs; rerun with --force to replace it.")
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(tmp), dest)
                print(f"written  {name}")
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
    sys.exit(subprocess.run([sys.executable, str(ROOT / "scripts" / "verify_data.py")]).returncode)


if __name__ == "__main__":
    main()
