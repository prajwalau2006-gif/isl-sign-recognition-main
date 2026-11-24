"""
Download openly licensed (CC BY 4.0) ISL videos from NEW signers for Phase 2 testing.

Sources (both CC BY 4.0, Mendeley Data):
  * "A Video Dataset of the Hand Gestures of Indian Sign Language Words used in Emergency
    Situations", DOI 10.17632/2vfdm42337.1. 26 signers x 2 takes, 8 words: accident, call,
    doctor, help, hot, lose, pain, thief. Only "doctor" and "hot" are in our 262-word vocabulary;
    the other six are real unseen signs for open-set rejection and few-shot enrollment tests.
  * "Indian Sign Language Video and Text dataset for sentences (ISLVT)", DOI 10.17632/98mzk82wbb.1.
    A different professional signer performing continuous ISL sentences (gloss in the filename).
    We take one take of every sentence that contains at least one vocabulary word.

Files go to ISL_TESTDATA_DIR (default D:\\isl_testdata), OUTSIDE the Drive-synced workspace.
Each file is checked against the SHA-256 published by Mendeley; finished files are skipped.

    python scripts/download_test_clips.py --list      # show what would be downloaded (and sizes)
    python scripts/download_test_clips.py             # download + verify + unzip
"""
from __future__ import annotations

import argparse
import hashlib
import time
import json
import os
import re
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

API = "https://data.mendeley.com/public-api/datasets"
HEADERS = {"Accept": "application/json", "User-Agent": "isl-research-client"}
EMERGENCY = {"id": "2vfdm42337", "version": 1, "folder": "5ec1ccee-7cc1-4991-ae94-fde67b580fd2"}  # Cropped_Data
# Uncropped full-body recordings of the two in-vocabulary words (fair test for body-relative v3 features)
EMERGENCY_RAW = {"folder": "5201c1d5-cac8-4d04-a3a4-10c780d750e8", "words": ["doctor", "hot"]}
ISLVT = {"id": "98mzk82wbb", "version": 1}

# ISLVT gloss tokens -> INCLUDE vocabulary word (only unambiguous spelling / plural fixes)
TOKEN_FIX = {"granfather": "grandfather", "children": "child", "pants": "pant", "clothes": "clothing",
             "color": "colour", "marraige": "marriage", "birds": "bird", "grand mother": "grandmother",
             "coffe": "coffee", "eyescolor": "colour", "teamrature": "temperature"}


def get_json(url):
    return json.load(urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS), timeout=120))


def vocab() -> set[str]:
    import pandas as pd
    m = pd.read_csv(ROOT / "data" / "manifests" / "canonical_manifest.csv")
    return {re.sub(r"^\d+\.\s*", "", l).strip().lower() for l in m["label"].unique()}


def islvt_gloss(filename: str) -> list[str]:
    s = re.sub(r"\.mov$", "", filename, flags=re.I)
    s = re.sub(r"\(2\)|- copy.*$|-[A-Za-z0-9]{6}$|\b2\b\s*$", "", s, flags=re.I).strip()
    s = re.sub(r"^\s*\d+\s+", "", s).lower()
    s = s.replace("grand mother", "grandmother")
    return [TOKEN_FIX.get(t, t) for t in s.split()]


def plan():
    voc = vocab()
    items = []
    for f in get_json(f"{API}/{EMERGENCY['id']}/files?folder_id={EMERGENCY['folder']}&version={EMERGENCY['version']}"):
        cd = f["content_details"]
        items.append({"dataset": "emergency", "filename": f["filename"], "size": cd["size"],
                      "url": cd["download_url"], "sha256": cd.get("sha256_hash")})
    for f in get_json(f"{API}/{EMERGENCY['id']}/files?folder_id={EMERGENCY_RAW['folder']}&version={EMERGENCY['version']}"):
        if f["filename"].split("_")[0] in EMERGENCY_RAW["words"]:
            cd = f["content_details"]
            items.append({"dataset": "emergency_raw", "filename": f["filename"], "size": cd["size"],
                          "url": cd["download_url"], "sha256": cd.get("sha256_hash")})
    seen = set()
    for f in sorted(get_json(f"{API}/{ISLVT['id']}/files?folder_id=root&version={ISLVT['version']}"),
                    key=lambda f: f["filename"]):
        if not f["filename"].lower().endswith(".mov"):
            continue
        num = re.match(r"\s*(\d+)", f["filename"])
        gloss = islvt_gloss(f["filename"])
        known = [g for g in gloss if g in voc]
        if not num or num.group(1) in seen or not known:
            continue
        seen.add(num.group(1))
        cd = f["content_details"]
        items.append({"dataset": "islvt", "filename": f["filename"], "size": cd["size"], "url": cd["download_url"],
                      "sha256": cd.get("sha256_hash"), "gloss": gloss, "known_words": known})
    return items


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    out = Path(os.environ.get("ISL_TESTDATA_DIR", r"D:\isl_testdata"))
    items = plan()
    total = sum(i["size"] for i in items) / 1e9
    print(f"{len(items)} files, {total:.2f} GB -> {out}")
    if a.list:
        for i in items:
            print(f"  [{i['dataset']}] {i['filename']}  {i['size']/1e6:.1f} MB  {i.get('known_words', '')}")
        return
    for i in items:
        d = out / i["dataset"]
        d.mkdir(parents=True, exist_ok=True)
        dest = d / i["filename"].strip()
        if not (dest.exists() and (not i["sha256"] or sha256(dest) == i["sha256"])):
            tmp = dest.with_suffix(dest.suffix + ".part")
            print(f"downloading {i['filename']} ({i['size']/1e6:.0f} MB)", flush=True)
            for attempt in range(1, 6):  # the server sometimes resets long transfers; retry with backoff
                try:
                    req = urllib.request.Request(i["url"], headers={"User-Agent": HEADERS["User-Agent"]})
                    with urllib.request.urlopen(req, timeout=600) as r, open(tmp, "wb") as f:
                        while chunk := r.read(1 << 20):
                            f.write(chunk)
                    break
                except (OSError, urllib.error.URLError) as e:
                    if attempt == 5:
                        raise SystemExit(f"download failed after 5 attempts: {i['filename']}: {e}")
                    print(f"  retry {attempt} after error: {e}", flush=True)
                    time.sleep(5 * attempt)
            if i["sha256"] and sha256(tmp) != i["sha256"]:
                tmp.unlink()
                raise SystemExit(f"checksum mismatch: {i['filename']}")
            os.replace(tmp, dest)
        if dest.suffix.lower() == ".zip":
            target = d / dest.stem
            if not target.exists():
                with zipfile.ZipFile(dest) as z:
                    z.extractall(target)
    manifest = {"sources": {
        "emergency": {"title": "A Video Dataset of the Hand Gestures of Indian Sign Language Words used in Emergency Situations",
                      "doi": "10.17632/2vfdm42337.1", "licence": "CC BY 4.0"},
        "islvt": {"title": "Indian Sign Language Video and Text dataset for sentences (ISLVT)",
                  "doi": "10.17632/98mzk82wbb.1", "licence": "CC BY 4.0"}},
        "files": items}
    (out / "test_clips_manifest.json").write_text(json.dumps(manifest, indent=2))
    (ROOT / "data" / "manifests" / "test_clips_manifest.json").write_text(json.dumps(manifest, indent=2))
    print("done; manifest written to data/manifests/test_clips_manifest.json")


if __name__ == "__main__":
    main()
