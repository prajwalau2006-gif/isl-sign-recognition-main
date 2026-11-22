"""
Verify the data files against data/manifests/data_checksums.json (SHA-256).
Run this after copying the shared data folder to a new machine.

    python scripts/verify_data.py
"""
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import paths

ref = json.loads((paths.PROJECT_ROOT / "data" / "manifests" / "data_checksums.json").read_text())
ok = True
for rel, info in ref.items():
    p = (paths.data_dir() / rel) if not rel.startswith("manifests/") else (paths.PROJECT_ROOT / "data" / rel)
    if not p.exists():
        optional = "kinematic_374" in rel  # legacy cache: only needed for the audit
        print(f"{'SKIP' if optional else 'MISSING'}  {rel}")
        ok &= optional
        continue
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    good = h.hexdigest() == info["sha256"]
    ok &= good
    print(f"{'OK      ' if good else 'MISMATCH'}  {rel}")
print("all data files verified" if ok else "DATA CHECK FAILED")
sys.exit(0 if ok else 1)
