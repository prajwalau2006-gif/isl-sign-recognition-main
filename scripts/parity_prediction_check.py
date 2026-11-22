"""
Do the trained models give the same answer on freshly re-extracted landmarks as on the
training cache? Uses reports/audit/landmark_parity_sequences.npz written by
scripts/landmark_parity_test.py (MediaPipe env), and the v2_main checkpoints (training env).

    python scripts/parity_prediction_check.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from src import paths
from src.data.features_v2 import fill_short_gaps
from src.data.splits import class_list, encode_labels, load_manifest, load_raw_landmarks
from scripts.evaluate_v2 import load_ckpt_model


def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    z = np.load(paths.PROJECT_ROOT / "reports" / "audit" / "landmark_parity_sequences.npz")
    idx, new = z["indices"], z["sequences"]
    old = load_raw_landmarks()[idx]
    m = load_manifest()
    y = encode_labels(m, class_list(m))[idx]
    rows = []
    for ck in sorted((paths.PROJECT_ROOT / "checkpoints" / "v2" / "v2_main").glob("*.pth")):
        meta, fb, model = load_ckpt_model(ck, dev)
        prep = (lambda a: fill_short_gaps(a, meta["max_gap"])) if meta["fill_gaps"] else (lambda a: a)
        with torch.no_grad():
            po = model(fb(torch.from_numpy(prep(old)).to(dev))).argmax(1).cpu().numpy()
            pn = model(fb(torch.from_numpy(prep(new)).to(dev))).argmax(1).cpu().numpy()
        rows.append({"checkpoint": ck.stem, "same_prediction": float((po == pn).mean()),
                     "acc_on_cache": float((po == y).mean()), "acc_on_reextracted": float((pn == y).mean())})
    out = {"videos": int(len(idx)), "checkpoints": len(rows),
           "mean_same_prediction": float(np.mean([r["same_prediction"] for r in rows])),
           "mean_acc_on_cache": float(np.mean([r["acc_on_cache"] for r in rows])),
           "mean_acc_on_reextracted": float(np.mean([r["acc_on_reextracted"] for r in rows])),
           "per_checkpoint": rows}
    (paths.PROJECT_ROOT / "reports" / "audit" / "parity_prediction_check.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: v for k, v in out.items() if k != "per_checkpoint"}, indent=2))


if __name__ == "__main__":
    main()
