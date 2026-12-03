"""Deadlift lockout from the meet camera with SAM 3D Body (meet_sam3d.py on the jobs of meet_depth_jobs.py
--deadlifts: the frames of the hold at the top). Do the 3D angles tell the red cards (knees not locked, not
standing erect) from good deadlifts better than the pipeline's 2D angles?

Measures fixed before the run (plj/depth3d.deadlift_features):
  knee_angle_top_3d   the straightest 3D knee angle during the hold (hip-knee-ankle, both legs averaged)
  hip_angle_top_3d    the straightest 3D hip angle (shoulder-hip-knee)
  torso_lean_top_3d   the most upright torso: hips -> shoulders against the feet plane's "up"
against the pipeline's knee_angle_top, hip_angle_top and torso_tilt_top (2D, at the top). AUC red card vs good lift,
per competition; the test competition (configs/streams.yaml) in its own column; paired bootstrap of 3D - 2D.

    python app/test/meet_sam3d_deadlift_eval.py <out dir of meet_sam3d.py> <jobs.json>  > deadlift_lockout.md
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from plj import depth3d as D3  # noqa: E402
from plj.paths import load_streams  # noqa: E402

# (key, name, sign): sign +1 = a larger value means more likely a red card
MEASURES = [("knee_angle_top", "2D knee angle (pipeline)", -1), ("hip_angle_top", "2D hip angle (pipeline)", -1),
            ("torso_tilt_top", "2D torso tilt (pipeline)", 1), ("knee_angle_top_3d", "3D knee angle", -1),
            ("hip_angle_top_3d", "3D hip angle", -1), ("torso_lean_top_3d", "3D torso lean", 1),
            ("knee_torso_3d", "3D knee angle + torso lean", 1)]
SIGN = {k: s for k, _, s in MEASURES}


def load(out: Path, jobs_path: Path) -> list:
    jobs = {j["id"]: j for j in json.loads(jobs_path.read_text(encoding="utf-8"))}
    rows = []
    for ln in (out / "features.jsonl").read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        if not (r["decision"] == "good" or r["card"] == "red") or r["id"] not in jobs:
            continue
        f = out / "npz" / f"{r['id']}.npz"
        if not f.exists():
            continue
        with np.load(f) as z:
            r.update(D3.deadlift_features(z["kp3d"]))
        r.update({k: jobs[r["id"]].get(k) for k in ("knee_angle_top", "hip_angle_top", "torso_tilt_top")})
        r["red"] = int(r["card"] == "red")
        rows.append(r)
    z = lambda k: (lambda v: (v - np.nanmean(v)) / np.nanstd(v))(  # noqa: E731
        np.array([np.nan if r.get(k) is None else r[k] for r in rows], float))
    for r, a, b in zip(rows, z("knee_angle_top_3d"), z("torso_lean_top_3d")):
        r["knee_torso_3d"] = float(b - a) if np.isfinite(a) and np.isfinite(b) else None
    return rows


def _ok(r, k):
    return r.get(k) is not None and np.isfinite(r[k])


def auc(rs, k):
    rs = [r for r in rs if _ok(r, k)]
    y = [r["red"] for r in rs]
    if len(set(y)) < 2:
        return float("nan"), len(rs), sum(y)
    return roc_auc_score(y, [SIGN[k] * r[k] for r in rs]), len(rs), sum(y)


def boot(rs, a, b, n=2000):
    rs = [r for r in rs if _ok(r, a) and _ok(r, b)]
    y = np.array([r["red"] for r in rs])
    va, vb = SIGN[a] * np.array([r[a] for r in rs]), SIGN[b] * np.array([r[b] for r in rs])
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    rng = np.random.default_rng(0)
    d = []
    for _ in range(n):
        i = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        d.append(roc_auc_score(y[i], va[i]) - roc_auc_score(y[i], vb[i]))
    return float(np.mean(d)), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)), len(rs)


def main():
    out, jobs_path = Path(sys.argv[1]), Path(sys.argv[2])
    rows = load(out, jobs_path)
    test = load_streams().get("test_competition")
    comps = [c for c in sorted({r["competition"] for r in rows}) if c != test] + ([test] if test else [])
    dev = [r for r in rows if r["competition"] != test]
    print("## Deadlift lockout with SAM 3D Body (meet camera)\n")
    print(f"{len(rows)} deadlifts ({sum(r['red'] for r in rows)} red cards: knees not locked or not standing "
          f"erect) vs good lifts. AUC (1 = perfect, 0.5 = chance); the 3D measures were fixed before the run. "
          f"Few red cards: an AUC on 10-15 of them is uncertain by about +-0.1.\n")
    print("| measure | all | dev (" + " + ".join(c[:14] for c in comps if c != test) + ") | "
          + " | ".join(c[:28] for c in comps) + " |")
    print("|---|---|---|" + "---|" * len(comps))
    for k, name, _ in MEASURES:
        cells = [auc(rows, k), auc(dev, k)] + [auc([r for r in rows if r["competition"] == c], k) for c in comps]
        print(f"| {name} | " + " | ".join(f"{a:.3f} ({p}/{n})" for a, n, p in cells) + " |")
    print("\n(n red / n deadlifts in brackets)\n")
    for a, b in (("knee_angle_top_3d", "knee_angle_top"), ("hip_angle_top_3d", "hip_angle_top"),
                 ("torso_lean_top_3d", "torso_tilt_top"), ("knee_torso_3d", "torso_tilt_top")):
        for label, rs in (("all", rows), ("dev", dev)):
            d, lo, hi, n = boot(rs, a, b)
            print(f"- {dict((k, m) for k, m, _ in MEASURES)[a]} - {dict((k, m) for k, m, _ in MEASURES)[b]}, "
                  f"{label}: {d:+.3f} (95 % CI {lo:+.3f} to {hi:+.3f}, n={n})")
    good = [r for r in rows if not r["red"]]
    for k in ("knee_angle_top_3d", "torso_lean_top_3d"):
        g = np.array([r[k] for r in good if _ok(r, k)])
        rd = np.array([r[k] for r in rows if r["red"] and _ok(r, k)])
        if len(g) and len(rd):
            print(f"- {k}: median good {np.median(g):.1f}, red {np.median(rd):.1f} "
                  f"(good 10th-90th percentile {np.percentile(g, 10):.1f} to {np.percentile(g, 90):.1f})")


if __name__ == "__main__":
    main()
