"""Squat depth from the meet camera, step 3 of 3: does BlazePose's hip-below-knee margin (meet_depth.js) separate the
squats with a depth red card from good squats better than the project's YOLO depth_margin? AUC overall and per
competition, a paired bootstrap of the difference, and (optional third argument) the per-squat table for
meet_depth_figure.py.

    python app/test/meet_depth_eval.py <jobs.json,...> <blaze.json,...> [rows.json]
"""
import json
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

jobs = {j["id"]: j for p in sys.argv[1].split(",") for j in json.load(open(p))}
res = {r["id"]: r for p in sys.argv[2].split(",") for r in json.load(open(p))}


def feats(r):
    """Per attempt: the deepest near-side margin, the deepest mean of both sides, and the near side's visibility."""
    near, both, vis = [], [], []
    for f in r["frames"]:
        if f["flag"] < 0.5:
            continue
        sides = [(f["vl"], f["l"]), (f["vr"], f["r"])]
        sides = [(v, m) for v, m in sides if m is not None]
        if not sides:
            continue
        v, m = max(sides)
        near.append(m)
        vis.append(v)
        if len(sides) == 2:
            both.append((sides[0][1] + sides[1][1]) / 2)
    if not near:
        return None
    k = int(np.argmax(near))
    return {"near": max(near), "both": max(both) if both else np.nan, "vis": vis[k], "frames": len(near)}


rows = []
for aid, j in jobs.items():
    if aid not in res or not (j["decision"] == "good" or j["card"] == "red"):
        continue
    f = feats(res[aid])
    if f is None:
        continue
    rows.append({"id": aid, "comp": j["competition"], "red": int(j["card"] == "red"), "yolo": j["depth_margin"], **f})
print(f"{len(rows)} squats ({sum(r['red'] for r in rows)} red cards)")


def auc(rs, key):
    rs = [r for r in rs if r[key] is not None and np.isfinite(r[key])]
    y = [r["red"] for r in rs]
    if len(set(y)) < 2:
        return float("nan"), len(rs)
    return roc_auc_score(y, [-r[key] for r in rs]), len(rs)        # shallower = more likely red


for name, sub in [("all", rows)] + [(c, [r for r in rows if r["comp"] == c]) for c in sorted({r["comp"] for r in rows})]:
    out = []
    for key in ("yolo", "near", "both"):
        a, n = auc(sub, key)
        out.append(f"{key} {a:.3f} (n={n})")
    print(f"{name[:34]:34} red={sum(r['red'] for r in sub):3d}  " + "  ".join(out))
# where the IPF line falls: share of reds / goods with the hip above the knee
for key in ("near",):
    for lab, s in (("red", [r for r in rows if r["red"]]), ("good", [r for r in rows if not r["red"]])):
        v = np.array([r[key] for r in s])
        print(f"{key} {lab:4}: median {np.median(v):+.2f}, hip above knee (<= 0) {np.mean(v <= 0):.0%}, < 0.12 {np.mean(v < 0.12):.0%}")
yv = np.array([[r["yolo"], r["near"]] for r in rows if r["yolo"] is not None])
print(f"correlation YOLO vs BlazePose margin: {np.corrcoef(yv.T)[0, 1]:.2f}")

# paired bootstrap (resampling squats within each class) of AUC(YOLO) - AUC(BlazePose near side)
ok = [r for r in rows if r["yolo"] is not None and np.isfinite(r["near"])]
yb = np.array([r["red"] for r in ok])
a, b = -np.array([r["yolo"] for r in ok]), -np.array([r["near"] for r in ok])
rng = np.random.default_rng(0)
pos, neg = np.where(yb == 1)[0], np.where(yb == 0)[0]
diffs = []
for _ in range(2000):
    i = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
    diffs.append(roc_auc_score(yb[i], a[i]) - roc_auc_score(yb[i], b[i]))
lo, hi = np.percentile(diffs, [2.5, 97.5])
print(f"AUC YOLO - BlazePose: {roc_auc_score(yb, a) - roc_auc_score(yb, b):+.3f} (95% bootstrap CI {lo:+.3f} .. {hi:+.3f}, "
      f"n={len(ok)}, {len(pos)} red)")
# does BlazePose add anything to YOLO? AUC of the mean of the two standardised margins
z = lambda v: (v - v.mean()) / v.std()
print(f"AUC of YOLO + BlazePose (mean of z-scores): {roc_auc_score(yb, z(a) + z(b)):.3f}")
if len(sys.argv) > 3:                                       # per-squat table for a figure
    json.dump(rows, open(sys.argv[3], "w"), default=float)
