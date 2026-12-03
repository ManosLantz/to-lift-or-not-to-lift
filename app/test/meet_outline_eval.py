"""Squat depth from the meet camera with the body outline (BlazePose's segmentation, meet_outline.js): the gap
between the legs. Seen from the front, the first background pixel below the trunk, in the columns within a quarter
shin length of the mid-hip, is the bottom of the trunk (crotch / buttocks); its height below the knee joints, in
shin lengths (+ = deeper), deepest frame per squat. Needs the knees apart (>= half a shin length) with the mid-hip
between them, and a real gap (>= 0.15 shin lengths of background), else the squat is skipped. AUC for depth red
cards vs good squats, against the pipeline's YOLO depth_margin on the same squats.

    python app/test/meet_outline_eval.py <meet_outline.js out.json> <rows.json from meet_depth_eval.py>
"""
import base64
import json
import sys
import zlib

import cv2
import numpy as np
from sklearn.metrics import roc_auc_score


def crotch(f, W, H, half=0.25, run=0.15):
    m = np.frombuffer(zlib.decompress(base64.b64decode(f["mask"])), np.uint8).reshape(256, 256).astype(np.float32) / 255
    mk = cv2.warpAffine(m, np.array(f["A"]).reshape(2, 3), (W, H)) > 0.5      # crop -> picture
    lm = np.array(f["lm"])
    hip, knee, ank = (lm[23, :2] + lm[24, :2]) / 2, lm[[25, 26], :2], lm[[27, 28], :2]
    shin = float(np.mean(np.hypot(*(knee - ank).T)))
    if f["flag"] < 0.5 or shin < 5:
        return None
    kx = np.sort(knee[:, 0])
    if kx[1] - kx[0] < 0.5 * shin or not kx[0] < hip[0] < kx[1]:
        return None
    ky = float(knee[:, 1].mean())
    y0, y1 = int(max(0, hip[1] - 0.3 * shin)), int(min(H, ky + 0.9 * shin))
    tops = []
    for x in range(int(hip[0] - half * shin), int(hip[0] + half * shin) + 1):
        if not 0 <= x < W:
            continue
        col = mk[y0:y1, x]
        if not col[0]:
            continue
        g = np.where(~col)[0]
        if not len(g):
            continue
        end = g[0]
        while end < len(col) and not col[end]:
            end += 1
        if end - g[0] >= run * shin:
            tops.append(y0 + g[0])
    return (min(tops) - ky) / shin if len(tops) >= 3 else None


res = json.load(open(sys.argv[1]))
rows = {r["id"]: r for r in json.load(open(sys.argv[2]))}
out = []
for r in res:
    v = [c for c in (crotch(f, r["W"], r["H"]) for f in r["frames"]) if c is not None]
    if v and r["id"] in rows:
        out.append(dict(rows[r["id"]], crotch=max(v)))
y = np.array([o["red"] for o in out])
c, yo = -np.array([o["crotch"] for o in out]), -np.array([o["yolo"] for o in out])
print(f"outline found in {len(out)}/{len(rows)} squats ({y.sum()} red): AUC outline {roc_auc_score(y, c):.3f}, "
      f"YOLO on the same squats {roc_auc_score(y, yo):.3f}")
for comp in sorted({o["comp"] for o in out}):
    m = np.array([o["comp"] == comp for o in out])
    print(f"  {comp[:34]:34} n={m.sum():3d} red={y[m].sum():2d}  outline {roc_auc_score(y[m], c[m]):.3f}  YOLO {roc_auc_score(y[m], yo[m]):.3f}")
z = lambda v: (v - v.mean()) / v.std()
rng = np.random.default_rng(0)
pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
d = []
for _ in range(2000):
    i = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
    d.append(roc_auc_score(y[i], c[i]) - roc_auc_score(y[i], yo[i]))
print(f"outline - YOLO {np.mean(d):+.3f} (95% CI {np.percentile(d, 2.5):+.3f} .. {np.percentile(d, 97.5):+.3f}); "
      f"both (mean z) {roc_auc_score(y, z(c) + z(yo)):.3f}; correlation {np.corrcoef(c, yo)[0, 1]:.2f}")
