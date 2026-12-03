"""Tuning of the 3D squat depth (SAM 3D Body, meet_sam3d.py) on the dev competitions ONLY: the test competition of
configs/streams.yaml is never loaded. Depth red cards vs good squats, AUC; paired bootstrap against the measure
fixed before the first run (feet-plane "up" per frame, joints, both legs averaged, deepest frame).

Variants, one axis at a time, then every combination (225):
  up      cam (the camera's up) | frame (feet plane of that frame) | squat (median over the squat's frames) |
          plane (one plane through the feet of all frames) | sess (median over the session's squats)
  points  joints: hip vs knee joint | crease: the IPF rule on the mesh surface - top of the thigh at the hip
          (highest thigh vertex within 15 % of the thigh from the hip) vs top of the knee (highest leg vertex
          within 30 % of a thigh of the knee) | line: the thigh's top contour fitted between 20 and 80 % of the
          thigh and extended to the hip, vs top of the knee
  legs    mean | min | max of the two legs
  frames  max | 2nd largest | mean of top 3 | max of a 3-frame running mean | at the lowest hip (+-1 frame)
and the 3D knee angle (smallest hip-knee-ankle angle around the bottom), alone and with the depth.
Mesh vertices are given to the nearest body segment (thigh, shin, foot, torso, arms, head ...), majority vote
over two frames of every other squat (the mesh has the same vertices in every frame).

    python app/test/meet_sam3d_tune.py <out dir of meet_sam3d.py>  > tuning.md
"""
from __future__ import annotations

import itertools
import json
import re
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from plj import depth3d as D3  # noqa: E402
from plj.paths import load_streams  # noqa: E402

FEET = D3.FEET
LEGS = [(9, 11, 13, "L_thigh", "L_shin"), (10, 12, 14, "R_thigh", "R_shin")]
SEG = {"L_thigh": (9, 11), "R_thigh": (10, 12), "L_shin": (11, 13), "R_shin": (12, 14),
       "L_foot": (17, (15, 16)), "R_foot": (20, (18, 19)), "pelvis": (9, 10), "torso": ((9, 10), 69),
       "L_side": (9, 5), "R_side": (10, 6), "L_uarm": (5, 7), "R_uarm": (6, 8), "L_farm": (7, 62), "R_farm": (8, 41),
       "L_hand": (62, 50), "R_hand": (41, 29), "head": (69, 0), "shoulders": (5, 6)}
NAMES = list(SEG)
UPS, POINTS, LEGW, FRAMES = ("cam", "frame", "squat", "plane", "sess"), ("joints", "crease", "line"), \
    ("mean", "min", "max"), ("max", "2nd", "top3", "smooth", "lowhip")


def _pt(kp, a):
    return kp[list(a)].mean(0) if isinstance(a, tuple) else kp[a]


def _seg_dist(V, A, B):
    d = B - A
    s = np.clip(((V - A) @ d) / max(float(d @ d), 1e-12), 0, 1)
    return np.linalg.norm(V - (A + s[:, None] * d), axis=1)


def vertex_labels(files) -> np.ndarray:
    votes = None
    rng = np.random.default_rng(0)
    for f in files[::2]:
        with np.load(f) as z:
            kp, V = z["kp3d"].astype(np.float64), z["verts"].astype(np.float64)
        if votes is None:
            votes = np.zeros((V.shape[1], len(NAMES)), np.int32)
        for k in rng.choice(len(kp), min(2, len(kp)), replace=False):
            D = np.stack([_seg_dist(V[k], _pt(kp[k], a), _pt(kp[k], b)) for a, b in SEG.values()], 1)
            votes[np.arange(V.shape[1]), D.argmin(1)] += 1
    return votes.argmax(1)


def _unit(v):
    return v / np.linalg.norm(v)


def _normal(p, hips):
    c = p.mean(0)
    n = np.linalg.svd(p - c)[2][-1]
    return n if np.dot(hips - c, n) > 0 else -n


def frame_measures(kp, V, up, lab):
    """Per leg: joints, crease and line margins (thigh lengths, + = deeper) in one frame."""
    h = V @ up
    out = np.full((3, 2), np.nan)
    for li, (hi, ki, _, tl, sl) in enumerate(LEGS):
        H, K = kp[hi], kp[ki]
        d = K - H
        L = np.linalg.norm(d)
        out[0, li] = np.dot(d, up) / L
        th = lab == NAMES.index(tl)
        leg = th | (lab == NAMES.index(sl))
        s, ht = ((V[th] - H) @ d) / L ** 2, h[th]
        near = leg & (np.linalg.norm(V - K, axis=1) < 0.3 * L)
        if not near.any():
            continue
        ktop = h[near].max()
        band = (s >= 0) & (s <= 0.15)
        if band.any():
            out[1, li] = (ktop - ht[band].max()) / L
        tops = [(c + 0.05, ht[(s >= c) & (s < c + 0.1)].max()) for c in np.arange(0.2, 0.75, 0.1)
                if ((s >= c) & (s < c + 0.1)).any()]
        if len(tops) >= 3:
            x, y = np.array(tops).T
            out[2, li] = (ktop - np.polyfit(x, y, 1)[1]) / L
    return out


def squat_measures(f, lab, sess_up=None):
    with np.load(f) as z:
        kp, V = z["kp3d"].astype(np.float64), z["verts"].astype(np.float64)
    F = len(kp)
    nf = np.array([_normal(kp[k][FEET], kp[k][[9, 10]].mean(0)) for k in range(F)])
    ups = {"cam": np.tile([0.0, -1.0, 0.0], (F, 1)), "frame": nf, "squat": np.tile(_unit(np.median(nf, 0)), (F, 1)),
           "plane": np.tile(_normal(kp[:, FEET].reshape(-1, 3), kp[:, [9, 10]].mean((0, 1))), (F, 1))}
    if sess_up is not None:
        ups["sess"] = np.tile(sess_up, (F, 1))
    res = {u: np.stack([frame_measures(kp[k], V[k], U[k], lab) for k in range(F)]) for u, U in ups.items()}
    hip = {u: np.array([np.dot(kp[k][[9, 10]].mean(0) - kp[k][FEET].mean(0), U[k]) for k in range(F)])
           for u, U in ups.items()}
    knee = np.array([D3.frame_knee_angle(k) for k in kp])
    return res, hip, knee, nf


def aggregate(v, how, hip):
    v = np.asarray(v, float)
    if not np.isfinite(v).any():
        return np.nan
    s = np.sort(v[np.isfinite(v)])[::-1]
    if how == "max":
        return s[0]
    if how == "2nd":
        return s[min(1, len(s) - 1)]
    if how == "top3":
        return s[:3].mean()
    if how == "smooth":
        w = np.convolve(np.nan_to_num(v, nan=-9.0), np.ones(3) / 3, "valid")
        return w.max() if len(w) else s[0]
    k = int(np.nanargmin(hip))                                     # lowhip
    return float(np.nanmean(v[max(0, k - 1):k + 2]))


def main():
    out = Path(sys.argv[1])
    test = load_streams().get("test_competition")
    rows = [json.loads(ln) for ln in (out / "features.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    rows = [r for r in rows if r["competition"] != test and (r["decision"] == "good" or r["card"] == "red")
            and (out / "npz" / f"{r['id']}.npz").exists()]
    files = [out / "npz" / f"{r['id']}.npz" for r in rows]
    lab = vertex_labels(files)
    sess = lambda a: re.sub(r"_\d+$", "", a)                      # noqa: E731
    normals = {}
    for r, f in zip(rows, files):                                 # the session "up" needs every squat first
        with np.load(f) as z:
            kp = z["kp3d"].astype(np.float64)
        normals.setdefault(sess(r["id"]), []).extend(_normal(k[FEET], k[[9, 10]].mean(0)) for k in kp)
    sess_up = {s: _unit(np.median(np.array(v), 0)) for s, v in normals.items()}
    per = {}
    for r, f in zip(rows, files):
        res, hip, knee, _ = squat_measures(f, lab, sess_up[sess(r["id"])])
        per[r["id"]] = (res, hip, knee)
    ids = [r["id"] for r in rows]
    y = np.array([r["card"] == "red" for r in rows], int)
    comp = np.array([r["competition"] for r in rows])
    comps = sorted(set(comp))

    def value(a, up="frame", pts="joints", legs="mean", frames="max"):
        res, hip, _ = per[a]
        m = res[up][:, POINTS.index(pts)]
        m = {"mean": np.nanmean, "min": np.nanmin, "max": np.nanmax}[legs](m, axis=1)
        return aggregate(m, frames, hip[up])

    def vec(**kw):
        return np.array([value(a, **kw) for a in ids])

    def auc(x, mask=None):
        m = np.isfinite(x) & (np.ones(len(x), bool) if mask is None else mask)
        return roc_auc_score(y[m], -x[m]) if len(set(y[m])) == 2 else float("nan")

    rng = np.random.default_rng(0)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    boots = [np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]) for _ in range(2000)]

    def vs(score, base_score):                                   # paired bootstrap, scores: high = red
        d = np.array([roc_auc_score(y[i], score[i]) - roc_auc_score(y[i], base_score[i]) for i in boots])
        return f"{d.mean():+.3f} ({np.percentile(d, 2.5):+.3f} to {np.percentile(d, 97.5):+.3f})"

    base = vec()
    print("## 3D squat depth: tuning on the dev competitions\n")
    print(f"{len(ids)} squats ({int(y.sum())} depth red cards) of {', '.join(comps)}; the test competition "
          f"({test}) is not loaded. AUC depth red card vs good squat; difference to the fixed measure with a "
          "paired bootstrap 95 % interval.\n")
    head = "| variant | AUC | " + " | ".join(c[:24] for c in comps) + " | vs fixed measure |"
    print(head + "\n|" + "---|" * (len(comps) + 3))
    print(f"| fixed: frame / joints / mean / max | {auc(base):.3f} | "
          + " | ".join(f"{auc(base, comp == c):.3f}" for c in comps) + " | - |")
    for axis, opts in (("up", UPS), ("pts", POINTS), ("legs", LEGW), ("frames", FRAMES)):
        for o in opts:
            x = vec(**{axis: o})
            if np.allclose(np.nan_to_num(x), np.nan_to_num(base)):
                continue
            print(f"| {axis} = {o} | {auc(x):.3f} | " + " | ".join(f"{auc(x, comp == c):.3f}" for c in comps)
                  + f" | {vs(-x, -base)} |")
    grid = []
    for up, pts, legs, frames in itertools.product(UPS, POINTS, LEGW, FRAMES):
        grid.append((auc(vec(up=up, pts=pts, legs=legs, frames=frames)), up, pts, legs, frames))
    grid.sort(key=lambda g: -np.nan_to_num(g[0]))
    a = np.array([g[0] for g in grid])
    print(f"\nAll {len(grid)} combinations: AUC {np.nanmin(a):.3f} to {np.nanmax(a):.3f} (median {np.nanmedian(a):.3f}); "
          f"best {' / '.join(grid[0][1:])} {grid[0][0]:.3f}, "
          f"{vs(-vec(up=grid[0][1], pts=grid[0][2], legs=grid[0][3], frames=grid[0][4]), -base)} vs the fixed one "
          "(the best of 225 on the same squats: optimistic).")
    knee = np.array([np.nanmin(per[i][2]) for i in ids])
    z = lambda v: (v - np.nanmean(v)) / np.nanstd(v)               # noqa: E731
    both = z(knee) - z(base)
    print(f"\n- 3D knee angle (smallest around the bottom): AUC {roc_auc_score(y, knee):.3f} "
          + ", ".join(f"{c[:24]} {roc_auc_score(y[comp == c], knee[comp == c]):.3f}" for c in comps)
          + f"; vs the depth {vs(knee, -base)}")
    print(f"- depth and knee angle together (z-scores, equal weights): AUC {roc_auc_score(y, both):.3f}; "
          f"vs the depth {vs(both, -base)}; correlation {np.corrcoef(base, knee)[0, 1]:+.2f}")
    print("\nThe judges use the fixed depth and the knee angle (plj/depth3d.py), as two rules of the learned "
          "rule book; the rule book weighs them on the training competitions.")


if __name__ == "__main__":
    main()
