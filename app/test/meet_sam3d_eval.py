"""Does SAM 3D Body's 3D hip-below-knee margin (meet_sam3d.py) tell depth red cards from good squats better than the
pipeline's YOLO depth_margin? AUC overall and per competition on the same squats, a paired bootstrap of the
difference, and three more measures:
  margin_sess   "up" = the median feet-plane normal over the whole session (the main camera does not move within
                a session, so this averages out per-frame errors in the feet)
  knee_angle_3d the smallest 3D knee angle around the bottom (plj/depth3d.py; added after tuning on the dev
                competitions, meet_sam3d_tune.py - its test-meet column is the held-out check)
  depth_knee    margin_feet and knee_angle_3d together (z-scores, equal weights)
Markdown on stdout; --sheet N also draws the model's joints on N squats' deepest frames (<out>/sheet.jpg).

    python app/test/meet_sam3d_eval.py <out dir of meet_sam3d.py> [--ids ids.json] [--jobs jobs.json --sheet 12]
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import sys

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from plj import depth3d as D3  # noqa: E402

HIP, KNEE = (9, 10), (11, 12)


def margin(kp, up):
    v = []
    for h, k in zip(HIP, KNEE):
        thigh = np.linalg.norm(kp[h] - kp[k])
        if thigh > 1e-6:
            v.append((np.dot(kp[k], up) - np.dot(kp[h], up)) / thigh)
    return float(np.mean(v)) if v else float("nan")


def session(aid: str) -> str:
    return re.sub(r"_\d+$", "", aid)


def load(out: Path) -> list:
    rows = [json.loads(ln) for ln in (out / "features.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    # per-session "up": the median of the per-frame feet normals (renormalised)
    ups = {}
    for r in rows:
        ups.setdefault(session(r["id"]), []).extend(u for u in r["up_feet"] if u is not None)
    sess_up = {s: (lambda m: m / np.linalg.norm(m))(np.median(np.array(u), axis=0)) for s, u in ups.items() if u}
    for r in rows:
        up = sess_up.get(session(r["id"]))
        r["margin_sess"] = r["knee_angle_3d"] = None
        if (out / "npz" / f"{r['id']}.npz").exists():
            with np.load(out / "npz" / f"{r['id']}.npz") as z:
                kp = z["kp3d"]
            r["knee_angle_3d"] = D3.squat_features(kp)["knee_angle_3d"]
            if up is not None:
                v = np.array([margin(k, up) for k in kp])
                r["margin_sess"] = float(np.nanmax(v)) if np.isfinite(v).any() else None
        r["red"] = int(r["card"] == "red")
    keep = [r for r in rows if (r["decision"] == "good" or r["card"] == "red") and r["depth_margin"] is not None]
    z = lambda k: (lambda v: ((v - np.nanmean(v)) / np.nanstd(v)))(np.array([np.nan if r[k] is None else r[k] for r in keep], float))  # noqa: E731
    for r, a, b in zip(keep, z("knee_angle_3d"), z("margin_feet")):
        r["depth_knee"] = float(b - a) if np.isfinite(a) and np.isfinite(b) else None   # + = deeper, like the margins
    return keep, sess_up


def auc(rs, key):
    rs = [r for r in rs if r.get(key) is not None and np.isfinite(r[key])]
    y = [r["red"] for r in rs]
    if len(set(y)) < 2:
        return float("nan"), len(rs)
    return roc_auc_score(y, [SIGN.get(key, -1) * r[key] for r in rs]), len(rs)   # shallower = more likely red


def boot(rs, a, b, n=2000):
    rs = [r for r in rs if all(r.get(k) is not None and np.isfinite(r[k]) for k in (a, b))]
    y = np.array([r["red"] for r in rs])
    va, vb = SIGN.get(a, -1) * np.array([r[a] for r in rs]), SIGN.get(b, -1) * np.array([r[b] for r in rs])
    rng = np.random.default_rng(0)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    d = []
    for _ in range(n):
        i = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        d.append(roc_auc_score(y[i], va[i]) - roc_auc_score(y[i], vb[i]))
    z = lambda v: (v - v.mean()) / v.std()
    return np.mean(d), np.percentile(d, 2.5), np.percentile(d, 97.5), roc_auc_score(y, z(va) + z(vb)), len(rs)


KEYS = ("depth_margin", "margin_cam", "margin_feet", "margin_sess", "knee_angle_3d", "depth_knee")
NAMES = {"depth_margin": "YOLO 2D (pipeline)", "margin_cam": "3D, camera up", "margin_feet": "3D, feet-plane up",
         "margin_sess": "3D, session feet up", "knee_angle_3d": "3D knee angle", "depth_knee": "3D depth + knee angle"}
SIGN = {"knee_angle_3d": 1}                                     # a larger knee angle = shallower


def table(rows, title):
    print(f"\n### {title}: {len(rows)} squats, {sum(r['red'] for r in rows)} depth red cards\n")
    comps = sorted({r["competition"] for r in rows})
    print("| measure | all | " + " | ".join(c[:28] for c in comps) + " |")
    print("|---|---|" + "---|" * len(comps))
    for k in KEYS:
        cells = [auc(rows, k)] + [auc([r for r in rows if r["competition"] == c], k) for c in comps]
        print(f"| {NAMES[k]} | " + " | ".join(f"{a:.3f} (n={n})" for a, n in cells) + " |")
    print()
    for k in KEYS[1:]:
        d, lo, hi, both, n = boot(rows, k, "depth_margin")
        print(f"- {NAMES[k]} - YOLO: {d:+.3f} (95% CI {lo:+.3f} to {hi:+.3f}, n={n}); both together {both:.3f}")
    for k in ("depth_margin", "margin_feet", "margin_sess"):
        g = np.array([r[k] for r in rows if not r["red"] and r.get(k) is not None], float)
        if len(g):
            print(f"- {NAMES[k]}: good squats measured above the IPF line (< 0.07): {np.mean(g < 0.07):.0%}")


def sheet(out: Path, rows: list, jobs_path: str, n: int):
    import cv2

    jobs = {j["id"]: j for j in json.loads(Path(jobs_path).read_text(encoding="utf-8"))}
    pick = [r for r in rows if r["red"]][: n // 2] + [r for r in rows if not r["red"]][: n - n // 2]
    tiles = []
    for r in pick:
        z = np.load(out / "npz" / f"{r['id']}.npz")
        k = r.get("margin_feet_frame") or 0
        j = jobs[r["id"]]
        cap = cv2.VideoCapture(j["clip"])
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(float(z["t"][k]) * (cap.get(cv2.CAP_PROP_FPS) or 25))))
        ok, im = cap.read()
        cap.release()
        if not ok:
            continue
        im = cv2.resize(im, (j["W"], j["H"]))
        p = z["kp2d"][k]
        for a, b in ((5, 9), (6, 10), (9, 10), (9, 11), (10, 12), (11, 13), (12, 14), (13, 17), (14, 20), (17, 15), (20, 18)):
            cv2.line(im, tuple(map(int, p[a])), tuple(map(int, p[b])), (0, 200, 255), 2)
        x0, y0, x1, y1 = z["bbox"][k].astype(int)
        t = im[max(0, y0):y1, max(0, x0):x1]
        t = cv2.resize(t, (int(t.shape[1] * 300 / max(1, t.shape[0])), 300))
        t = cv2.copyMakeBorder(t, 28, 0, 0, 6, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        cv2.putText(t, f"{'RED' if r['red'] else 'good'} 3D {r['margin_feet']:+.2f} yolo {r['depth_margin']:+.2f}", (3, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 200) if r["red"] else (30, 30, 30), 1, cv2.LINE_AA)
        tiles.append(t)
    if not tiles:
        return
    rows_img = []
    for i in range(0, len(tiles), 4):
        row = tiles[i:i + 4]
        h = max(t.shape[0] for t in row)
        rows_img.append(np.hstack([cv2.copyMakeBorder(t, 0, h - t.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255)) for t in row]))
    w = max(r.shape[1] for r in rows_img)
    img = np.vstack([cv2.copyMakeBorder(r, 0, 0, 0, w - r.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255)) for r in rows_img])
    cv2.imwrite(str(out / "sheet.jpg"), img)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--ids")
    ap.add_argument("--jobs")
    ap.add_argument("--sheet", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out)
    rows, sess_up = load(out)
    print("## Squat depth with SAM 3D Body (meet camera)\n")
    print("AUC for depth red cards vs good squats (1 = perfect, 0.5 = chance); deepest frame per squat; "
          "margins in thigh lengths, + = hip below the knee.")
    tilt = [np.degrees(np.arccos(np.clip(-u[1], -1, 1))) for u in sess_up.values()]
    if tilt:
        print(f"Camera tilt from the feet planes, per session: {min(tilt):.0f} to {max(tilt):.0f} degrees from vertical up.")
    if a.ids:
        ids = set(json.loads(Path(a.ids).read_text(encoding="utf-8")))
        table([r for r in rows if r["id"] in ids], "The meet depth test's squats")
    table(rows, "Every squat done")
    if a.sheet and a.jobs:
        sheet(out, rows, a.jobs, a.sheet)
        print(f"\nJoints drawn on {a.sheet} squats: {out / 'sheet.jpg'}")


if __name__ == "__main__":
    main()
