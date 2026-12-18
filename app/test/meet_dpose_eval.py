"""D-PoSE vs SAM 3D Body for squat depth, on the dev competitions ONLY (the test competition of configs/streams.yaml
is dropped before anything is read). Depth red cards vs good squats, the squats both models measured, same frames.

For each model the two measures the judges use (plj/depth3d.py): depth_3d (hip below the knee, thigh lengths, "up"
from the feet, deepest frame) and knee_angle_3d (smallest knee angle), alone and together (z-scores, equal
weights, as in meet_sam3d_tune.py), and the two models averaged. AUC, and the difference to SAM 3D Body with a
paired bootstrap 95 % interval (2000 resamples, red cards and good squats resampled apart).
Keep D-PoSE (alone or averaged with SAM 3D Body) only if the interval is above zero.

    python app/test/meet_dpose_eval.py <dpose out dir> <sam3d out dir> [--jobs jobs_all.json --sheet 12]  > dpose_vs_sam3d.md
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from plj import depth3d as D3  # noqa: E402
from plj.paths import load_streams  # noqa: E402
from meet_dpose import to_mhr70  # noqa: E402


def rows_of(out: Path, test: str) -> list:
    rows = [json.loads(ln) for ln in (out / "features.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    return [r for r in rows if r["competition"] != test and (r["decision"] == "good" or r["card"] == "red")]


def measures(kp3d: np.ndarray) -> tuple[float, float, int]:
    """depth_3d, knee_angle_3d and the deepest frame of one squat (frames x 70 x 3, MHR70 layout)."""
    f = D3.squat_features(kp3d)
    d = np.array([D3.frame_depth(k) for k in kp3d], float)
    return f["depth_3d"], f["knee_angle_3d"], int(np.nanargmax(d)) if np.isfinite(d).any() else 0


def sheet(path: Path, picks: list, jobs: dict, dp_dir: Path) -> None:
    """Deepest frame of each picked squat with D-PoSE's joints drawn (legs, hips, shoulders), 4 per row."""
    import cv2

    tiles = []
    for aid, text in picks:
        job = jobs.get(aid)
        if job is None:
            continue
        with np.load(dp_dir / "npz" / f"{aid}.npz") as z:
            kp3d, kp2d, t, box = z["kp3d"], z["kp2d"], z["t"], z["bbox"]
        k = measures(np.stack([to_mhr70(j) for j in kp3d]))[2]
        cap = cv2.VideoCapture(job["clip"])
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(float(t[k]) * fps)))
        ok, img = cap.read()
        cap.release()
        if not ok:
            continue
        if img.shape[1] != job["W"] or img.shape[0] != job["H"]:
            img = cv2.resize(img, (job["W"], job["H"]), interpolation=cv2.INTER_AREA)
        p = kp2d[k]
        for a, b in ((1, 4), (4, 7), (2, 5), (5, 8), (1, 2), (16, 17), (16, 1), (17, 2)):
            cv2.line(img, tuple(int(v) for v in p[a]), tuple(int(v) for v in p[b]), (0, 220, 255), 2, cv2.LINE_AA)
        cx, cy, s = box[k]
        x0, y0 = int(max(0, cx - s / 2)), int(max(0, cy - s / 2))
        tile = cv2.resize(img[y0:int(cy + s / 2), x0:int(cx + s / 2)], (320, 320))
        cv2.rectangle(tile, (0, 0), (320, 22), (0, 0, 0), -1)
        cv2.putText(tile, text, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(tile)
    if not tiles:
        return
    while len(tiles) % 4:
        tiles.append(np.zeros_like(tiles[0]))
    grid = np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)])
    cv2.imwrite(str(path), grid, [cv2.IMWRITE_JPEG_QUALITY, 88])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dpose")
    ap.add_argument("sam3d")
    ap.add_argument("--jobs", help="the jobs file, for the clips of the picture sheet")
    ap.add_argument("--sheet", type=int, default=0, help="squats on the picture sheet (multiple of 4)")
    a = ap.parse_args()
    dp_dir, sam_dir = Path(a.dpose), Path(a.sam3d)
    test = load_streams().get("test_competition")
    rows = [r for r in rows_of(dp_dir, test)
            if (dp_dir / "npz" / f"{r['id']}.npz").exists() and (sam_dir / "npz" / f"{r['id']}.npz").exists()]
    n_dp = len(rows_of(dp_dir, test))
    ids = [r["id"] for r in rows]
    y = np.array([r["card"] == "red" for r in rows], int)
    comp = np.array([r["competition"] for r in rows])
    comps = sorted(set(comp))
    dp, sam = np.full((len(ids), 2), np.nan), np.full((len(ids), 2), np.nan)
    for n, aid in enumerate(ids):
        with np.load(dp_dir / "npz" / f"{aid}.npz") as z:
            dp[n] = measures(np.stack([to_mhr70(j) for j in z["kp3d"].astype(np.float64)]))[:2]
        with np.load(sam_dir / "npz" / f"{aid}.npz") as z:
            sam[n] = measures(z["kp3d"].astype(np.float64))[:2]
    ok = np.isfinite(dp).all(1) & np.isfinite(sam).all(1)
    ids, y, comp, dp, sam = [i for i, k in zip(ids, ok) if k], y[ok], comp[ok], dp[ok], sam[ok]

    def z(v):
        return (v - v.mean()) / v.std()

    # scores: high = depth red card (shallow: small depth, large knee angle)
    S = {"SAM 3D Body depth": -sam[:, 0], "D-PoSE depth": -dp[:, 0],
         "SAM 3D Body knee angle": sam[:, 1], "D-PoSE knee angle": dp[:, 1],
         "SAM 3D Body depth + knee": z(sam[:, 1]) - z(sam[:, 0]), "D-PoSE depth + knee": z(dp[:, 1]) - z(dp[:, 0]),
         "both models, depth": -(z(sam[:, 0]) + z(dp[:, 0])),
         "both models, depth + knee": z(sam[:, 1]) - z(sam[:, 0]) + z(dp[:, 1]) - z(dp[:, 0])}
    base = {"D-PoSE depth": "SAM 3D Body depth", "D-PoSE knee angle": "SAM 3D Body knee angle",
            "D-PoSE depth + knee": "SAM 3D Body depth + knee", "both models, depth": "SAM 3D Body depth",
            "both models, depth + knee": "SAM 3D Body depth + knee"}
    rng = np.random.default_rng(0)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    boots = [np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]) for _ in range(2000)]

    def auc(s, m=None):
        m = np.ones(len(s), bool) if m is None else m
        return roc_auc_score(y[m], s[m]) if len(set(y[m])) == 2 else float("nan")

    def vs(s, b):
        d = np.array([roc_auc_score(y[i], s[i]) - roc_auc_score(y[i], b[i]) for i in boots])
        return d.mean(), np.percentile(d, 2.5), np.percentile(d, 97.5)

    def flagged(s):                       # good squats flagged at the cut that catches half of the red cards
        return float((s[y == 0] >= np.median(s[y == 1])).mean())

    print("## Squat depth: D-PoSE next to SAM 3D Body (dev competitions only)\n")
    print(f"{len(ids)} squats measured by both models ({int(y.sum())} depth red cards, {int((y == 0).sum())} good) "
          f"of {', '.join(comps)}; D-PoSE measured {n_dp} dev squats in all. The test competition ({test}) is not "
          "loaded. Same frames and same box around the lifter for both models.\n")
    print("AUC: how well the measure ranks depth red cards above good squats (0.5 = guessing, 1 = perfect). "
          "Flagged: share of good squats called shallow when the cut catches half of the red cards (lower is "
          "better). Difference to SAM 3D Body with a paired bootstrap 95 % interval.\n")
    head = "| measure | AUC | " + " | ".join(c[:26] for c in comps) + " | flagged | vs SAM 3D Body |"
    print(head + "\n|" + "---|" * (len(comps) + 4))
    verdict = []
    for name, s in S.items():
        cell = "-"
        if name in base:
            m, lo, hi = vs(s, S[base[name]])
            cell = f"{m:+.3f} ({lo:+.3f} to {hi:+.3f})"
            if lo > 0:
                verdict.append(name)
        print(f"| {name} | {auc(s):.3f} | " + " | ".join(f"{auc(s, comp == c):.3f}" for c in comps)
              + f" | {flagged(s):.0%} | {cell} |")
    rho_d = spearmanr(dp[:, 0], sam[:, 0]).correlation
    rho_k = spearmanr(dp[:, 1], sam[:, 1]).correlation
    print(f"\nAgreement between the models, rank correlation over the same squats: depth {rho_d:+.2f}, "
          f"knee angle {rho_k:+.2f}.")
    if verdict:
        print(f"\nBetter than SAM 3D Body with the interval above zero: {', '.join(verdict)}. Worth a full "
              "evaluation run with it in the judges (still decided on dev only).")
    else:
        print("\nNo D-PoSE measure beats SAM 3D Body with the interval above zero, so the judges keep SAM 3D Body. "
              "Report it as a tested alternative.")
    if a.sheet and a.jobs:
        jobs = {j["id"]: j for j in json.loads(Path(a.jobs).read_text(encoding="utf-8"))}
        q = max(1, a.sheet // 4)
        red, good = np.where(y == 1)[0], np.where(y == 0)[0]
        gap = np.abs(z(dp[:, 0]) - z(sam[:, 0]))
        picks = ([(i, "red card, D-PoSE calls it deep") for i in red[np.argsort(-dp[red, 0])][:q]]
                 + [(i, "good, D-PoSE calls it shallow") for i in good[np.argsort(dp[good, 0])][:q]]
                 + [(i, "models disagree most") for i in np.argsort(-gap)[:q]]
                 + [(i, "red card, caught") for i in red[np.argsort(dp[red, 0])][:q]])
        picks = [(ids[i], f"{ids[i]} {t} DP {dp[i, 0]:+.2f} SAM {sam[i, 0]:+.2f}") for i, t in picks]
        sheet(dp_dir / "sheet.jpg", picks, jobs, dp_dir)
        print(f"\nPicture sheet: sheet.jpg (deepest frame, D-PoSE joints in yellow; depth in thigh lengths, "
              "+ = hip below the knee).")


if __name__ == "__main__":
    main()
