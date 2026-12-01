"""Demo videos: the lift with the lifter's skeleton, the bar path and the verdicts.

    python -m plj.viz wc24_m93b_012 [more attempt ids]   ->  plj_shared/demo/<id>.mp4
    python -m plj.viz --sample 6                           ->  a few good lifts and no-lifts
"""

from __future__ import annotations

import argparse
import json
import warnings

import numpy as np

from .paths import SHARED_DIR, WORK_DIR, Logger
from .process import SKELETON

COL = {"good": (255, 255, 255), "no": (40, 40, 230)}
CARD = {"red": (40, 40, 230), "blue": (230, 120, 30), "yellow": (40, 220, 250), "-": (255, 255, 255),
        "good": (255, 255, 255)}


def load_rows() -> dict[str, dict]:
    rows = {}
    for p in WORK_DIR.glob("*_analysis.json"):
        for r in json.loads(p.read_text(encoding="utf-8")):
            rows[r["attempt_id"]] = r
    return rows


def predictions() -> dict[str, dict]:
    p = SHARED_DIR / "results" / "predictions.csv"
    if not p.exists():
        return {}
    import pandas as pd

    df = pd.read_csv(p)
    out = {}
    for model in ("rules-tuned", "transformer"):
        for _, r in df[df["model"] == model].iterrows():
            out.setdefault(r["attempt_id"], {})[model] = r.to_dict()
    return out


def render(r: dict, pred: dict | None, out_dir) -> str | None:
    import cv2

    from . import pose
    from .paths import POSE_DIR
    from .process import lifter_signals
    from .shots import clip_shots
    from .video import iter_frames

    if not r.get("found"):
        return None
    d = pose.load(POSE_DIR / r["stream_id"] / f"{r['attempt_id']}.npz")
    shots = clip_shots(r["clip"], d["t"]) or [(0, len(d["t"]) - 1)]
    sig, _, _ = lifter_signals(d, shots, r["lift"])
    t0 = r["t_lift_start"] - r["clip_t0"] - 1.0
    t1 = r["t_lift_end"] - r["clip_t0"] + 1.0
    idx = np.where((d["t"] >= t0) & (d["t"] <= t1))[0]
    if len(idx) < 5:
        return None
    # bar path in the image: the shoulders carry the bar in the squat, the hands otherwise
    bar = sig.mid("l_shoulder", "r_shoulder") if r["lift"] == "squat" else sig.mid("l_wrist", "r_wrist")
    # draw on the full-resolution stream when it is still on disk (clips are stored at 640x360)
    from .paths import raw_video
    from .video import probe

    src, offset, scale = r["clip"], 0.0, 1.0
    raw = raw_video(r["stream_id"])
    if raw is not None:
        src, offset, scale = raw, float(r["clip_t0"]), probe(raw)["width"] / float(d["meta"]["width"])
    bar = bar * scale
    out = out_dir / f"{r['attempt_id']}.mp4"
    fps = float(sig.fs)
    writer = None
    j = 0
    for t, fr in iter_frames(src, fps=fps, start=offset + float(d["t"][idx[0]]),
                             duration=float(d["t"][idx[-1]] - d["t"][idx[0]] + 0.05)):
        if j >= len(idx):
            break
        i = idx[j]
        fr = fr.copy()
        kp = sig.kps[i] * scale
        for a, b in SKELETON:
            if np.isfinite(kp[[a, b]]).all():
                cv2.line(fr, tuple(int(v) for v in kp[a]), tuple(int(v) for v in kp[b]), (60, 220, 60), 3)
        # bar path since the start of the window, within the current camera shot
        same = [m for m in idx[:j + 1] if sig.shot[m] == sig.shot[i] and np.isfinite(bar[m]).all()]
        pts = [(int(bar[m, 0]), int(bar[m, 1])) for m in same]
        for p, q in zip(pts[:-1], pts[1:]):
            cv2.line(fr, p, q, (0, 200, 255), 2)
        # panel
        cv2.rectangle(fr, (0, 0), (fr.shape[1], 64), (0, 0, 0), -1)
        cv2.putText(fr, f"{r['lift'].upper()}  {r['competition']} - {r['session']}", (12, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        lights = [r["light_1"], r["light_2"], r["light_3"]]
        cards = [r["card_1"], r["card_2"], r["card_3"]]
        cv2.putText(fr, "referees:", (12, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        for i, (li, ca) in enumerate(zip(lights, cards)):
            cx = 120 + 30 * i
            cv2.circle(fr, (cx, 46), 10, (255, 255, 255) if li == "white" else (40, 40, 230), -1)
            if li == "red":
                cv2.rectangle(fr, (cx - 5, 58), (cx + 5, 63), CARD.get(ca, (128, 128, 128)), -1)
        if pred:
            x = 240
            for name, p in pred.items():
                verdict = "NO LIFT" if p.get("pred_no") else "GOOD"
                cv2.putText(fr, f"{name}: {verdict}", (x, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                            (40, 40, 230) if p.get("pred_no") else (255, 255, 255), 2)
                x += 230
        if writer is None:
            writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (fr.shape[1], fr.shape[0]))
        writer.write(fr)
        j += 1
    if writer is not None:
        writer.release()
    return str(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("ids", nargs="*")
    ap.add_argument("--sample", type=int, default=0)
    args = ap.parse_args(argv)
    warnings.filterwarnings("ignore", category=RuntimeWarning)   # all-NaN slices are expected
    log = Logger("viz")
    rows = load_rows()
    preds = predictions()
    ids = list(args.ids)
    if args.sample:
        rng = np.random.default_rng(0)
        found = [a for a, r in rows.items() if r.get("found")]
        no = [a for a in found if rows[a]["decision"] == "no"]
        good = [a for a in found if rows[a]["decision"] == "good"]
        ids += list(rng.choice(no, min(len(no), args.sample // 2), replace=False))
        ids += list(rng.choice(good, min(len(good), args.sample - args.sample // 2), replace=False))
    out_dir = SHARED_DIR / "demo"
    out_dir.mkdir(parents=True, exist_ok=True)
    for a in ids:
        if a not in rows:
            log(f"{a}: unknown attempt id")
            continue
        p = render(rows[a], preds.get(a), out_dir)
        log(f"{a}: {p or 'lift not located, nothing to draw'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
