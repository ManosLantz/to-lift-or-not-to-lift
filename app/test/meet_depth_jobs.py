"""Squat depth from the meet camera, step 1 of 3: the lifter's YOLO joints around the bottom of each squat
(t_lift_key +- 0.35 s), chosen as the project's pipeline does (shots, then plj.lifter per shot). Writes the jobs
for meet_depth.js (step 2); meet_depth_eval.py (step 3) compares BlazePose's depth with the pipeline's.
The same jobs feed SAM 3D Body (meet_sam3d.py). --deadlifts: every deadlift instead, frames of the hold at the top
(from the lockout, t_lift_key - 0.2 s, to the start of the lowering, t_lift_top, at most 1.5 s; up to 12 frames).

    python app/test/meet_depth_jobs.py <attempts.csv> <plj_data dir> <out.json> [attempt ids ... | ids.json | --squats | --deadlifts]
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from plj import lifter as lif  # noqa: E402
from plj import pose as P  # noqa: E402
from plj.process import sub_pose  # noqa: E402
from plj.shots import clip_shots  # noqa: E402

csv, data, out, *ids = sys.argv[1:]
LIFT = "deadlift" if ids == ["--deadlifts"] else "squat"
df = pd.read_csv(csv)
sq = df[(df["lift"] == LIFT) & df["t_lift_key"].notna()]
if len(ids) == 1 and ids[0].endswith(".json"):                   # a JSON list of attempt ids
    ids = json.loads(Path(ids[0]).read_text(encoding="utf-8"))
if ids and ids not in (["--squats"], ["--deadlifts"]):
    sq = sq[sq["attempt_id"].isin(ids)]
_num = lambda v: None if pd.isna(v) else float(v)               # noqa: E731
data = Path(data)
jobs, skipped = [], []
for _, r in sq.iterrows():
    aid = r["attempt_id"]
    sess = Path(str(r["clip"]).replace("\\", "/")).parent.name
    clip, npz = data / "clips" / sess / f"{aid}.mp4", data / "pose" / sess / f"{aid}.npz"
    if not (clip.exists() and npz.exists()):
        skipped.append(aid)
        continue
    d = P.variant(P.load(npz), "upright")
    t = d["t"]
    key = float(r["t_lift_key"] - r["clip_t0"])                 # clip time of the bottom (deadlift: the lockout)
    shots = clip_shots(clip, t)
    if LIFT == "deadlift":                                         # the hold, from the lockout to the lowering
        top = float(r["t_lift_top"] - r["clip_t0"]) if pd.notna(r.get("t_lift_top")) else key + 0.5
        near = [i for i in range(len(t)) if key - 0.2 <= t[i] <= min(max(top, key + 0.3), key + 1.5)]
        if len(near) > 12:
            near = [near[j] for j in np.unique(np.linspace(0, len(near) - 1, 12).round().astype(int))]
    else:
        near = [i for i in range(len(t)) if abs(t[i] - key) <= 0.35]
    frames = []
    for a, b in shots:
        if not any(a <= i <= b for i in near):
            continue
        sd = sub_pose(d, a, b)
        sel, _ = lif.select_lifter(sd, LIFT)
        if (sel >= 0).mean() < 0.5:
            continue
        k, c, _ = lif.lifter_arrays(sd, sel)
        for i in near:
            if not a <= i <= b:
                continue
            kk, cc = k[i - a], c[i - a]
            if not all(np.isfinite(kk[j]).all() and cc[j] > 0.2 for j in (5, 6, 11, 12, 13, 14)):
                continue                                           # shoulders, hips and knees needed for the crop
            frames.append({"i": int(i), "t": float(t[i]),
                               "kp": [[float(x) if np.isfinite(x) else None for x in kk[j]] + [float(c[i - a][j])] for j in range(17)]})
    if not frames:
        skipped.append(aid)
        continue
    jobs.append({"id": aid, "lift": LIFT, "clip": str(clip), "W": d["meta"]["width"], "H": d["meta"]["height"],
                 "key": key, "decision": r["decision"], "card": r["card"], "competition": r["competition"],
                 "depth_margin": _num(r["depth_margin"]), "frames": frames,
                 **({c: _num(r.get(c)) for c in ("knee_angle_top", "hip_angle_top", "torso_tilt_top")}
                    if LIFT == "deadlift" else {})})
Path(out).write_text(json.dumps(jobs), encoding="utf-8")
print(f"{len(jobs)} jobs, {len(skipped)} skipped (no clip/pose here or no lifter at the "
      f"{'top' if LIFT == 'deadlift' else 'bottom'})")
