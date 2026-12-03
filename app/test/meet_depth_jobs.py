"""Squat depth from the meet camera, step 1 of 3: the lifter's YOLO joints around the bottom of each squat
(t_lift_key +- 0.35 s), chosen as the project's pipeline does (shots, then plj.lifter per shot). Writes the jobs
for meet_depth.js (step 2); meet_depth_eval.py (step 3) compares BlazePose's depth with the pipeline's.

    python app/test/meet_depth_jobs.py <attempts.csv> <plj_data dir> <out.json> [attempt ids ... | ids.json | --squats]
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
df = pd.read_csv(csv)
sq = df[(df["lift"] == "squat") & df["t_lift_key"].notna()]
if len(ids) == 1 and ids[0].endswith(".json"):                   # a JSON list of attempt ids
    ids = json.loads(Path(ids[0]).read_text(encoding="utf-8"))
if ids and ids != ["--squats"]:
    sq = sq[sq["attempt_id"].isin(ids)]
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
    key = float(r["t_lift_key"] - r["clip_t0"])                 # clip time of the bottom
    shots = clip_shots(clip, t)
    near = [i for i in range(len(t)) if abs(t[i] - key) <= 0.35]
    frames = []
    for a, b in shots:
        if not any(a <= i <= b for i in near):
            continue
        sd = sub_pose(d, a, b)
        sel, _ = lif.select_lifter(sd, "squat")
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
    jobs.append({"id": aid, "clip": str(clip), "W": d["meta"]["width"], "H": d["meta"]["height"], "key": key,
                 "decision": r["decision"], "card": r["card"], "competition": r["competition"],
                 "depth_margin": None if pd.isna(r["depth_margin"]) else float(r["depth_margin"]), "frames": frames})
Path(out).write_text(json.dumps(jobs), encoding="utf-8")
print(f"{len(jobs)} jobs, {len(skipped)} skipped (no clip/pose here or no lifter at the bottom)")
