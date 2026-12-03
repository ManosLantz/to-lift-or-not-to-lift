"""Squat depth measured with a 3D body model, for the judges.

9_sam3d_depth.bat runs SAM 3D Body (Meta, 2025; app/test/meet_sam3d.py) on the frames around the bottom of each
squat and keeps the model's 70 keypoints in 3D (MHR70, camera space) per squat in
<shared>/results/sam3d/npz/<attempt id>.npz. Two features per squat come from them:

  depth_3d       how far the hip is below the knee at the deepest frame, in thigh lengths (+ = deeper, both legs
                 averaged). "Up" is the normal of the plane through the feet (toes and heels) in each frame, so
                 the camera's tilt does not matter. Rule book line ~ +0.07: the hip crease at the top of the knee.
  knee_angle_3d  the smallest knee angle around the bottom (hip-knee-ankle, degrees, both legs averaged)

From the meet camera, in front of the lifter, the thighs point at the lens and a 2D skeleton cannot see how deep
the hip is (AUC 0.63 for depth red cards); in 3D the thighs are no longer foreshortened (AUC 0.74-0.75).
Chosen on the dev competitions only (IPF Worlds 2024 and Juniors 2025, never the test meet; 3 Dec 2026,
app/test/meet_sam3d_tune.py): the measure fixed before the first run was kept, because 225 variants of it ("up",
points on the mesh surface for the IPF hip crease and top of the knee, legs, frames) all scored within noise of
it, and the 3D knee angle was added (as good alone; the two together a little better).

load() gives one row per squat with an .npz (attempt_id, depth_3d, knee_angle_3d), cached in
<shared>/depth3d.csv and rebuilt when the .npz files change; merge() adds them to the attempts only once the
full run is finished (complete(): the squats in results/sam3d/jobs_all.json have their .npz).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

COLS = ["depth_3d", "knee_angle_3d"]
FEET = list(range(15, 21))                    # MHR70: big toe, small toe, heel of each foot
LEGS = ((9, 11, 13), (10, 12, 14))            # MHR70: hip, knee, ankle (left, right)
MIN_COVERAGE = 0.8                             # share of the located squats needed to use the features
FULL_RUN = 0.97                                # share of the full run's squats done to call it finished (a clip
                                               # that cannot be read leaves a squat without its .npz)


def feet_up(kp: np.ndarray) -> np.ndarray | None:
    """Unit normal of the best plane through the six foot points, pointing from the feet towards the hips."""
    p = kp[FEET]
    if not np.isfinite(p).all() or not np.isfinite(kp[[9, 10]]).all():
        return None
    c = p.mean(0)
    _, s, vt = np.linalg.svd(p - c)
    if s[1] < 1e-6:
        return None
    n = vt[-1]
    return n if np.dot(kp[[9, 10]].mean(0) - c, n) > 0 else -n


def frame_depth(kp: np.ndarray) -> float:
    """Hip below the knee along the feet's "up", in thigh lengths, both legs averaged (+ = deeper)."""
    up = feet_up(kp)
    if up is None:
        return float("nan")
    v = []
    for h, k, _ in LEGS:
        thigh = np.linalg.norm(kp[k] - kp[h])
        if thigh > 1e-6:
            v.append(float(np.dot(kp[k] - kp[h], up)) / thigh)
    return float(np.mean(v)) if v else float("nan")


def frame_knee_angle(kp: np.ndarray) -> float:
    """Knee angle (hip-knee-ankle) in degrees, both legs averaged: 180 = straight leg."""
    v = []
    for h, k, a in LEGS:
        u1, u2 = kp[h] - kp[k], kp[a] - kp[k]
        n1, n2 = np.linalg.norm(u1), np.linalg.norm(u2)
        if n1 > 1e-6 and n2 > 1e-6:
            v.append(float(np.degrees(np.arccos(np.clip(np.dot(u1, u2) / (n1 * n2), -1.0, 1.0)))))
    return float(np.mean(v)) if v else float("nan")


def frame_hip_angle(kp: np.ndarray) -> float:
    """Hip angle (shoulder-hip-knee) in degrees, both sides averaged: 180 = standing straight."""
    v = []
    for s, (h, k, _) in zip((5, 6), LEGS):
        u1, u2 = kp[s] - kp[h], kp[k] - kp[h]
        n1, n2 = np.linalg.norm(u1), np.linalg.norm(u2)
        if n1 > 1e-6 and n2 > 1e-6:
            v.append(float(np.degrees(np.arccos(np.clip(np.dot(u1, u2) / (n1 * n2), -1.0, 1.0)))))
    return float(np.mean(v)) if v else float("nan")


def frame_torso_lean(kp: np.ndarray) -> float:
    """Angle of the torso (mid-hip to mid-shoulder) from the feet's "up", degrees: 0 = upright."""
    up = feet_up(kp)
    if up is None:
        return float("nan")
    t = kp[[5, 6]].mean(0) - kp[[9, 10]].mean(0)
    n = np.linalg.norm(t)
    return float(np.degrees(np.arccos(np.clip(np.dot(t, up) / n, -1.0, 1.0)))) if n > 1e-6 else float("nan")


def deadlift_features(kp3d: np.ndarray) -> dict:
    """kp3d: frames x 70 x 3 keypoints during the hold at the top of one deadlift -> the straightest knees and hips
    and the most upright torso seen (knees locked / standing erect)."""
    kp3d = np.asarray(kp3d, np.float64)
    out = {}
    for name, f, agg in (("knee_angle_top_3d", frame_knee_angle, np.nanmax), ("hip_angle_top_3d", frame_hip_angle,
                                                                              np.nanmax),
                         ("torso_lean_top_3d", frame_torso_lean, np.nanmin)):
        v = np.array([f(k) for k in kp3d], float)
        out[name] = float(agg(v)) if np.isfinite(v).any() else float("nan")
    return out


def squat_features(kp3d: np.ndarray) -> dict:
    """kp3d: frames x 70 x 3 keypoints around the bottom of one squat -> {depth_3d, knee_angle_3d}."""
    kp3d = np.asarray(kp3d, np.float64)
    d = np.array([frame_depth(k) for k in kp3d], float)
    a = np.array([frame_knee_angle(k) for k in kp3d], float)
    return {"depth_3d": float(np.nanmax(d)) if np.isfinite(d).any() else float("nan"),
            "knee_angle_3d": float(np.nanmin(a)) if np.isfinite(a).any() else float("nan")}


def build(npz_dir: str | Path):
    """One row per <attempt id>.npz in npz_dir."""
    import pandas as pd

    rows = []
    for f in sorted(Path(npz_dir).glob("*.npz")):
        try:
            with np.load(f) as z:
                kp = z["kp3d"]
        except Exception:                      # a file being written or cut short: skip it
            continue
        if len(kp):
            rows.append({"attempt_id": f.stem, **squat_features(kp)})
    return pd.DataFrame(rows, columns=["attempt_id"] + COLS)


def load(shared_dir: str | Path | None = None):
    """The 3D features of every squat done by 9_sam3d_depth.bat, or None if there are none."""
    import pandas as pd

    if shared_dir is None:
        from .paths import SHARED_DIR as shared_dir
    shared = Path(shared_dir)
    src, cache = shared / "results" / "sam3d" / "npz", shared / "depth3d.csv"
    files = list(src.glob("*.npz")) if src.is_dir() else []
    if not files:                              # the .npz files elsewhere (another computer): the cache alone
        return pd.read_csv(cache) if cache.exists() else None
    newest = max(f.stat().st_mtime for f in files)
    if cache.exists() and cache.stat().st_mtime >= newest:
        df = pd.read_csv(cache)
        if len(df) == len(files):
            return df
    df = build(src)
    try:
        df.to_csv(cache, index=False)
    except OSError:
        pass
    return df


def complete(shared_dir: str | Path | None = None) -> bool | None:
    """True when the squats of the full run (results/sam3d/jobs_all.json, written by 9_sam3d_depth.bat all) have
    their .npz (at least FULL_RUN of them), False when more are missing, None when the full run was never started."""
    import json

    if shared_dir is None:
        from .paths import SHARED_DIR as shared_dir
    sam = Path(shared_dir) / "results" / "sam3d"
    if not (sam / "jobs_all.json").exists():
        return None
    try:
        ids = {j["id"] for j in json.loads((sam / "jobs_all.json").read_text(encoding="utf-8"))}
    except (OSError, ValueError, KeyError, TypeError):
        return False
    have = {f.stem for f in (sam / "npz").glob("*.npz")}
    return bool(ids) and len(ids & have) >= FULL_RUN * len(ids)


def merge(df, d3=None, full_run: bool | None = None, min_coverage: float = MIN_COVERAGE):
    """df (attempts) with the 3D columns added when every squat has been through the 3D model (full_run: each
    squat the job builder could aim at has its .npz) or, without that information, when they cover enough of the
    located squats; else df without them. Returns (df, message). Only part of the squats done (e.g. the 292 of
    the depth test, which has every depth red card but only some good squats) would teach the judges that a
    measured squat is a suspicious one, and would flatter the test competition, so then they are left out."""
    df = df.drop(columns=[c for c in COLS if c in df.columns])
    if d3 is None or not len(d3):
        return df, "3D squat depth: not available (9_sam3d_depth.bat all)"
    out = df.merge(d3[["attempt_id"] + COLS], on="attempt_id", how="left")
    out.index = df.index
    sq = out["lift"] == "squat"
    if "found" in out:
        sq &= out["found"].fillna(False).astype(bool)
    n, have = int(sq.sum()), int((sq & out["depth_3d"].notna()).sum())
    if full_run is False:
        return df, (f"3D squat depth: {have} of {n} squats measured, the full run is not finished - not used "
                    f"(run 9_sam3d_depth.bat all again; it resumes)")
    if n == 0 or (full_run is None and have < min_coverage * n):
        return df, (f"3D squat depth: only {have} of {n} squats measured - not used "
                    f"(run 9_sam3d_depth.bat all first)")
    return out, f"3D squat depth (SAM 3D Body): {have} of {n} squats measured"
