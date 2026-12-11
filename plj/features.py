"""Per-attempt features measured on the lift itself.

Every quantity that the rules talk about is measured directly:
    squat     depth (hip below knee; knee angle and thigh foreshortening at the
              bottom), knee lockout, downward bar movement during the ascent
    bench     elbow depth (elbows at or below the shoulders, side views only),
              pause on the chest, downward bar movement during the press, arm
              lockout, hips leaving the bench (side views only)
    deadlift  knee and hip lockout, downward bar movement, hitching, holding
              the top before lowering
Distances are in body units (see kinematics.py), angles in degrees, times in seconds.
"""

from __future__ import annotations

import numpy as np

from .kinematics import Signals, bar_signal, fill_gaps, torso_tilt

SEQ_JOINTS = ["l_shoulder", "r_shoulder", "l_elbow", "r_elbow", "l_wrist", "r_wrist",
              "l_hip", "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle"]


def _win(n: int, i: int, half: int) -> slice:
    return slice(max(0, i - half), min(n, i + half + 1))


def _nan(f, x, *a, **k):
    x = np.asarray(x, float)
    return float(f(x[np.isfinite(x)], *a, **k)) if np.isfinite(x).any() else float("nan")


def max_drawdown(y: np.ndarray) -> float:
    """Largest downward bar movement (increase of y) while the bar should be rising (y decreasing)."""
    best, run_min = 0.0, np.inf
    for v in y:
        if np.isnan(v):
            continue
        run_min = min(run_min, v)
        best = max(best, v - run_min)
    return float(best)


def plateau(t: np.ndarray, y: np.ndarray, k: int, tol: float) -> tuple[float, int, int]:
    """How long the bar stays within `tol` of its lowest position y[k] around index k:
    (duration, first index, last index)."""
    if not np.isfinite(y[k]):
        return float("nan"), k, k
    ym = np.asarray(y, float).copy()
    if len(y) >= 5:                                   # running median of 5 against keypoint jitter
        yp = np.r_[np.full(2, ym[0]), ym, np.full(2, ym[-1])]
        with np.errstate(all="ignore"):
            ym = np.nanmedian(np.vstack([yp[j:j + len(y)] for j in range(5)]), axis=0)
    low = ym >= ym[k] - tol
    a = b = k
    while a > 0 and low[a - 1]:
        a -= 1
    while b < len(low) - 1 and low[b + 1]:
        b += 1
    return float(t[b] - t[a]), a, b


def _limb_len(sig: Signals, a: str, b: str) -> np.ndarray:
    return np.linalg.norm(sig.p(a) - sig.p(b), axis=1) / sig.unit


def compute(sig: Signals, lift: str, seg: dict) -> dict:
    """Features of one attempt. `seg` = kinematics.find_lift() output."""
    t, fs = sig.t, sig.fs
    s, k, e = seg["start"], seg["key"], seg["end"]
    top = seg.get("top", e)
    n = len(t)
    y = bar_signal(sig, lift)
    half = max(1, int(round(0.25 * fs)))
    bw = _win(n, k, half)
    zs = sig.s[s:e + 1]
    f = {"lift": lift, "amplitude": seg.get("amplitude", np.nan), "duration": float(t[e] - t[s]),
         "torso_px": sig.L,
         "zoom_change": float(np.nanmax(zs) / np.nanmin(zs)) if np.isfinite(zs).any() else np.nan,
         "lift_shots": int(len(set(sig.shot[s:e + 1].tolist()) - {-1})),
         "kp_conf": float(np.nanmean(sig.conf[s:e + 1][:, [5, 6, 11, 12, 13, 14]]))}
    knee = sig.side_angle("hip", "knee", "ankle")
    hip = sig.side_angle("shoulder", "hip", "knee")
    elbow_min = sig.side_angle("shoulder", "elbow", "wrist", how="min")
    lock = slice(top, e + 1) if e > top else slice(max(k, e - int(0.4 * fs)), e + 1)

    if lift == "squat":
        dl = sig.dy(sig.p("l_hip"), sig.p("l_knee"))
        dr = sig.dy(sig.p("r_hip"), sig.p("r_knee"))
        both = np.vstack([dl, dr])
        comb = np.full(n, np.nan)
        ok = np.isfinite(both).any(axis=0)
        comb[ok] = np.nanmean(both[:, ok], axis=0)
        thigh = np.nanmean(np.vstack([_limb_len(sig, "l_hip", "l_knee"), _limb_len(sig, "r_hip", "r_knee")]), axis=0)
        standing = np.r_[thigh[max(0, s - int(fs)):s + 1], thigh[lock]]
        f.update({
            "depth_margin": _nan(np.max, comb[bw]),
            "depth_margin_l": _nan(np.max, dl[bw]), "depth_margin_r": _nan(np.max, dr[bw]),
            "knee_angle_bottom": _nan(np.min, knee[bw]),
            "thigh_ratio_bottom": _nan(np.min, thigh[bw]) / _nan(np.median, standing),
            "knee_angle_end": _nan(np.percentile, knee[lock], 80),
            "hip_angle_end": _nan(np.percentile, hip[lock], 80),
            "torso_tilt_bottom": _nan(np.median, torso_tilt(sig)[bw]),
            "descent_s": float(t[k] - t[s]), "ascent_s": float(t[top] - t[k]),
            "ascent_redip": max_drawdown(y[k:top + 1]),
            "min_ascent_speed": _nan(np.min, -np.gradient(fill_gaps(y[k:top + 1], n), t[k:top + 1])) if top - k > 2 else np.nan,
            "bottom_conf": float(np.nanmean(sig.conf[bw][:, [11, 12, 13, 14]])),
        })
    elif lift == "bench":
        # elbow depth and hips can only be judged when the camera sees the lifter from the side
        view_tilt = _nan(np.median, torso_tilt(sig)[bw])
        side_view = bool(np.isfinite(view_tilt) and 45 <= view_tilt <= 135)
        el = sig.dy(sig.p("l_elbow"), sig.p("l_shoulder"))
        er = sig.dy(sig.p("r_elbow"), sig.p("r_shoulder"))
        ml, mr = _nan(np.max, el[bw]), _nan(np.max, er[bw])
        hip_sh = sig.dy(sig.mid("l_hip", "r_hip"), sig.mid("l_shoulder", "r_shoulder"))
        pause_s, _, pause_end = plateau(t, y, k, tol=0.05)
        f.update({
            "view_tilt": view_tilt, "side_view": side_view,
            "elbow_margin": _nan(np.max, [ml, mr]) if side_view else np.nan,
            "elbow_margin_l": ml if side_view else np.nan, "elbow_margin_r": mr if side_view else np.nan,
            "elbow_angle_bottom": _nan(np.median, sig.side_angle("shoulder", "elbow", "wrist")[bw]),
            "pause_s": pause_s,
            "press_redip": max_drawdown(y[min(pause_end, top):top + 1]),   # from the end of the pause
            "elbow_angle_end": _nan(np.percentile, elbow_min[lock], 80),
            "wrist_asym_end": _nan(np.median, np.abs(sig.dy(sig.p("l_wrist"), sig.p("r_wrist"))[lock])),
            "hip_rise": (_nan(np.max, hip_sh[k] - hip_sh[k:top + 1]) if side_view and np.isfinite(hip_sh[k])
                         else np.nan),
            "descent_s": float(t[k] - t[s]), "press_s": float(t[top] - t[k]),
            "bottom_conf": float(np.nanmean(sig.conf[bw][:, [5, 6, 7, 8]])),
        })
    elif lift == "deadlift":
        hold = slice(k, max(k + 1, min(top + 1, k + int(0.5 * fs) + 1)))
        wr = sig.mid("l_wrist", "r_wrist")[:, 1]
        kn = sig.mid("l_knee", "r_knee")[:, 1]
        above_knee = wr[s:k + 1] < kn[s:k + 1]
        hitch = 0.0
        if above_knee.any():
            ka = knee[s:k + 1][above_knee]
            ka = ka[np.isfinite(ka)]
            if len(ka):
                hitch = float(np.max(np.maximum.accumulate(ka) - ka))
        v = np.gradient(fill_gaps(y, n), t)
        seen = not seg.get("partial", False)          # was the pull itself filmed?
        ended = not seg.get("open_end", False)        # were the end of the hold and the lowering filmed?
        f.update({
            "knee_angle_top": _nan(np.percentile, knee[hold], 80),
            "hip_angle_top": _nan(np.percentile, hip[hold], 80),
            "torso_tilt_top": _nan(np.median, torso_tilt(sig)[hold]),
            "pull_redip": max_drawdown(y[s:k + 1]) if seen else np.nan,
            "hitch_deg": hitch if seen else np.nan,
            "top_hold_s": float(t[top] - t[k]) if ended else np.nan,
            "lower_speed": _nan(np.max, v[top:]) if top < n - 1 and ended else np.nan,
            "lowered_frac": float(seg.get("lowered_frac", np.nan)) if ended else np.nan,   # ~1: bar back on the floor
            "pull_seen": float(seen),
            "pull_s": float(t[k] - t[s]) if seen else np.nan,
            "top_conf": float(np.nanmean(sig.conf[hold][:, [5, 6, 11, 12, 13, 14]])),
        })
    return f


def _channels(sig: Signals, lift: str, idx: slice) -> np.ndarray:
    """Channels of features.sequence for the frames idx: (C, n) with NaN where unseen."""
    hip = sig.mid("l_hip", "r_hip")[idx]
    u = sig.unit[idx]
    ch = []
    for j in SEQ_JOINTS:
        p = sig.p(j)[idx]
        ch.append((p[:, 0] - hip[:, 0]) / u)
        ch.append((p[:, 1] - hip[:, 1]) / u)
    bar = bar_signal(sig, lift)[idx]
    ch.append(bar - np.nanmin(bar) if np.isfinite(bar).any() else bar)
    ch.append(sig.side_angle("hip", "knee", "ankle")[idx] / 180.0)
    ch.append(sig.side_angle("shoulder", "hip", "knee")[idx] / 180.0)
    ch.append(sig.side_angle("shoulder", "elbow", "wrist")[idx] / 180.0)
    return np.vstack(ch)


DEC_WINDOW = (-12.0, 0.5)     # seconds around the decision lights
DEC_T = 100                   # 8 frames per second


def sequence_window(sig: Signals, lift: str, t0: float, t1: float, T: int = DEC_T) -> np.ndarray:
    """The same channels over a FIXED time window of the clip, [t0, t1] (clip seconds), at T
    evenly spaced moments - e.g. the 12 s before the decision lights. Unlike sequence() it
    does not depend on where the lift finder put the lift, and it keeps the real time scale.
    Moments where the lifter is not seen are zeros with mask 0 (last channel)."""
    X = _channels(sig, lift, slice(None))
    X = np.vstack([X, np.isfinite(X).all(axis=0).astype(float)[None]])
    tt = np.linspace(t0, t1, T)
    near = np.clip(np.searchsorted(sig.t, tt), 0, len(sig.t) - 1)
    prev = np.clip(near - 1, 0, len(sig.t) - 1)
    near = np.where(np.abs(sig.t[prev] - tt) < np.abs(sig.t[near] - tt), prev, near)
    out = X[:, near]
    inside = (tt >= sig.t[0] - 0.1) & (tt <= sig.t[-1] + 0.1)
    out[-1] = out[-1] * inside
    out = np.where(np.isfinite(out) & (out[-1:] > 0), out, 0.0)
    return out.astype(np.float32)


def sequence(sig: Signals, lift: str, seg: dict, T: int = 64) -> np.ndarray:
    """Fixed-length multichannel sequence of the lift for the learned judge.

    Channels: x,y of 12 body joints relative to the mid-hip of the same frame (body units),
    the lift signal, knee / hip / elbow angles (/180) and a validity mask. Shape (C, T).
    """
    s, e = seg["start"], seg["end"]
    X = _channels(sig, lift, slice(s, e + 1))
    mask = np.isfinite(X).all(axis=0).astype(float)
    X = np.vstack([X, mask[None]])
    src = np.linspace(0, 1, X.shape[1])
    dst = np.linspace(0, 1, T)
    out = np.zeros((X.shape[0], T))
    for c in range(X.shape[0]):
        v = X[c]
        ok = np.isfinite(v)
        out[c] = np.interp(dst, src[ok], v[ok]) if ok.sum() >= 2 else 0.0
    return out.astype(np.float32)
