"""From the lifter's keypoints to clean signals, the lift type and the lift interval.

Image coordinates: x to the right, y DOWN. Broadcasts cut between cameras and
zoom inside a shot, so every quantity is computed shot by shot and distances are
expressed in BODY UNITS: pixels divided by the lifter's size in that shot times
a per-frame zoom factor `s(t)`.

  * zoom factor: follows body parts whose image length does not change when the
    lifter bends - shoulder width, hip width and the arms. A squat shortens the
    thighs and the torso in the image, a bench press the arms, so the per-frame
    median over the three groups is used. (The background cannot be used: in
    squat and bench broadcasts the spotters cover almost all of it.)
  * body size: torso length (mid-shoulder to mid-hip) while upright, or 1.4 x
    the shoulder width when the camera looks along the body (bench press from
    the head end), whichever is larger.

Lift signals, where a LARGER value always means a LOWER bar:
  * squat     shoulders relative to the ankles      (body units)
  * deadlift  wrists relative to the ankles         (body units)
  * bench     wrists relative to the shoulders      (body units; seen from the side,
              from behind the head or from above, the hands come down to the
              shoulders by about the same amount, so the lift can be followed
              across the camera cuts that bench broadcasts make during the lift)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import find_peaks, savgol_filter

from .pose import KP

LIFTS = ("squat", "bench", "deadlift")
MIN_CONF = 0.3
SCALE_GROUPS = [[("l_shoulder", "r_shoulder")],
                [("l_hip", "r_hip")],
                [("l_shoulder", "l_elbow"), ("r_shoulder", "r_elbow"), ("l_elbow", "l_wrist"), ("r_elbow", "r_wrist")]]
ANCHOR_MIN_S = 2.5      # seconds of visible ankles needed to anchor the squat / deadlift bar signal
MIN_PROMINENCE = {"squat": 0.12, "bench": 0.12, "deadlift": 0.3}
PLAUSIBLE_AMPLITUDE = {"squat": 1.3, "bench": 0.8, "deadlift": 1.2}   # typical full movement (body units)


def fill_gaps(x: np.ndarray, max_gap: int) -> np.ndarray:
    """Linear interpolation over NaN runs of at most `max_gap` samples (edges: nearest value)."""
    x = np.asarray(x, float).copy()
    n = len(x)
    ok = ~np.isnan(x)
    if ok.sum() < 2:
        return x
    idx = np.arange(n)
    interp = np.interp(idx, idx[ok], x[ok])
    i = 0
    while i < n:
        if np.isnan(x[i]):
            j = i
            while j < n and np.isnan(x[j]):
                j += 1
            if j - i <= max_gap:
                x[i:j] = interp[i:j]
            i = j
        else:
            i += 1
    return x


def smooth(x: np.ndarray, win: int, order: int = 2) -> np.ndarray:
    """Savitzky-Golay on every NaN-free run long enough for the window."""
    x = np.asarray(x, float)
    out = x.copy()
    win = max(order + 3 if order % 2 == 0 else order + 2, win | 1)
    n = len(x)
    i = 0
    while i < n:
        if np.isnan(x[i]):
            i += 1
            continue
        j = i
        while j < n and not np.isnan(x[j]):
            j += 1
        if j - i >= win:
            out[i:j] = savgol_filter(x[i:j], win, order)
        i = j
    return out


def median3(x: np.ndarray) -> np.ndarray:
    """Running median of 3 (removes single-frame keypoint jumps), NaN-aware."""
    x = np.asarray(x, float)
    if len(x) < 3:
        return x.copy()
    st = np.vstack([np.r_[x[0], x[:-1]], x, np.r_[x[1:], x[-1]]])
    out = x.copy()
    ok = np.isfinite(st).all(axis=0)
    out[ok] = np.median(st[:, ok], axis=0)
    return out


def median_filter(x: np.ndarray, k: int) -> np.ndarray:
    """Running median of odd length k, NaN-aware (NaN where the window has no finite value)."""
    x = np.asarray(x, float)
    h = k // 2
    xp = np.r_[np.full(h, np.nan), x, np.full(h, np.nan)]
    st = np.vstack([xp[j:j + len(x)] for j in range(k)])
    out = np.full(len(x), np.nan)
    ok = np.isfinite(st).any(axis=0) & np.isfinite(x)
    if ok.any():
        out[ok] = np.nanmedian(st[:, ok], axis=0)
    return out


def angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Angle ABC in degrees for (T,2) arrays (NaN-safe)."""
    v1, v2 = a - b, c - b
    cos = np.sum(v1 * v2, axis=-1) / (np.linalg.norm(v1, axis=-1) * np.linalg.norm(v2, axis=-1) + 1e-9)
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


@dataclass
class Signals:
    t: np.ndarray            # (T,) seconds
    kps: np.ndarray          # (T,17,2) cleaned pixels, NaN where unknown
    conf: np.ndarray         # (T,17)
    unit: np.ndarray         # (T,) pixels per body unit (NaN where the lifter is not visible)
    s: np.ndarray            # (T,) zoom factor inside the frame's shot (median 1)
    shot: np.ndarray         # (T,) index of the camera shot (-1 = lifter not in this frame)
    L: float                 # body size in pixels in the main shot (for reporting)
    fs: float                # samples per second

    def p(self, name: str) -> np.ndarray:
        return self.kps[:, KP[name]]

    def mid(self, a: str, b: str) -> np.ndarray:
        pa, pb = self.p(a), self.p(b)
        m = (pa + pb) / 2
        return np.where(np.isnan(m), np.where(np.isnan(pa), pb, pa), m)

    def dy(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """(a_y - b_y) in body units, per frame (positive: a is below b)."""
        return (a[:, 1] - b[:, 1]) / self.unit

    def side_angle(self, a: str, b: str, c: str, how: str = "mean") -> np.ndarray:
        left = angle(self.p("l_" + a), self.p("l_" + b), self.p("l_" + c))
        right = angle(self.p("r_" + a), self.p("r_" + b), self.p("r_" + c))
        stack = np.vstack([left, right])
        out = np.full(stack.shape[1], np.nan)
        ok = np.isfinite(stack).any(axis=0)
        if ok.any():
            out[ok] = (np.nanmin if how == "min" else np.nanmean)(stack[:, ok], axis=0)
        return out


def zoom_factor(k: np.ndarray, fs: float) -> np.ndarray:
    """Per-frame zoom relative to the shot's typical framing (median 1), from body
    parts that keep their image length while the lifter bends (see module doc)."""
    T = len(k)
    groups = []
    for segs in SCALE_GROUPS:
        ratios = []
        for a, b in segs:
            seg = np.linalg.norm(k[:, KP[a]] - k[:, KP[b]], axis=1)
            if np.isfinite(seg).sum() < max(5, 0.2 * T):
                continue
            ref = np.nanmedian(seg)
            if ref > 1:
                ratios.append(seg / ref)
        if ratios:
            st = np.vstack(ratios)
            g = np.full(T, np.nan)
            ok = np.isfinite(st).any(axis=0)
            g[ok] = np.nanmedian(st[:, ok], axis=0)
            groups.append(g)
    if not groups:
        return np.ones(T)
    st = np.vstack(groups)
    s = np.full(T, np.nan)
    ok = np.isfinite(st).any(axis=0)
    s[ok] = np.nanmedian(st[:, ok], axis=0)
    if np.isnan(s).all():
        return np.ones(T)
    s = fill_gaps(s, T)
    win = max(5, int(round(1.5 * fs)) | 1)
    if len(s) >= win:
        s = savgol_filter(s, win, 1)          # zooms are slow; keep only the trend
    s = np.clip(s, 0.2, 5.0)
    return s / np.median(s)


def body_size(k: np.ndarray, s: np.ndarray) -> float:
    """Lifter size in pixels at the shot's typical zoom (see module doc)."""
    sh = (k[:, KP["l_shoulder"]] + k[:, KP["r_shoulder"]]) / 2
    hp = (k[:, KP["l_hip"]] + k[:, KP["r_hip"]]) / 2
    torso = np.linalg.norm(sh - hp, axis=1) / s
    width = np.linalg.norm(k[:, KP["l_shoulder"]] - k[:, KP["r_shoulder"]], axis=1) / s
    cands = []
    if np.isfinite(torso).sum() >= 3:
        cands.append(np.nanpercentile(torso, 75))
    if np.isfinite(width).sum() >= 3:
        cands.append(1.4 * np.nanpercentile(width, 75))
    return float(max(cands)) if cands else float("nan")


def make_signals(t: np.ndarray, kps: np.ndarray, conf: np.ndarray, shots: list[tuple[int, int]] | None = None,
                 smooth_s: float = 0.3, max_gap_s: float = 0.5) -> Signals:
    """Clean keypoints and body units, shot by shot. `shots` = index ranges (inclusive)
    in which `kps` belongs to the lifter (default: everything is one shot)."""
    t = np.asarray(t, float)
    T = len(t)
    fs = 1.0 / np.median(np.diff(t)) if T > 1 else 15.0
    if shots is None:
        shots = [(0, T - 1)]
    k = np.full((T, 17, 2), np.nan)
    s = np.full(T, np.nan)
    unit = np.full(T, np.nan)
    shot = np.full(T, -1, int)
    win = max(5, int(round(smooth_s * fs)) | 1)
    gap = int(round(max_gap_s * fs))
    sizes = []
    for si, (a, b) in enumerate(shots):
        kk = kps[a:b + 1].astype(float).copy()
        kk[conf[a:b + 1] < MIN_CONF] = np.nan
        if not np.isfinite(kk).any():
            continue
        for j in range(17):
            for c in range(2):
                kk[:, j, c] = smooth(fill_gaps(median3(kk[:, j, c]), gap), win)
        ss = zoom_factor(kk, fs)
        size = body_size(kk, ss)
        k[a:b + 1] = kk
        if np.isfinite(size) and size > 1:
            s[a:b + 1] = ss
            unit[a:b + 1] = ss * size
            shot[a:b + 1] = si
            sizes.append((b - a + 1, size))
    L = float(max(sizes)[1]) if sizes else float("nan")
    return Signals(t=t, kps=k, conf=np.asarray(conf, float), unit=unit, s=s, shot=shot, L=L, fs=fs)


# ----------------------------------------------------------------------------- lift type

def torso_tilt(sig: Signals) -> np.ndarray:
    """Angle between the shoulder->hip direction and image-down, in degrees.
    0 = upright, 90 = lying across the image (side view), 180 = hips above the
    shoulders in the image (bench seen from the lifter's feet)."""
    v = sig.mid("l_hip", "r_hip") - sig.mid("l_shoulder", "r_shoulder")
    return np.degrees(np.arctan2(np.abs(v[:, 0]), v[:, 1]))


def _longest_run(mask: np.ndarray) -> int:
    best = cur = 0
    for m in mask:
        cur = cur + 1 if m else 0
        best = max(best, cur)
    return best


def classify_lift(sig: Signals) -> tuple[str, dict]:
    """Squat / bench / deadlift from posture during the main movement."""
    tilt = torso_tilt(sig)
    lying = _longest_run(np.nan_to_num(tilt) > 70) / sig.fs
    info = {"lying_s": round(lying, 2)}
    if lying >= 2.0:
        return "bench", info | {"confidence": float(min(1.0, lying / 4))}
    sh = sig.mid("l_shoulder", "r_shoulder")
    wr = sig.mid("l_wrist", "r_wrist")
    an = sig.mid("l_ankle", "r_ankle")
    # bar height proxy: shoulders above the ankles; the lowest point of the main movement
    h = sig.dy(an, sh) if np.isfinite(an).any() else -sh[:, 1] / sig.unit
    hf = fill_gaps(h, len(h))
    if np.isnan(hf).all() or not np.isfinite(sig.L):
        return "unknown", info | {"confidence": 0.0}
    peaks, props = find_peaks(np.nan_to_num(-hf, nan=np.nanmin(-hf)), prominence=0.25)
    k = int(peaks[np.argmax(props["prominences"])]) if len(peaks) else int(np.nanargmin(hf))
    lo, hi = max(0, k - int(0.3 * sig.fs)), min(len(hf), k + int(0.3 * sig.fs) + 1)
    rel = sig.dy(wr, sh)[lo:hi]
    rel = float(np.nanmedian(rel)) if np.isfinite(rel).any() else float("nan")
    info["wrist_below_shoulder_at_low_point"] = round(rel, 3) if np.isfinite(rel) else None
    if not np.isfinite(rel):
        return "unknown", info | {"confidence": 0.0}
    lift = "squat" if rel < 0.6 else "deadlift"
    return lift, info | {"confidence": float(min(1.0, abs(rel - 0.6) / 0.3))}


def enforce_session_order(lifts: list[str], conf: list[float], gaps: list[float] | None = None,
                          cyclic: bool = False) -> list[str]:
    """In a session every flight squats, then benches, then deadlifts: the lift
    type along the attempt order is non-decreasing. Find the labelling that
    follows this order and disagrees least (confidence-weighted) with the
    per-attempt guesses.
    gaps[i] = seconds between attempt i-1 and i: changing lift costs nothing at a
    long break (>= 10 min) and as much as one confident wrong guess right after
    the previous attempt.
    cyclic: the stream may hold several sessions (deadlift -> squat of the next
    group); lifts then change only to the next one in the cycle."""
    n = len(lifts)
    if n == 0:
        return []
    order = {l: i for i, l in enumerate(LIFTS)}
    cost = np.zeros((n, 3))
    for i, (l, c) in enumerate(zip(lifts, conf)):
        if l in order:
            cost[i] = 0.2 + c
            cost[i, order[l]] = 0.0
    switch = np.zeros(n)
    if gaps is not None:
        switch = 1.2 - 1.2 * np.clip(np.asarray(gaps, float) / 600.0, 0.0, 1.0)
    dp = np.full((n, 3), np.inf)
    back = np.zeros((n, 3), int)
    dp[0] = cost[0]
    for i in range(1, n):
        for s in range(3):
            if cyclic:
                prev = {s: dp[i - 1, s], (s - 1) % 3: dp[i - 1, (s - 1) % 3] + switch[i]}
            else:
                prev = {p: dp[i - 1, p] + (switch[i] if p < s else 0.0) for p in range(s + 1)}
            p = min(prev, key=lambda q: (prev[q], q != s)) if cyclic else min(prev, key=lambda q: (prev[q], q))
            back[i, s] = p
            dp[i, s] = prev[p] + cost[i, s]
    s = int(np.argmin(dp[-1]))
    out = [s]
    for i in range(n - 1, 0, -1):
        s = back[i, s]
        out.append(s)
    return [LIFTS[s] for s in reversed(out)]


def blocks_from_gaps(times: list[float], min_gap_s: float = 300.0, min_block: int = 6) -> list[str] | None:
    """Split a session's decision times at its two longest breaks (warm-up breaks
    between squat, bench and deadlift). None if the breaks are not clear."""
    t = np.asarray(times, float)
    if len(t) < 3 * min_block:
        return None
    gaps = np.diff(t)
    order = np.argsort(-gaps)[:2]
    if len(order) < 2 or gaps[order].min() < min_gap_s:
        return None
    a, b = sorted(order)
    sizes = [a + 1, b - a, len(t) - b - 1]
    if min(sizes) < min_block:
        return None
    return ["squat"] * (a + 1) + ["bench"] * (b - a) + ["deadlift"] * (len(t) - b - 1)


# ----------------------------------------------------------------------------- the lift itself

def bar_signal(sig: Signals, lift: str) -> np.ndarray:
    """Lift signal (larger = lower bar), see module doc.

    Squat and deadlift are anchored on the ankles; frames where the ankles are not
    visible (close-ups during the walk-out) are NaN. Only when the ankles are
    visible for less than ANCHOR_MIN_S in the whole clip is the unanchored image
    position used instead."""
    sh = sig.mid("l_shoulder", "r_shoulder")
    if lift == "bench":
        y = sig.dy(sig.mid("l_wrist", "r_wrist"), sh)
        return np.where(y > 0.4, np.nan, y)               # hands far below the shoulders: not on the bar
    part = sh if lift == "squat" else sig.mid("l_wrist", "r_wrist")   # bar on the back / in the hands
    anchored = sig.dy(part, sig.mid("l_ankle", "r_ankle"))
    if np.isfinite(anchored).sum() >= ANCHOR_MIN_S * sig.fs:
        return anchored
    return part[:, 1] / sig.unit


def runs(valid: np.ndarray, min_len: int = 1) -> list[tuple[int, int]]:
    """(first, last) index of every run of True of at least `min_len` samples."""
    out, start = [], None
    for i, v in enumerate(list(valid) + [False]):
        if v and start is None:
            start = i
        elif not v and start is not None:
            if i - start >= min_len:
                out.append((start, i - 1))
            start = None
    return out


def timing_prior(gap_key_s: float, gap_top_s: float, lift: str = "", open_end: bool = False) -> float:
    """Plausibility of a lift whose key moment (bottom / lockout) comes gap_key_s seconds,
    and whose return to the top comes gap_top_s seconds, before the decision lights.
    The referees decide after the key moment; in a failed lift the lights can come while
    the spotters are still taking the bar, so a late return to the top costs less.
    Deadlift: the lights come a few seconds after the bar starts going down (no rack, no
    spotters); bending down to the bar during the set-up looks like a lowering but comes
    much earlier.
    Bench: the lights come 1-4 s after the lockout (after the rack command); a movement that
    ended more than ~5 s before them is the lifter setting up, the hand-off or the unrack
    (3 Dec 2026: a third of the bench lifts were found 7-15 s before the lights, where the
    judges were at chance, while a later press was among the candidates).
    Open-ended deadlift (the broadcast cut away during the hold, see _candidates): its lockout
    must come at least 2 s before the lights, as in 99 % of the clean good deadlifts (hold,
    "down", lowering, then the lights); a later rise into a cut is the lifter standing up
    after putting the bar down, so it gets 0 = not a candidate (9 Dec 2026, full pose files:
    a 0.1 weight still let it win in 5 failed pulls whose real pull was not found, where the
    picture then showed the lifter walking away)."""
    p = 1.0
    if gap_key_s < 0.8:
        p *= 0.15
    elif gap_key_s > 15.0:
        p *= float(np.exp(-(gap_key_s - 15.0) / 3.0))
    if gap_top_s < 0.5:
        p *= 0.5
    if lift == "deadlift" and gap_top_s > 6.0:
        p *= float(np.exp(-(gap_top_s - 6.0) / 2.0))
    if lift == "bench" and gap_top_s > 5.0:
        p *= float(np.exp(-(gap_top_s - 5.0) / 2.0))
    if open_end and gap_key_s < 2.0:
        return 0.0
    return p


MIN_DURATION = {"squat": 1.0, "bench": 1.2, "deadlift": 0.6}    # start -> top (deadlift: start -> lockout)


def posture_ok(sig: Signals, lift: str, c: dict) -> bool:
    """Does the candidate look like the lift at its key moment? (Walking, setting up
    and racking also move the body; NaN = cannot tell = accepted.)
        squat     at the bottom the hips are near knee height
        bench     arms up at the start, hands near shoulder height at the bottom (bar on the chest)
        deadlift  at the start the hands are about knee height or lower (bar on the floor)"""
    k, s0 = c["key"], c["start"]
    if lift == "squat":
        v = sig.dy(sig.mid("l_hip", "r_hip"), sig.mid("l_knee", "r_knee"))[k]
        return not (v < -0.45)
    if lift == "bench":
        v = sig.dy(sig.mid("l_wrist", "r_wrist"), sig.mid("l_shoulder", "r_shoulder"))
        return not (v[k] < -0.5 or v[s0] > -0.25)        # arms up at the start, bar down at the bottom
    if c.get("partial"):                                  # the pull itself was not seen
        return True
    v = sig.dy(sig.mid("l_wrist", "r_wrist"), sig.mid("l_knee", "r_knee"))[s0]
    return not (v < -0.15)


LOWERED = {True: 1.0, None: 0.6, False: 0.25}   # deadlift: the bar goes back to the floor after the hold


def find_lift(sig: Signals, lift: str, y: np.ndarray | None = None, t_ref: float | None = None) -> dict | None:
    """Indices of the start, key frame (bottom; lockout for the deadlift), top and end of the lift.

    Candidates are the most prominent movements in every stretch where the lift
    signal is measurable; they are ranked by size (up to a typical full movement),
    completeness and timing relative to the decision lights at clip time t_ref."""
    if y is None:
        y = bar_signal(sig, lift)
    fs = sig.fs
    yf = fill_gaps(y, int(round(0.5 * fs)))
    if lift == "bench":                       # hands-vs-shoulders jumps when a keypoint is misplaced
        yf = median_filter(yf, 5)
    best = None
    for a, b in runs(np.isfinite(yf), int(1.5 * fs)):
        # meet clips only (t_ref = the lights): a deadlift whose lockout runs into the end of the
        # stretch (the broadcast cuts away during the hold) is a candidate too, see _candidates
        for c in _candidates(yf[a:b + 1], lift, fs, open_end=t_ref is not None):
            for key in ("start", "key", "top", "end"):
                c[key] += a
            amp, cap = c["amplitude"], PLAUSIBLE_AMPLITUDE[lift]
            size = min(amp, cap) / cap if amp <= 1.6 * cap else 0.3 * cap / amp
            c["complete"] = bool(c["start"] > a and c["top"] < b)
            prior = 1.0 if t_ref is None else timing_prior(t_ref - float(sig.t[c["key"]]), t_ref - float(sig.t[c["top"]]), lift,
                                                           open_end=c.get("open_end", False))
            if prior == 0.0:                  # ruled out (a stand-up into a cut), not just unlikely
                continue
            dur = sig.t[c["key"] if lift == "deadlift" else c["top"]] - sig.t[c["start"]]
            dur_ok = dur >= MIN_DURATION[lift] or c.get("partial", False)
            c["posture_ok"] = posture_ok(sig, lift, c)
            c["score"] = (size * (1.0 if c["complete"] else 0.5) * prior * (1.0 if dur_ok else 0.3)
                          * (1.0 if c["posture_ok"] else 0.3) * LOWERED.get(c.get("lowered", True), 1.0))
            if best is None or c["score"] > best["score"]:
                best = c
    return best


def _candidates(yf: np.ndarray, lift: str, fs: float, max_peaks: int = 3, open_end: bool = False) -> list[dict]:
    """Movements in one measurable stretch yf. Deadlift with open_end: the stretch may also END
    with the lifter at lockout (the broadcast cuts to a close-up or another camera during the
    hold, 9 Dec 2026: 37 of the 62 deadlifts found > 7 s before the lights had their real pull
    in the last 7 s, cut off this way, so it was never a candidate). A virtual floor sample after
    the stretch lets such a lockout count, as an OPEN-ENDED candidate: its lowering is unseen
    (lowered None) and it is incomplete, like the PARTIAL candidates at the start."""
    n = len(yf)
    if lift == "deadlift":
        max_peaks = 5                           # set-up, pull, standing up after letting go, ...
    out = []
    if lift in ("squat", "bench"):
        peaks, props = find_peaks(yf, prominence=MIN_PROMINENCE[lift])
        for i in np.argsort(-props["prominences"])[:max_peaks]:
            k = int(peaks[i])
            lb, rb = int(props["left_bases"][i]), int(props["right_bases"][i])
            top_before = np.min(yf[lb:k + 1])
            top_after = np.min(yf[k:rb + 1])
            depth = yf[k] - top_before
            s = k
            while s > lb and yf[s - 1] > top_before + 0.08 * depth:
                s -= 1
            e = k
            while e < rb and yf[e + 1] > top_after + 0.08 * (yf[k] - top_after):
                e += 1
            top = e                                   # back at the top
            e = min(n - 1, e + int(0.6 * fs))         # include the lockout
            out.append({"start": int(s), "key": k, "top": int(top), "end": int(e), "amplitude": float(depth)})
        return out
    # deadlift: the bar rises from the floor to lockout, then is lowered back to the floor.
    # The stretch may begin with the lifter already at lockout (the pull was filmed in a
    # close-up of the feet or the plates): a virtual floor sample in front lets such a lockout
    # count, as a PARTIAL candidate whose pull was not seen.
    yp = np.r_[np.max(yf[:max(1, int(4 * fs))]), yf]
    if open_end:
        yp = np.r_[yp, np.max(yf)]               # virtual floor after the stretch (index n + 1)
    peaks, props = find_peaks(-yp, prominence=MIN_PROMINENCE[lift])
    for i in np.argsort(-props["prominences"])[:max_peaks]:
        k = int(peaks[i])
        lb, rb = int(props["left_bases"][i]), int(props["right_bases"][i])
        floor_before = np.max(yp[lb:k + 1])
        rise = floor_before - yp[k]
        # lockout = first time the bar is (nearly) at the top: a hold makes the peak a plateau,
        # and shrugging or leaning back during the hold must not count as the lockout
        k = min(k, int(np.argmax(yp[lb:k + 1] <= yp[k] + 0.08 * rise)) + lb)
        s = k
        while s > lb and yp[s - 1] < floor_before - 0.05 * rise:
            s -= 1
        # end of the hold: the bar starts going back down (at most 4 s after the top)
        e = k
        while e < min(rb, k + int(4 * fs)) and e + 1 <= n and yp[e + 1] < yp[k] + 0.1 * rise:
            e += 1
        top = e
        # lowered: within 2.5 s after the hold the hands go most of the way back down. Standing
        # up after letting go of the bar (after a failed pull, or after the lowering) also lifts
        # the hands to the thighs, but nothing brings them down again. None = not enough frames.
        # (Only real samples, 1..n, count: never the virtual floor after an open end.)
        after = yp[top:min(n + 1, top + int(2.5 * fs) + 1)]
        lowered_frac = float((np.max(after) - yp[k]) / rise) if rise > 0 else float("nan")
        lowered = None if len(after) < int(1.0 * fs) and lowered_frac < 0.6 else bool(lowered_frac >= 0.6)
        partial = s <= 1                          # the rise starts at the first real frame or before
        opened = bool(open_end and top >= n - int(0.2 * fs) and lowered is not True)
        if opened:
            lowered = None                        # the hold runs into the cut: the lowering is unseen
        s, k, top = max(0, s - 1), max(0, k - 1), max(0, min(top, n) - 1)
        e = min(n - 1, top + int(0.3 * fs))
        out.append({"start": int(s), "key": int(k), "top": int(top), "end": int(e), "amplitude": float(rise),
                    "lowered": lowered, "lowered_frac": lowered_frac, "partial": bool(partial),
                    "open_end": opened})
    return out
