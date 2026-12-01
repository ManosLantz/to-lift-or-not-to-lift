"""Camera-cut detection.

Competition streams switch between cameras (front, side, close-ups, replays,
logo wipes) every few seconds. Joint trajectories are only meaningful inside
one camera shot, so each attempt clip is split into shots first.
"""

from __future__ import annotations

import numpy as np


def frame_signature(bgr: np.ndarray) -> np.ndarray:
    import cv2

    small = cv2.resize(bgr, (160, 90), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256]).ravel()
    return hist / (hist.sum() + 1e-9)


def cut_scores(signatures: list[np.ndarray]) -> np.ndarray:
    """Bhattacharyya-type distance between consecutive frames (0 = identical, 1 = disjoint)."""
    d = [0.0]
    for a, b in zip(signatures[:-1], signatures[1:]):
        d.append(float(np.sqrt(max(0.0, 1.0 - np.sum(np.sqrt(a * b))))))
    return np.array(d)


def shots_from_scores(t: np.ndarray, d: np.ndarray, thr: float = 0.35, min_len_s: float = 0.6) -> list[tuple[int, int]]:
    """[(first index, last index)] of shots; frames inside fast transitions are dropped."""
    n = len(t)
    cuts = [0] + [i for i in range(1, n) if d[i] > thr] + [n]
    shots = []
    for a, b in zip(cuts[:-1], cuts[1:]):
        if b - a >= 2 and t[b - 1] - t[a] >= min_len_s:
            shots.append((a, b - 1))
    return shots


def clip_shots(clip, times: np.ndarray, thr: float = 0.35) -> list[tuple[int, int]]:
    """Shots of a clip, as index ranges into `times` (the pose sampling times)."""
    from .video import iter_frames, probe

    meta = probe(clip)
    sigs, ts = [], []
    for t, fr in iter_frames(clip, fps=1.0 / max(1e-6, np.median(np.diff(times))) if len(times) > 1 else None,
                             width=320):
        sigs.append(frame_signature(fr))
        ts.append(t)
    ts = np.array(ts)
    d = cut_scores(sigs)
    shots_ts = shots_from_scores(ts, d, thr)
    # map to the pose time axis
    out = []
    for a, b in shots_ts:
        ia = int(np.searchsorted(times, ts[a] - 1e-6))
        ib = int(np.searchsorted(times, ts[b] + 1e-6)) - 1
        if ib - ia >= 2:
            out.append((ia, min(ib, len(times) - 1)))
    return out
