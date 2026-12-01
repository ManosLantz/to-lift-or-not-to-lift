"""Pick the lifter among the people on the platform.

During a lift the platform holds the lifter, two to five spotter/loaders and
sometimes the head referee. The lifter is the track that is (a) present for
most of the clip, (b) near the horizontal centre of the platform, (c) big in
the frame and (d) moving vertically the most (the lift itself). Track
fragments that continue the chosen track after an identity switch are stitched
back on.
"""

from __future__ import annotations

import numpy as np


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def track_table(d: dict) -> dict[int, list[tuple[int, int]]]:
    """track id -> [(frame index, person slot)]"""
    tracks: dict[int, list[tuple[int, int]]] = {}
    T, P = d["ids"].shape
    for i in range(T):
        for j in range(P):
            tid = int(d["ids"][i, j])
            if tid >= 0:
                tracks.setdefault(tid, []).append((i, j))
    return tracks


def score_tracks(d: dict, tracks: dict, lift: str | None = None) -> dict[int, dict]:
    """Higher = more likely the lifter. Lift-specific cues: in the squat the lifter
    holds the bar on the back (hands next to the shoulders, spotters reach out to
    the bar ends); in the bench press the lifter is the one lying down."""
    W, H = d["meta"]["width"], d["meta"]["height"]
    T = len(d["t"])
    scores = {}
    for tid, members in tracks.items():
        boxes = np.array([d["boxes"][i, j] for i, j in members])
        kps = np.array([d["kps"][i, j] for i, j in members])
        kc = np.array([d["kps_conf"][i, j] for i, j in members])
        kps = np.where((kc >= 0.3)[..., None], kps, np.nan)
        cx = (boxes[:, 0] + boxes[:, 2]) / 2 / W
        bh = (boxes[:, 3] - boxes[:, 1]) / H
        presence = len(members) / max(T, 1)
        centrality = 1.0 - min(1.0, 2.0 * abs(float(np.median(cx)) - 0.5))
        size = float(np.median(bh))
        with np.errstate(all="ignore"):
            sh = np.nanmean(kps[:, [5, 6]], axis=1)
            hp = np.nanmean(kps[:, [11, 12]], axis=1)
            wr = np.nanmean(kps[:, [9, 10]], axis=1)
            torso = np.linalg.norm(sh - hp, axis=1)
            sh_y = sh[:, 1] / H
            motion = (float(np.nanpercentile(sh_y, 95) - np.nanpercentile(sh_y, 5)) / max(size, 1e-3)
                      if np.isfinite(sh_y).sum() > 3 else 0.0)
            cue = 1.0
            if lift == "squat":
                reach = np.nanmedian(np.linalg.norm(wr - sh, axis=1) / torso)
                if np.isfinite(reach):
                    cue = float(np.exp(-2.0 * max(0.0, reach - 0.55)))
            elif lift == "bench":
                v = hp - sh
                tilt = np.degrees(np.arctan2(np.abs(v[:, 0]), v[:, 1]))
                lying = np.nanmean(tilt > 70) if np.isfinite(tilt).any() else 0.0
                cue = 0.2 + float(lying)
        score = presence * (0.3 + centrality) * (0.3 + min(motion, 1.0)) * np.sqrt(max(size, 1e-3)) * cue
        scores[tid] = {"score": float(score), "presence": presence, "centrality": centrality,
                       "size": size, "motion": motion, "cue": cue, "n": len(members)}
    return scores


def select_lifter(d: dict, lift: str | None = None, max_gap_s: float = 2.5,
                  min_iou: float = 0.25) -> tuple[np.ndarray, dict]:
    """Per-frame person slot of the lifter (-1 where missing) and diagnostics."""
    T = len(d["t"])
    sel = np.full(T, -1, int)
    tracks = track_table(d)
    if not tracks:
        # no identities: fall back to the most central confident person per frame
        W = d["meta"]["width"]
        for i in range(T):
            ok = np.where(d["box_conf"][i] > 0)[0]
            if len(ok):
                cx = (d["boxes"][i, ok, 0] + d["boxes"][i, ok, 2]) / 2
                sel[i] = ok[np.argmin(np.abs(cx - W / 2))]
        return sel, {"method": "central-per-frame"}
    scores = score_tracks(d, tracks, lift)
    best = max(scores, key=lambda k: scores[k]["score"])
    for i, j in tracks[best]:
        sel[i] = j
    chosen = [best]
    dt = np.median(np.diff(d["t"])) if T > 1 else 0.04
    max_gap = int(round(max_gap_s / dt))
    # stitch fragments that continue the track after it ends / before it starts
    changed = True
    while changed:
        changed = False
        present = np.where(sel >= 0)[0]
        first, last = present[0], present[-1]
        last_box = d["boxes"][last, sel[last]]
        first_box = d["boxes"][first, sel[first]]
        for tid, members in tracks.items():
            if tid in chosen:
                continue
            fi, fj = members[0]
            li, lj = members[-1]
            if 0 < fi - last <= max_gap and _iou(d["boxes"][fi, fj], last_box) >= min_iou:
                for i, j in members:
                    if i > last:
                        sel[i] = j
                chosen.append(tid)
                changed = True
                break
            if 0 < first - li <= max_gap and _iou(d["boxes"][li, lj], first_box) >= min_iou:
                for i, j in members:
                    if i < first:
                        sel[i] = j
                chosen.append(tid)
                changed = True
                break
    return sel, {"method": "track", "tracks": chosen, "scores": scores}


def lifter_arrays(d: dict, sel: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """kps (T,17,2), kps_conf (T,17), box (T,4) of the lifter, NaN where missing."""
    T = len(sel)
    kps = np.full((T, 17, 2), np.nan)
    conf = np.zeros((T, 17))
    box = np.full((T, 4), np.nan)
    for i, j in enumerate(sel):
        if j >= 0:
            kps[i] = d["kps"][i, j]
            conf[i] = d["kps_conf"][i, j]
            box[i] = d["boxes"][i, j]
    return kps, conf, box


def holds_bar_up(kps: np.ndarray, conf: np.ndarray, min_conf: float = 0.3) -> bool:
    """Bench press: the lifter's hands are above (or level with) the shoulders in the
    image for a good part of the shot - true for side, overhead and behind-the-head
    views, false for a standing person (an official in a cut-away)."""
    k = np.where((conf >= min_conf)[..., None], kps, np.nan)
    with np.errstate(all="ignore"):
        sh = np.nanmean(k[:, [5, 6]], axis=1)
        hp = np.nanmean(k[:, [11, 12]], axis=1)
        wr = np.nanmean(k[:, [9, 10]], axis=1)
        torso = np.linalg.norm(sh - hp, axis=1)
        width = np.linalg.norm(k[:, 5] - k[:, 6], axis=1)
        size = np.fmax(torso, 1.4 * width)
        rel = (wr[:, 1] - sh[:, 1]) / size
    rel = rel[np.isfinite(rel)]
    return bool(len(rel) < 5 or np.mean(rel < 0.3) >= 0.25)
