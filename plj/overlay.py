"""Read the referee decision graphic of a broadcast.

After every attempt the stream shows the three referee lights (white = good
lift, red = no lift) and, for a red light, the colour of that referee's card
(red / blue / yellow = the type of fault). The positions of these graphics are
fixed for a given production, so they are stored once per stream in
configs/overlays/<stream_id>.yaml:

    frame_size: [1280, 720]       # size of the downloaded video
    lights:                       # one box per referee, left to right: [x, y, w, h]
      - [x, y, w, h]
      - [x, y, w, h]
      - [x, y, w, h]
    cards:                        # optional, same order; omit if the card colour
      - [x, y, w, h]              # is shown by the light itself (card_in_light: true)
      - ...
    card_in_light: false
    min_display_s: 0.6            # a decision must stay on screen this long
    sample_fps: 5

`propose_boxes()` searches sampled frames for three equal blobs in a row that
are sometimes white and sometimes red, which is how the decision graphic looks
in every federation's stream; the proposal is checked by eye before use.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

from .paths import CONFIG_DIR

COLOURS = ("white", "red", "blue", "yellow")


@dataclass
class OverlayConfig:
    lights: list[list[int]]
    cards: list[list[int]] | None = None
    panel: list[list[int]] | None = None      # boxes that are dark whenever the graphic is shown
    card_in_light: bool = False
    frame_size: list[int] | None = None
    min_display_s: float = 0.6
    sample_fps: float = 5.0
    merge_gap_s: float = 1.0
    min_event_gap_s: float = 15.0
    min_fraction: float = 0.3
    thresholds: dict = field(default_factory=dict)

    @classmethod
    def load(cls, stream_id: str) -> "OverlayConfig":
        path = CONFIG_DIR / "overlays" / f"{stream_id}.yaml"
        if not path.exists():
            raise FileNotFoundError(f"no overlay calibration for {stream_id}: {path}")
        with open(path, encoding="utf-8") as f:
            data = yaml.safe_load(f)
        known = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in data.items() if k in known})

    def union_box(self) -> tuple[int, int, int, int]:
        boxes = list(self.lights) + list(self.cards or []) + list(self.panel or [])
        x0 = min(b[0] for b in boxes)
        y0 = min(b[1] for b in boxes)
        x1 = max(b[0] + b[2] for b in boxes)
        y1 = max(b[1] + b[3] for b in boxes)
        pad = 4
        return (max(0, x0 - pad), max(0, y0 - pad), x1 - x0 + 2 * pad, y1 - y0 + 2 * pad)


# --------------------------------------------------------------------------- colour

DEFAULT_T = {
    "white_s_max": 60, "white_v_min": 165,
    "red_h_lo": 10, "red_h_hi": 165, "red_s_min": 100, "red_v_min": 80,
    "yellow_h": (18, 40), "yellow_s_min": 100, "yellow_v_min": 120,
    "blue_h": (90, 132), "blue_s_min": 90, "blue_v_min": 60,
}


def colour_masks(bgr: np.ndarray, t: dict | None = None) -> dict[str, np.ndarray]:
    import cv2

    t = {**DEFAULT_T, **(t or {})}
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    return {
        "white": (s <= t["white_s_max"]) & (v >= t["white_v_min"]),
        "red": ((h < t["red_h_lo"]) | (h > t["red_h_hi"])) & (s >= t["red_s_min"]) & (v >= t["red_v_min"]),
        "yellow": (h >= t["yellow_h"][0]) & (h <= t["yellow_h"][1]) & (s >= t["yellow_s_min"]) & (v >= t["yellow_v_min"]),
        "blue": (h >= t["blue_h"][0]) & (h <= t["blue_h"][1]) & (s >= t["blue_s_min"]) & (v >= t["blue_v_min"]),
    }


def classify_patch(bgr: np.ndarray, thresholds: dict | None = None, min_fraction: float = 0.3,
                   inner: float = 0.6) -> tuple[str, dict]:
    """Dominant colour of a box ('white', 'red', 'blue', 'yellow' or 'off')."""
    hh, ww = bgr.shape[:2]
    my, mx = int(hh * (1 - inner) / 2), int(ww * (1 - inner) / 2)
    core = bgr[my:hh - my or None, mx:ww - mx or None]
    if core.size == 0:
        core = bgr
    fr = {k: float(m.mean()) for k, m in colour_masks(core, thresholds).items()}
    best = max(fr, key=fr.get)
    return (best if fr[best] >= min_fraction else "off"), fr


def panel_visible(patches: list[np.ndarray], v_max: int = 60, min_dark: float = 0.85) -> bool:
    """The decision graphic sits on a dark panel; without it the lights are not shown."""
    import cv2

    for p in patches:
        if p.size == 0:
            return False
        v = cv2.cvtColor(p, cv2.COLOR_BGR2HSV)[..., 2]
        if (v <= v_max).mean() < min_dark:
            return False
    return True


def read_decision(frame: np.ndarray, cfg: OverlayConfig, offset=(0, 0)) -> tuple[list[str], list[str]]:
    """Light and card colours in one frame (offset = top-left of `frame` in the source)."""
    ox, oy = offset

    def patch(b):
        x, y, w, h = b
        return frame[y - oy:y - oy + h, x - ox:x - ox + w]

    if cfg.panel and not panel_visible([patch(b) for b in cfg.panel]):
        return ["off"] * len(cfg.lights), ["-"] * len(cfg.lights)
    lights = [classify_patch(patch(b), cfg.thresholds, cfg.min_fraction)[0] for b in cfg.lights]
    if cfg.card_in_light or not cfg.cards:
        cards = [c if c in ("red", "blue", "yellow") else "-" for c in lights]
        lights = ["white" if c == "white" else ("red" if c != "off" else "off") for c in lights]
    else:
        cards = []
        for b, light in zip(cfg.cards, lights):
            c = classify_patch(patch(b), cfg.thresholds, cfg.min_fraction)[0]
            cards.append(c if (light == "red" and c in ("red", "blue", "yellow")) else "-")
    return lights, cards


# --------------------------------------------------------------------------- scanning

def scan(video: str | Path, cfg: OverlayConfig, start: float = 0.0, duration: float | None = None):
    """Light/card states sampled through a video -> list of (t, lights, cards)."""
    from .video import iter_frames

    x, y, w, h = cfg.union_box()
    crop = (x // 2 * 2, y // 2 * 2, w + 2, h + 2)  # iter_frames snaps to even coordinates
    rows = []
    for t, fr in iter_frames(video, fps=cfg.sample_fps, start=start, duration=duration, crop=crop):
        lights, cards = read_decision(fr, cfg, offset=crop[:2])
        rows.append((t, lights, cards))
    return rows


def events_from_scan(rows, cfg: OverlayConfig) -> list[dict]:
    """Group samples where all three lights are lit into decision events."""
    lit = [(t, l, c) for t, l, c in rows if all(x in ("white", "red") for x in l)]
    groups: list[list] = []
    for r in lit:
        if groups and r[0] - groups[-1][-1][0] <= cfg.merge_gap_s + 1e-6:
            groups[-1].append(r)
        else:
            groups.append([r])
    step = 1.0 / cfg.sample_fps
    events = []
    for g in groups:
        t0, t1 = g[0][0], g[-1][0] + step
        if t1 - t0 < cfg.min_display_s:
            continue
        lights, cards = [], []
        for i in range(3):
            li = Counter(r[1][i] for r in g).most_common(1)[0][0]
            lights.append(li)
            if li == "red":
                cs = [r[2][i] for r in g if r[2][i] != "-"]
                cards.append(Counter(cs).most_common(1)[0][0] if cs else "?")
            else:
                cards.append("-")
        consistency = float(np.mean([r[1] == lights for r in g]))
        events.append({"t_on": round(t0, 2), "t_off": round(t1, 2), "lights": lights, "cards": cards,
                       "n_samples": len(g), "consistency": round(consistency, 3)})
    # the same decision shown twice (e.g. after a replay) -> keep the first
    merged: list[dict] = []
    for e in events:
        if merged and e["t_on"] - merged[-1]["t_off"] < cfg.min_event_gap_s and e["lights"] == merged[-1]["lights"]:
            merged[-1]["t_off"] = e["t_off"]
            continue
        merged.append(e)
    return merged


def decision(lights: list[str]) -> str:
    return "good" if sum(x == "white" for x in lights) >= 2 else "no"


def main_card(lights: list[str], cards: list[str]) -> str:
    """Card colour for the attempt: the most common card among the red lights."""
    if decision(lights) == "good":
        return "-"
    cs = [c for li, c in zip(lights, cards) if li == "red" and c in ("red", "blue", "yellow")]
    if not cs:
        return "?"
    cnt = Counter(cs).most_common()
    if len(cnt) > 1 and cnt[0][1] == cnt[1][1]:
        # tie: the more severe fault class wins in this order (depth/technique, movement, other)
        for c in ("red", "blue", "yellow"):
            if c in dict(cnt):
                return c
    return cnt[0][0]


# --------------------------------------------------------------------------- auto proposal

def propose_boxes(video: str | Path, fps: float = 1.0, start: float = 0.0, duration: float | None = None,
                  width: int | None = None, min_frac_h: float = 0.012, max_frac_h: float = 0.12,
                  thresholds: dict | None = None) -> list[dict]:
    """Candidate positions of the three referee lights.

    Looks for blobs that are white in some frames and red in others at the same
    place, then for three such blobs of equal size on one horizontal line with
    equal spacing. Returns triplets sorted by how often they were seen.
    """
    import cv2

    from .video import iter_frames, probe

    meta = probe(video)
    scale = (width / meta["width"]) if width else 1.0
    H = meta["height"] * scale
    blobs = []  # (cx, cy, size, colour)
    nframes = 0
    for _, fr in iter_frames(video, fps=fps, start=start, duration=duration, width=width):
        nframes += 1
        masks = colour_masks(fr, thresholds)
        for colour in ("white", "red"):
            m = masks[colour].astype(np.uint8)
            n, _, stats, cents = cv2.connectedComponentsWithStats(m, connectivity=8)
            for i in range(1, n):
                x, y, w, h, area = stats[i]
                size = max(w, h)
                if not (min_frac_h * H <= size <= max_frac_h * H):
                    continue
                if not (0.6 <= w / max(h, 1) <= 1.7):
                    continue
                if area / float(w * h) < 0.55:
                    continue
                blobs.append((cents[i][0], cents[i][1], size, colour))
    if not blobs:
        return []
    # cluster blobs at the same position
    clusters: list[dict] = []
    tol = max(3.0, 0.006 * H)
    for cx, cy, size, colour in blobs:
        for c in clusters:
            if abs(c["cx"] - cx) <= tol and abs(c["cy"] - cy) <= tol and abs(c["size"] - size) <= 2 * tol:
                c["n"] += 1
                c[colour] += 1
                break
        else:
            clusters.append({"cx": cx, "cy": cy, "size": size, "n": 1,
                             "white": int(colour == "white"), "red": int(colour == "red")})
    # lights change colour between attempts and are on screen in a few % of frames
    cands = [c for c in clusters if c["n"] >= 2 and c["white"] >= 1 and c["red"] >= 1]
    if len(cands) < 3:
        cands = sorted(clusters, key=lambda c: -c["n"])[:30]
    triplets = []
    cands = sorted(cands, key=lambda c: c["cx"])
    for i in range(len(cands)):
        for j in range(i + 1, len(cands)):
            for k in range(j + 1, len(cands)):
                a, b, c = cands[i], cands[j], cands[k]
                ys = [a["cy"], b["cy"], c["cy"]]
                ss = [a["size"], b["size"], c["size"]]
                if max(ys) - min(ys) > tol * 2 or max(ss) / max(min(ss), 1) > 1.4:
                    continue
                d1, d2 = b["cx"] - a["cx"], c["cx"] - b["cx"]
                if d1 <= 0 or abs(d1 - d2) > 0.25 * max(d1, d2) or d1 > 6 * max(ss):
                    continue
                score = min(a["n"], b["n"], c["n"])
                boxes = []
                for z in (a, b, c):
                    s = z["size"] / scale
                    boxes.append([int(round(z["cx"] / scale - s / 2)), int(round(z["cy"] / scale - s / 2)),
                                  int(round(s)), int(round(s))])
                triplets.append({"score": score, "lights": boxes,
                                 "seen": [a["n"], b["n"], c["n"]], "frames": nframes})
    triplets.sort(key=lambda d: -d["score"])
    return triplets[:5]
