"""Synthetic broadcast: three referee lights appear after each 'attempt'."""

import subprocess

import cv2
import numpy as np

from plj import overlay
from plj.video import ffmpeg_exe

W, H, FPS = 640, 360, 25
LIGHTS = [(470, 300), (500, 300), (530, 300)]  # centres
R = 10
# (time on, time off, lights, cards)
SCRIPT = [
    (4.0, 7.0, ["white", "white", "white"], ["-", "-", "-"]),
    (14.0, 17.5, ["red", "white", "red"], ["red", "-", "blue"]),
    (25.0, 28.0, ["red", "red", "red"], ["blue", "blue", "yellow"]),
]
BGR = {"white": (255, 255, 255), "red": (0, 0, 230), "blue": (230, 60, 0), "yellow": (0, 220, 255)}


def make_video(path, seconds=32):
    rng = np.random.default_rng(0)
    proc = subprocess.Popen([ffmpeg_exe(), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                             "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "18",
                             "-pix_fmt", "yuv420p", str(path)], stdin=subprocess.PIPE)
    for i in range(int(seconds * FPS)):
        t = i / FPS
        fr = np.full((H, W, 3), 60, np.uint8)
        fr[:] = (40 + 20 * np.sin(t), 70, 50)
        x = int(200 + 80 * np.sin(t))
        cv2.rectangle(fr, (x, 80), (x + 60, 260), (180, 160, 140), -1)  # a "lifter"
        fr = cv2.add(fr, rng.integers(0, 12, fr.shape, dtype=np.uint8))
        cv2.rectangle(fr, (450, 285), (550, 335), (30, 30, 30), -1)  # the graphic's panel
        for t0, t1, lights, cards in SCRIPT:
            if t0 <= t < t1:
                for (cx, cy), li, ca in zip(LIGHTS, lights, cards):
                    cv2.circle(fr, (cx, cy), R, BGR[li], -1)
                    if ca != "-":
                        cv2.rectangle(fr, (cx - 8, cy + 14), (cx + 8, cy + 22), BGR[ca], -1)
        proc.stdin.write(fr.tobytes())
    proc.stdin.close()
    proc.wait()


def test_overlay_reader(tmp_path):
    vid = tmp_path / "synthetic.mp4"
    make_video(vid)

    props = overlay.propose_boxes(vid, fps=2)
    assert props, "no light triplet proposed"
    best = props[0]["lights"]
    for (cx, cy), (x, y, w, h) in zip(LIGHTS, best):
        assert abs(x + w / 2 - cx) <= 3 and abs(y + h / 2 - cy) <= 3

    cfg = overlay.OverlayConfig(
        lights=[[cx - 6, cy - 6, 12, 12] for cx, cy in LIGHTS],
        cards=[[cx - 6, cy + 15, 12, 6] for cx, cy in LIGHTS],
    )
    rows = overlay.scan(vid, cfg)
    events = overlay.events_from_scan(rows, cfg)
    assert len(events) == 3, events
    for e, (t0, t1, lights, cards) in zip(events, SCRIPT):
        assert abs(e["t_on"] - t0) < 0.5
        assert e["lights"] == lights
        assert e["cards"] == cards
    assert overlay.decision(events[0]["lights"]) == "good"
    assert overlay.decision(events[1]["lights"]) == "no"
    assert overlay.main_card(events[1]["lights"], events[1]["cards"]) == "red"
    assert overlay.main_card(events[2]["lights"], events[2]["cards"]) == "blue"
