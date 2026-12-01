"""Grid of frames from a page dump: MultiPose people (white), the chosen lifter box (red),
YOLO lifter skeleton (green) and the page's skeleton (blue).

    python viz_dump.py <clip.webm> <dump.json> <pipeline.json> <attempt id> <k0> <out.png> [frame indices...]
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw

clip, dump, pipe, aid, k0, out = sys.argv[1:7]
k0 = int(k0)
mv = json.load(open(dump))
yo = next(r for r in json.load(open(pipe)) if r["attempt_id"] == aid)
T = len(mv["kps"])
idx = [int(v) for v in sys.argv[7:]] or [round(T * f) for f in (0.02, 0.2, 0.4, 0.55, 0.7, 0.9)]
E = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]
sx = 640 / mv["W"]
people = {f["i"]: f["people"] for f in (mv.get("people") or [])}
with tempfile.TemporaryDirectory() as tmp:
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", clip, "-vf", "fps=15,scale=640:-2", f"{tmp}/f%04d.png"], check=True)
    tiles = []
    for i in idx:
        im = Image.open(f"{tmp}/f{i + 1:04d}.png").convert("RGB")
        d = ImageDraw.Draw(im)
        for q in people.get(i - i % 3, []):
            b = [v * sx for v in q["box"]]
            d.rectangle(b, outline=(255, 255, 255), width=1)
        if mv.get("boxes") and mv["boxes"][i]:
            d.rectangle([v * sx for v in mv["boxes"][i]], outline=(255, 0, 0), width=3)
        for kps, col, scale in [(yo["kps"][k0 + i] if k0 + i < len(yo["kps"]) else None, (0, 255, 0), 1), (mv["kps"][i], (0, 128, 255), sx)]:
            if kps is None:
                continue
            p = [(kps[2 * j] * scale if kps[2 * j] is not None else None, kps[2 * j + 1] * scale if kps[2 * j + 1] is not None else None) for j in range(17)]
            for a, b in E:
                if None not in p[a] and None not in p[b]:
                    d.line([p[a], p[b]], fill=col, width=3)
        d.text((5, 5), f"frame {i}", fill=(255, 255, 0))
        tiles.append(im.resize((320, int(320 * im.height / im.width))))
    h = tiles[0].height
    grid = Image.new("RGB", (640, h * ((len(tiles) + 1) // 2)))
    for k, t in enumerate(tiles):
        grid.paste(t, ((k % 2) * 320, (k // 2) * h))
    grid.save(out)
print(out)
