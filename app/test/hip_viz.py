"""Bottom-of-squat frames from hip_check.js: Lightning raw (cyan), Thunder raw (green), the smoothed Lightning
joints the judges use (white). python hip_viz.py <hipchk dir> <out.png> clip ..."""
import json
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw

d, out, clips = Path(sys.argv[1]), sys.argv[2], sys.argv[3:]
E = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]
tiles = []
for clip in clips:
    name = Path(clip).stem
    j = json.loads((d / f"{name}.json").read_text())
    W, H, b = j["W"], j["H"], j["models"]["lightning"]["bottom"]
    png = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", clip, "-vf", f"fps=15,scale={W}:{H},select=eq(n\\,{b})", "-vframes", "1",
                          "-f", "image2pipe", "-vcodec", "png", "-"], capture_output=True, check=True).stdout
    im = Image.open(__import__("io").BytesIO(png)).convert("RGB")
    dr = ImageDraw.Draw(im)
    def skel(kp, color, w):
        for a, c in E:
            p, q = kp[a], kp[c]
            if p is None or q is None or any(v is None for v in p[:2] + q[:2]):
                continue
            dr.line([p[0], p[1], q[0], q[1]], fill=color, width=w)
        for k in (11, 12, 13, 14):
            p = kp[k]
            if p is not None and p[0] is not None:
                dr.ellipse([p[0] - 4, p[1] - 4, p[0] + 4, p[1] + 4], outline=color, width=2)
    m = j["models"]
    tb = m["thunder"]["bottom"]
    if m["lightning"]["smooth"]:
        skel(m["lightning"]["smooth"], (255, 255, 255), 2)
    skel(m["lightning"]["raw"], (0, 220, 255), 3)
    skel(m["thunder"]["raw"], (60, 255, 60), 3)          # at its own bottom frame (usually the same or next)
    dr.rectangle([0, 0, W, 18], fill=(0, 0, 0))
    dr.text((4, 3), f"{name} f{b} (thunder bottom f{tb})  L {''.join('R' if x else 'w' for x in m['lightning']['lights'] or [])}"
                    f"  T {''.join('R' if x else 'w' for x in m['thunder']['lights'] or [])}", fill=(255, 255, 255))
    im.thumbnail((480, 480))
    tiles.append(im)
cols = 4
tw = max(t.width for t in tiles); th = max(t.height for t in tiles)
rows = (len(tiles) + cols - 1) // cols
grid = Image.new("RGB", (cols * tw, rows * th), (20, 20, 20))
for i, t in enumerate(tiles):
    grid.paste(t, ((i % cols) * tw, (i // cols) * th))
grid.save(out)
print(out, grid.size)
