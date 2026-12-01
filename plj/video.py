"""Video helpers: metadata, fast frame iteration through ffmpeg, clip cutting."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Iterator

import numpy as np


def ffmpeg_exe() -> str:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


def probe(path: str | Path) -> dict:
    """fps, width, height, frame count and duration (seconds) of a video."""
    import cv2

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(f"cannot open {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return {"fps": float(fps), "width": w, "height": h, "frames": n,
            "duration": n / fps if fps else 0.0}


def iter_frames(path: str | Path, fps: float | None = None, start: float = 0.0,
                duration: float | None = None, crop: tuple[int, int, int, int] | None = None,
                width: int | None = None) -> Iterator[tuple[float, np.ndarray]]:
    """Yield (time_s, BGR frame) decoded by ffmpeg.

    fps      resample to this frame rate (None = native)
    crop     (x, y, w, h) in source pixels, applied before resizing
    width    resize to this width (height keeps the aspect ratio, rounded to even)
    """
    meta = probe(path)
    src_w, src_h = meta["width"], meta["height"]
    filters = []
    out_w, out_h = src_w, src_h
    # keep every k-th decoded frame (exact timestamps, unlike ffmpeg's fps filter)
    every = max(1, int(round(meta["fps"] / fps))) if fps else 1
    if every > 1:
        filters.append(f"select=not(mod(n\\,{every}))")
    if crop:
        # yuv420p video can only be cropped on even coordinates / sizes
        x, y, cw, ch = (int(v) for v in crop)
        x, y = max(0, x) // 2 * 2, max(0, y) // 2 * 2
        cw = min(cw + 1, src_w - x) // 2 * 2
        ch = min(ch + 1, src_h - y) // 2 * 2
        filters.append(f"crop={cw}:{ch}:{x}:{y}")
        out_w, out_h = cw, ch
    if width and width != out_w:
        new_h = int(round(out_h * width / out_w / 2) * 2)
        filters.append(f"scale={width}:{new_h}")
        out_w, out_h = width, new_h
    cmd = [ffmpeg_exe(), "-v", "error", "-nostdin"]
    if start:
        cmd += ["-ss", f"{start:.3f}"]
    cmd += ["-i", str(path)]
    if duration:
        cmd += ["-t", f"{duration:.3f}"]
    if filters:
        cmd += ["-vf", ",".join(filters)]
    cmd += ["-an", "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    step = every / meta["fps"]
    nbytes = out_w * out_h * 3
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=nbytes * 4)
    try:
        i = 0
        while True:
            buf = proc.stdout.read(nbytes)
            if len(buf) < nbytes:
                break
            yield start + i * step, np.frombuffer(buf, np.uint8).reshape(out_h, out_w, 3)
            i += 1
    finally:
        proc.stdout.close()
        proc.kill()
        proc.wait()


def cut_clip(src: str | Path, dst: str | Path, start: float, duration: float,
             crf: int = 20, height: int | None = None, fps: float | None = None) -> Path:
    """Frame-accurate re-encoded clip (no audio), optionally smaller and at a lower frame rate."""
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = [ffmpeg_exe(), "-y", "-v", "error", "-nostdin", "-ss", f"{max(0.0, start):.3f}",
           "-i", str(src), "-t", f"{duration:.3f}", "-an"]
    vf = ([f"scale=-2:{height}"] if height else []) + ([f"fps={fps:g}"] if fps else [])
    if vf:
        cmd += ["-vf", ",".join(vf)]
    cmd += ["-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf), "-pix_fmt", "yuv420p", str(dst)]
    subprocess.run(cmd, check=True)
    return dst


def read_frame(path: str | Path, t: float) -> np.ndarray:
    """A single frame at time t (seconds)."""
    for _, f in iter_frames(path, start=t, duration=0.2):
        return f.copy()
    raise IOError(f"no frame at {t:.2f}s in {path}")
