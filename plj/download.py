"""Step 1: download the competition streams listed in configs/streams.yaml.

    python -m plj.download            # all streams, pilot first
    python -m plj.download wc24_m93b  # one stream

Videos are saved video-only, at most 720p, preferring H.264 so OpenCV can read
them. For the pilot stream, three short sample clips (at 20/50/80% of the
session, i.e. roughly squat / bench / deadlift) are also written to the shared
folder so the overlay reader can be calibrated on real frames.
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

from .paths import (DATA_DIR, RAW_DIR, SAMPLE_DIR, SHARED_DIR, Logger, ensure_dirs,
                    load_streams, raw_video, write_status)

FORMAT = ("bv*[height<=720][vcodec^=avc1]/bv*[height<=720][vcodec^=vp09]/"
          "bv*[height<=720]/b[height<=720]/b")
MIN_FREE_GB = 15
SAMPLE_POSITIONS = (0.2, 0.5, 0.8)
SAMPLE_SECONDS = 150


def ffmpeg_exe() -> str:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    import imageio_ffmpeg  # bundled static ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


def disk_free_gb(path: Path) -> float:
    path.mkdir(parents=True, exist_ok=True)
    return shutil.disk_usage(path).free / 1e9


def env_report() -> dict:
    rep = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "data_dir": str(DATA_DIR),
        "shared_dir": str(SHARED_DIR),
        "free_gb": round(disk_free_gb(DATA_DIR), 1),
    }
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                              "--format=csv,noheader"], capture_output=True, text=True, timeout=20)
        rep["gpu"] = out.stdout.strip() or out.stderr.strip()
    except Exception as e:  # no NVIDIA driver / tool
        rep["gpu"] = f"unavailable ({e.__class__.__name__})"
    try:
        import yt_dlp

        rep["yt_dlp"] = yt_dlp.version.__version__
    except Exception as e:
        rep["yt_dlp"] = f"missing ({e})"
    rep["deno"] = shutil.which("deno") or "not found"
    return rep


def compact_info(info: dict) -> dict:
    keep = ("id", "title", "duration", "fps", "width", "height", "vcodec", "format_id",
            "upload_date", "release_timestamp", "channel", "chapters", "description")
    return {k: info.get(k) for k in keep}


def download(stream: dict, log: Logger) -> tuple[Path, dict]:
    import yt_dlp

    sid = stream["id"]
    existing = raw_video(sid)
    info_path = RAW_DIR / f"{sid}.info.json"
    if existing and (RAW_DIR / f"{sid}.done").exists() and info_path.exists():
        log(f"{sid}: already downloaded ({existing.name})")
        return existing, json.loads(info_path.read_text(encoding="utf-8"))

    last = {"t": 0.0}

    def hook(d):
        now = time.time()
        if d.get("status") == "downloading" and now - last["t"] > 15:
            last["t"] = now
            total = d.get("total_bytes") or d.get("total_bytes_estimate") or 0
            done = d.get("downloaded_bytes") or 0
            pct = 100 * done / total if total else 0
            write_status(f"download_{sid}", {
                "state": "downloading", "percent": round(pct, 1),
                "downloaded_mb": round(done / 1e6), "total_mb": round(total / 1e6),
                "speed_mb_s": round((d.get("speed") or 0) / 1e6, 2), "eta_s": d.get("eta"),
            })

    opts = {
        "format": FORMAT,
        "outtmpl": str(RAW_DIR / f"{sid}.%(ext)s"),
        "noplaylist": True,
        "continuedl": True,
        "retries": 20,
        "fragment_retries": 20,
        "concurrent_fragment_downloads": 4,
        "progress_hooks": [hook],
        "ffmpeg_location": ffmpeg_exe(),
        "quiet": False,
        "no_warnings": False,
    }
    log(f"{sid}: downloading {stream['url']}  ({stream['competition']} – {stream['session']})")
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(stream["url"], download=True)
    except yt_dlp.utils.DownloadError as e:
        # YouTube sometimes asks to "confirm you're not a bot"; Firefox cookies usually fix it
        if "Sign in" not in str(e) and "bot" not in str(e):
            raise
        log(f"{sid}: YouTube asked for sign-in, retrying with Firefox cookies")
        opts["cookiesfrombrowser"] = ("firefox",)
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(stream["url"], download=True)
    info = compact_info(ydl.sanitize_info(info))
    info_path.write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    (SHARED_DIR / "info").mkdir(parents=True, exist_ok=True)
    (SHARED_DIR / "info" / f"{sid}.json").write_text(json.dumps(info, indent=2, ensure_ascii=False),
                                                     encoding="utf-8")
    path = raw_video(sid)
    if path is None:
        raise RuntimeError("yt-dlp finished but no video file was found")
    (RAW_DIR / f"{sid}.done").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
    log(f"{sid}: saved {path.name} ({path.stat().st_size / 1e9:.2f} GB, "
        f"{info.get('width')}x{info.get('height')} @ {info.get('fps')} fps, "
        f"{(info.get('duration') or 0) / 3600:.2f} h)")
    write_status(f"download_{sid}", {"state": "done", "file": path.name,
                                     "size_gb": round(path.stat().st_size / 1e9, 2)})
    return path, info


def make_samples(path: Path, sid: str, duration: float, log: Logger) -> list[Path]:
    """Short re-encoded clips for calibrating the overlay reader."""
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    ff = ffmpeg_exe()
    outs = []
    for pos in SAMPLE_POSITIONS:
        start = max(0.0, pos * duration - SAMPLE_SECONDS / 2)
        dst = SAMPLE_DIR / f"{sid}_{int(pos * 100):02d}pct_{int(start)}s.mp4"
        if dst.exists():
            outs.append(dst)
            continue
        cmd = [ff, "-y", "-loglevel", "error", "-ss", f"{start:.1f}", "-i", str(path),
               "-t", str(SAMPLE_SECONDS), "-an", "-c:v", "libx264", "-preset", "veryfast",
               "-crf", "28", "-pix_fmt", "yuv420p", str(dst)]
        subprocess.run(cmd, check=True)
        log(f"{sid}: sample {dst.name} ({dst.stat().st_size / 1e6:.0f} MB)")
        outs.append(dst)
    return outs


def main(argv: list[str]) -> int:
    ensure_dirs()
    # deno (installed by pip into the venv) must be on PATH for yt-dlp's YouTube support
    os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ.get("PATH", "")
    log = Logger("1_download")
    env = env_report()
    write_status("env", env)
    log("environment:", json.dumps(env, ensure_ascii=False))

    cfg = load_streams()
    streams = cfg["streams"]
    if argv:
        streams = [s for s in streams if s["id"] in argv]
    streams = sorted(streams, key=lambda s: not s.get("pilot", False))

    summary = {}
    for s in streams:
        sid = s["id"]
        free = disk_free_gb(DATA_DIR)
        if free < MIN_FREE_GB:
            log(f"Stopping: only {free:.0f} GB free on the data drive (need {MIN_FREE_GB}).")
            summary[sid] = {"state": "skipped", "reason": "disk space"}
            break
        try:
            path, info = download(s, log)
            summary[sid] = {"state": "done", "file": str(path), "duration_s": info.get("duration"),
                            "fps": info.get("fps"), "height": info.get("height")}
            if s.get("pilot"):
                make_samples(path, sid, float(info.get("duration") or 0), log)
        except Exception as e:
            log(f"{sid}: FAILED: {e}")
            log(traceback.format_exc())
            summary[sid] = {"state": "failed", "error": str(e)[:500]}
        write_status("download", {"streams": summary})

    ok = sum(v.get("state") == "done" for v in summary.values())
    log(f"Finished: {ok}/{len(summary)} streams downloaded to {RAW_DIR}")
    write_status("download", {"streams": summary, "finished": True})
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
