"""Where things live.

Big files (raw streams, clips, the Python environment) go to PLJ_DATA, which is
outside OneDrive so they are not synced: by default %USERPROFILE%\\plj_data.

Small files worth looking at (logs, status, sample clips, label tables, metrics)
go to the shared folder next to the code: <project>/plj_shared.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import yaml

CODE_DIR = Path(__file__).resolve().parents[1]          # .../Project Computer Vision/Code
PROJECT_DIR = CODE_DIR.parent                             # .../Project Computer Vision
CONFIG_DIR = CODE_DIR / "configs"

DATA_DIR = Path(os.environ.get("PLJ_DATA", Path.home() / "plj_data"))
RAW_DIR = DATA_DIR / "raw"            # full-session videos
CLIP_DIR = DATA_DIR / "clips"         # one clip per attempt
POSE_DIR = DATA_DIR / "pose"          # keypoints per attempt (.npz)
WORK_DIR = DATA_DIR / "work"          # intermediate files

SHARED_DIR = Path(os.environ.get("PLJ_SHARED", PROJECT_DIR / "plj_shared"))
LOG_DIR = SHARED_DIR / "logs"
SAMPLE_DIR = SHARED_DIR / "samples"


def ensure_dirs() -> None:
    for d in (DATA_DIR, RAW_DIR, CLIP_DIR, POSE_DIR, WORK_DIR, SHARED_DIR, LOG_DIR, SAMPLE_DIR):
        d.mkdir(parents=True, exist_ok=True)


def load_streams() -> dict:
    with open(CONFIG_DIR / "streams.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def stream_by_id(stream_id: str) -> dict:
    for s in load_streams()["streams"]:
        if s["id"] == stream_id:
            return s
    raise KeyError(stream_id)


def raw_video(stream_id: str) -> Path | None:
    """The downloaded video for a stream, whatever its container."""
    for ext in (".mp4", ".webm", ".mkv"):
        p = RAW_DIR / f"{stream_id}{ext}"
        if p.exists():
            return p
    return None


class Logger:
    """Print to the console and append to a log file in the shared folder."""

    def __init__(self, name: str):
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        self.path = LOG_DIR / f"{name}.log"

    def __call__(self, *parts) -> None:
        msg = " ".join(str(p) for p in parts)
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        # the shared folder is synced by OneDrive, which briefly locks files it uploads
        for attempt in range(10):
            try:
                with open(self.path, "a", encoding="utf-8") as f:
                    f.write(line + "\n")
                return
            except OSError:
                time.sleep(0.3 * (attempt + 1))


def write_status(name: str, payload: dict) -> None:
    """Small JSON status files that can be checked remotely."""
    SHARED_DIR.mkdir(parents=True, exist_ok=True)
    payload = {"updated": time.strftime("%Y-%m-%d %H:%M:%S"), **payload}
    text = json.dumps(payload, indent=2, ensure_ascii=False, default=str)
    tmp = SHARED_DIR / f"{name}.json.tmp"
    # OneDrive locks a file while it uploads it ("Access is denied"): retry, and never stop the
    # work because a status file could not be written
    for attempt in range(10):
        try:
            tmp.write_text(text, encoding="utf-8")
            tmp.replace(SHARED_DIR / f"{name}.json")
            return
        except OSError:
            time.sleep(0.3 * (attempt + 1))
    try:
        (SHARED_DIR / f"{name}.json").write_text(text, encoding="utf-8")
    except OSError:
        pass


def memory_note() -> str:
    """Free system memory and this process's memory, for the logs."""
    try:
        import psutil

        vm = psutil.virtual_memory()
        rss = psutil.Process().memory_info().rss
        return f"RAM free {vm.available / 1e9:.1f} of {vm.total / 1e9:.1f} GB, this process {rss / 1e9:.1f} GB"
    except Exception:
        return "RAM: unknown"
