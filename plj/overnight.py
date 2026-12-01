"""The overnight run: everything after step 1, unattended, in one go.

    python -m plj.overnight

  1. downloads the streams of configs/streams.yaml that are not on disk yet (one at a time,
     a second try for any that failed)
  2. processes every stream - decisions, clips, pose (GPU) - and measures every attempt again
     with the current lift finder (--redo-analysis; clips and pose already on disk are reused);
     a stream that fails (e.g. out of memory) is tried once more and resumes where it stopped
  3. CNN image features of the lifter in every lift (plj.appearance, GPU)
  4. trains and evaluates every judge (plj.train_eval)

Each stage runs as its own Python process: a failure is logged and the night goes on.
Windows is kept awake while this runs (the screen may turn off). Progress:
plj_shared/overnight.json and plj_shared/logs/*.log.
"""

from __future__ import annotations

import subprocess
import sys
import time

from .paths import RAW_DIR, Logger, ensure_dirs, load_streams, memory_note, write_status

ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001


def keep_awake(on: bool) -> bool:
    """Ask Windows not to sleep while this process runs (no effect elsewhere)."""
    if sys.platform != "win32":
        return False
    try:
        import ctypes

        flags = ES_CONTINUOUS | (ES_SYSTEM_REQUIRED if on else 0)
        return bool(ctypes.windll.kernel32.SetThreadExecutionState(flags))
    except Exception:
        return False


def run(module: str, *args: str, log: Logger) -> int:
    t0 = time.time()
    log(f"--> python -m {module} {' '.join(args)}  ({memory_note()})")
    code = subprocess.run([sys.executable, "-m", module, *args]).returncode
    log(f"<-- {module} finished with code {code} after {(time.time() - t0) / 60:.0f} min  ({memory_note()})")
    return code


def main(argv=None) -> int:
    ensure_dirs()
    log = Logger("4_overnight")
    awake = keep_awake(True)
    log(f"overnight run started (keep-awake: {'on' if awake else 'not available'})")
    status = {"stage": "starting", "streams": {}}
    t_start = time.time()

    def note(**kw):
        status.update(kw)
        write_status("overnight", {**status, "elapsed_min": round((time.time() - t_start) / 60)})

    try:
        streams = load_streams()["streams"]
        # 1) downloads, one at a time (running them next to the GPU work ran the laptop out of memory)
        for attempt in (1, 2):
            missing = [s["id"] for s in streams if not (RAW_DIR / f"{s['id']}.done").exists()]
            if not missing:
                break
            note(stage=f"download (try {attempt})", current=", ".join(missing))
            log(f"downloading {len(missing)} streams (try {attempt}): {', '.join(missing)}")
            run("plj.download", *missing, log=log)
            if attempt == 1:
                time.sleep(60)
        # 2) every stream: new ones from scratch, the others measured again; one retry each
        for s in streams:
            sid = s["id"]
            note(stage="process", current=sid)
            if not (RAW_DIR / f"{sid}.done").exists():
                log(f"{sid}: not downloaded - skipped (see logs/1_download.log)")
                status["streams"][sid] = "not downloaded"
                continue
            code = run("plj.process", sid, "--redo-analysis", log=log)
            if code != 0:
                log(f"{sid}: processing failed - trying once more (finished clips and pose are kept)")
                time.sleep(30)
                code = run("plj.process", sid, "--redo-analysis", log=log)
            status["streams"][sid] = "processed" if code == 0 else f"process failed ({code})"
            note()
        note(stage="appearance", current=None)
        run("plj.appearance", log=log)
        note(stage="train_eval")
        run("plj.train_eval", log=log)
        note(stage="done")
        log(f"overnight run finished after {(time.time() - t_start) / 3600:.1f} h - results in plj_shared/results")
    except Exception as e:                                       # keep the log readable whatever happens
        log(f"overnight run stopped: {e.__class__.__name__}: {e}")
        note(stage="stopped", error=str(e)[:300])
        return 1
    finally:
        keep_awake(False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
