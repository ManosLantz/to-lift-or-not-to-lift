"""The optimisation run (5_optimize.bat): after the data is in, make the judges as good as possible.

    python -m plj.optimize [--hours 7]

  1. measures every attempt again with the current code (step 2 --redo-analysis; clips and
     pose on disk are reused) - this also writes the 12-second decision-window sequences
  2. CNN image features for both windows (plj.appearance)
  3. hyper-parameter search of the skeleton transformer (plj.tune, --hours of GPU time)
  4. trains and evaluates every judge with the chosen setting (plj.train_eval)

Windows is kept awake while it runs. Progress: plj_shared/optimize.json and logs/.
"""

from __future__ import annotations

import argparse
import time

from .overnight import keep_awake, run
from .paths import Logger, ensure_dirs, write_status


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=float, default=7.0, help="GPU time for the hyper-parameter search")
    args = ap.parse_args(argv)
    ensure_dirs()
    log = Logger("5_optimize")
    awake = keep_awake(True)
    log(f"optimisation run started (keep-awake: {'on' if awake else 'not available'})")
    t0 = time.time()
    steps = [("measure again", "plj.process", ["--redo-analysis"]),
             ("image features", "plj.appearance", []),
             ("transformer search", "plj.tune", ["--hours", str(args.hours)]),
             ("train and evaluate", "plj.train_eval", [])]
    done = {}
    try:
        for name, module, extra in steps:
            write_status("optimize", {"stage": name, "done": done, "elapsed_min": round((time.time() - t0) / 60)})
            code = run(module, *extra, log=log)
            done[name] = "ok" if code == 0 else f"failed ({code})"
        write_status("optimize", {"stage": "done", "done": done, "elapsed_min": round((time.time() - t0) / 60)})
        log(f"optimisation run finished after {(time.time() - t0) / 3600:.1f} h - results in plj_shared/results")
    finally:
        keep_awake(False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
