"""Check of the deadlift timing fix (9 Dec 2026) on the real pose files, before and after step 3.

    python -m plj.timing_check replay    # before re-measuring: old vs new deadlift timing + pictures
    python -m plj.timing_check compare   # after step 3: panel-3 before vs after, per lift and meet
    python -m plj.timing_check all       # replay, steps 2 (--redo-analysis), 2b and 3, compare;
                                         # keeps Windows awake throughout (12_deadlift_timing.bat)

replay
    1. Copies the current results (attempts.csv, predictions.csv, summary.md, metrics.json) to
       ../plj_shared/results_before_dl_timing/ (once; later runs keep the first copy).
    2. Finds and measures every deadlift again with the current code (as step 2 --redo-analysis
       would), and compares where the lift is with the copied attempts.csv.
    3. Writes ../plj_shared/results/timing_check/:
         deadlift_timing.md    counts, lockout-to-lights times before / after, every changed attempt
         deadlift_changed.jpg  for each changed deadlift the frame at the OLD and at the NEW lockout
         bench_late.jpg        the bench lifts still found > 7 s before the lights: frames 4 s and
                               2 s before the lights (is the lifter there, and how big?)
compare
    Balanced accuracy of panel-3 before / after per lift, on dev (Worlds + Juniors) and on EPF,
    with a paired bootstrap 95% interval for the change -> results/timing_check/before_after.md
"""

from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .paths import SHARED_DIR, Logger

RESULTS = SHARED_DIR / "results"
BEFORE = SHARED_DIR / "results_before_dl_timing"
OUT = RESULTS / "timing_check"
LATE_S = 7.0
DEV = ("IPF World Classic Open 2024", "IPF World Sub-Junior & Junior 2025")
BASE_KEYS = ["attempt_id", "stream_id", "competition", "session", "t_on", "t_off", "light_1", "light_2", "light_3",
             "card_1", "card_2", "card_3", "n_white", "decision", "card", "light_consistency", "chapter",
             "lift_chapter", "lift_block", "lift_hint", "clip", "clip_t0", "lift_session_order"]


def backup(log) -> None:
    BEFORE.mkdir(parents=True, exist_ok=True)
    for src in (SHARED_DIR / "attempts.csv", RESULTS / "predictions.csv", RESULTS / "summary.md",
                RESULTS / "metrics.json"):
        dst = BEFORE / src.name
        if src.exists() and not dst.exists():
            shutil.copy2(src, dst)
            log(f"copied {src.name} -> {BEFORE.name}")


def _clean(v):
    return None if isinstance(v, float) and not np.isfinite(v) else v


def replay_deadlifts(df: pd.DataFrame, log) -> pd.DataFrame:
    from .process import analyse_attempt

    rows = []
    dl = df[(df["lift"] == "deadlift") & df["found"].astype(bool)]
    t0 = time.time()
    for i, (_, r) in enumerate(dl.iterrows()):
        base = {k: _clean(r[k]) for k in BASE_KEYS if k in r}
        base["lift_forced"] = "deadlift"
        try:
            out, _, _ = analyse_attempt(base)
        except Exception as e:                                   # keep going, report it
            out = {"found": False, "error": f"{e.__class__.__name__}: {e}"}
        rows.append({"attempt_id": r["attempt_id"], "competition": r["competition"], "decision": r["decision"],
                     "clip": r["clip"], "clip_t0": r["clip_t0"], "t_on": r["t_on"],
                     "old_key": r["t_lift_key"] - r["t_on"], "old_top": r["t_lift_top"] - r["t_on"],
                     "new_found": bool(out.get("found")),
                     "new_key": (out["t_lift_key"] - r["t_on"]) if out.get("found") else np.nan,
                     "new_top": (out["t_lift_top"] - r["t_on"]) if out.get("found") else np.nan,
                     "new_score": out.get("lift_score", np.nan), "old_score": r["lift_score"],
                     "error": out.get("error", "")})
        if (i + 1) % 100 == 0:
            log(f"replay: {i + 1}/{len(dl)} deadlifts ({time.time() - t0:.0f} s)")
    return pd.DataFrame(rows)


def _frame(clip: str, t_clip: float, w: int = 320):
    import cv2
    from .video import read_frame

    try:
        fr = read_frame(clip, max(0.0, t_clip))
    except Exception:
        fr = np.zeros((180, 320, 3), np.uint8)
    h = int(round(fr.shape[0] * w / fr.shape[1]))
    return cv2.resize(fr, (w, h))


def _label(img, text: str, color=(255, 255, 255)):
    import cv2

    img = img.copy()
    cv2.rectangle(img, (0, 0), (img.shape[1], 18), (0, 0, 0), -1)
    cv2.putText(img, text, (4, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
    return img


def _sheet(tiles: list, cols: int, path: Path) -> None:
    import cv2

    if not tiles:
        return
    h = max(t.shape[0] for t in tiles)
    w = max(t.shape[1] for t in tiles)
    pad = [np.pad(t, ((0, h - t.shape[0]), (0, w - t.shape[1]), (0, 0))) for t in tiles]
    while len(pad) % cols:
        pad.append(np.zeros_like(pad[0]))
    grid = np.vstack([np.hstack(pad[i:i + cols]) for i in range(0, len(pad), cols)])
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), grid, [cv2.IMWRITE_JPEG_QUALITY, 80])


def pictures(q: pd.DataFrame, df: pd.DataFrame, log, max_items: int = 80) -> None:
    ch = q[q["changed"]].sort_values("attempt_id").head(max_items)
    tiles = []
    for _, r in ch.iterrows():
        off = r["t_on"] - r["clip_t0"]                              # lights in clip time
        old = _label(_frame(r["clip"], off + r["old_key"]), f"OLD {r['attempt_id']} {r['decision']} {r['old_key']:+.1f}s",
                     (80, 80, 255))
        new = _label(_frame(r["clip"], off + r["new_key"]), f"NEW lockout {r['new_key']:+.1f}s", (80, 255, 80))
        tiles.append(np.hstack([old, new]))
    _sheet(tiles, 3, OUT / "deadlift_changed.jpg")
    log(f"deadlift_changed.jpg: {len(tiles)} attempts (old | new lockout)")
    b = df[(df["lift"] == "bench") & df["found"].astype(bool) & ((df["t_on"] - df["t_lift_top"]) > LATE_S)]
    tiles = []
    for _, r in b.sort_values("attempt_id").head(max_items + 40).iterrows():
        off = r["t_on"] - r["clip_t0"]
        a = _label(_frame(r["clip"], off - 4.0, 240), f"{r['attempt_id']} {r['decision']} -4s")
        c = _label(_frame(r["clip"], off - 2.0, 240), "-2s")
        tiles.append(np.hstack([a, c]))
    _sheet(tiles, 4, OUT / "bench_late.jpg")
    log(f"bench_late.jpg: {len(tiles)} bench lifts found > {LATE_S:.0f} s before the lights")


def replay(log) -> int:
    backup(log)
    df = pd.read_csv(BEFORE / "attempts.csv")
    q = replay_deadlifts(df, log)
    q["changed"] = q["new_found"] & ((q["new_key"] - q["old_key"]).abs() > 0.3)
    q["old_late"] = (-q["old_top"]) > LATE_S
    q["new_late"] = (-q["new_top"]) > LATE_S
    OUT.mkdir(parents=True, exist_ok=True)
    q.to_csv(OUT / "deadlift_replay.csv", index=False)
    lines = ["# Deadlift timing fix: old vs new lift finder (9 Dec 2026)", "",
             f"Deadlifts replayed: {len(q)}; errors: {int((q['error'] != '').sum())}; "
             f"lift not found any more: {int((~q['new_found']).sum())}", "",
             "| | old | new |", "|---|---|---|",
             f"| found > {LATE_S:.0f} s before the lights | {int(q['old_late'].sum())} | {int(q['new_late'].sum())} |",
             f"| lockout < 2 s before the lights | {int((-q['old_key'] < 2).sum())} | {int((-q['new_key'] < 2).sum())} |",
             "", f"Changed (lockout moved > 0.3 s): {int(q['changed'].sum())} "
             f"(good {int((q['changed'] & (q['decision'] == 'good')).sum())}, no {int((q['changed'] & (q['decision'] == 'no')).sum())}); "
             f"of the {int(q['old_late'].sum())} late ones: {int((q['changed'] & q['old_late']).sum())}", "",
             "Lockout time relative to the lights (s), old -> new, for every changed attempt "
             "(pictures: deadlift_changed.jpg):", "",
             "| attempt | decision | meet | old | new |", "|---|---|---|---|---|"]
    for _, r in q[q["changed"]].sort_values("attempt_id").iterrows():
        lines.append(f"| {r['attempt_id']} | {r['decision']} | {r['competition'].split(' ')[0]} | "
                     f"{r['old_key']:+.1f} | {r['new_key']:+.1f} |")
    (OUT / "deadlift_timing.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    log(f"wrote {OUT / 'deadlift_timing.md'}: {int(q['changed'].sum())} deadlifts changed, late "
        f"{int(q['old_late'].sum())} -> {int(q['new_late'].sum())}")
    try:
        pictures(q, df, log)
    except Exception as e:                                       # the numbers above still count
        log(f"pictures failed: {e.__class__.__name__}: {e}")
    return 0


def _bool(v) -> np.ndarray:
    """True/False column as read back from a CSV (bools, or the strings 'True' / 'False')."""
    return pd.Series(v).astype(str).str.lower().isin(["true", "1", "1.0"]).to_numpy()


def _ba(y: np.ndarray, p: np.ndarray) -> float:
    return 0.5 * (p[y].mean() + (~p[~y]).mean()) if y.any() and (~y).any() else np.nan


def paired_ci(y, p0, p1, n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Change in balanced accuracy (p1 - p0) on the same attempts, with a 95% bootstrap interval."""
    y, p0, p1 = (np.asarray(v, bool) for v in (y, p0, p1))
    rng = np.random.default_rng(seed)
    d = _ba(y, p1) - _ba(y, p0)
    boots = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        boots.append(_ba(y[i], p1[i]) - _ba(y[i], p0[i]))
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    return float(d), float(lo), float(hi)


def compare(log, model: str = "panel-3") -> int:
    old = pd.read_csv(BEFORE / "predictions.csv")
    new = pd.read_csv(RESULTS / "predictions.csv")
    att = pd.read_csv(SHARED_DIR / "attempts.csv")[["attempt_id", "lift", "competition", "decision"]]
    m = (old[old["model"] == model][["attempt_id", "pred_no"]]
         .merge(new[new["model"] == model][["attempt_id", "pred_no"]], on="attempt_id", suffixes=("_old", "_new"))
         .merge(att, on="attempt_id"))
    m["y"] = m["decision"] == "no"
    m["pred_no_old"], m["pred_no_new"] = _bool(m["pred_no_old"]), _bool(m["pred_no_new"])
    changed = set()
    rp = OUT / "deadlift_replay.csv"
    if rp.exists():
        q = pd.read_csv(rp)
        changed = set(q.loc[_bool(q["changed"]), "attempt_id"])
    lines = [f"# {model} before vs after the deadlift timing fix", "",
             "Balanced accuracy; change with a paired bootstrap 95% interval. Decide on dev (Worlds + Juniors).", "",
             "| lift | attempts | dev before | dev after | dev change (95% CI) | EPF before | EPF after | EPF change (95% CI) |",
             "|---|---|---|---|---|---|---|---|"]
    for lift in ("squat", "bench", "deadlift"):
        cells = []
        for part in ("dev", "epf"):
            s = m[(m["lift"] == lift) & (m["competition"].isin(DEV) if part == "dev" else ~m["competition"].isin(DEV))]
            d, lo, hi = paired_ci(s["y"], s["pred_no_old"], s["pred_no_new"])
            cells += [f"{_ba(s['y'].values, s['pred_no_old'].values):.3f}",
                      f"{_ba(s['y'].values, s['pred_no_new'].values):.3f}", f"{d:+.3f} ({lo:+.3f}..{hi:+.3f})"]
        lines.append(f"| {lift} | {int((m['lift'] == lift).sum())} | " + " | ".join(cells) + " |")
    if changed:
        s = m[m["attempt_id"].isin(changed)]
        lines += ["", f"On the {len(s)} relocated deadlifts: correct before {(s['pred_no_old'] == s['y']).mean():.2f}, "
                      f"after {(s['pred_no_new'] == s['y']).mean():.2f} (good lifts {int((~s['y']).sum())}, no-lifts {int(s['y'].sum())})"]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "before_after.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    log("\n".join(lines))
    return 0


STEPS = [("checking the new deadlift timing (about 10 minutes)", ["plj.timing_check", "replay"]),
         ("finding and measuring every lift again (about 20 minutes)", ["plj.process", "--redo-analysis"]),
         ("image features of the lifter (a few minutes)", ["plj.appearance"]),
         ("training and evaluating every judge (about 1.5 hours)", ["plj.train_eval"]),
         ("before vs after", ["plj.timing_check", "compare"])]


def run_all(log) -> int:
    """Every step in its own Python process, while this one keeps Windows awake (a laptop that
    went to sleep stopped the 4 Dec re-measure half-way)."""
    import subprocess

    from .overnight import keep_awake

    awake = keep_awake(True)
    log(f"deadlift timing run started (keep-awake: {'on' if awake else 'not available'})")
    try:
        for i, (what, args) in enumerate(STEPS, 1):
            log(f"{i}/{len(STEPS)} {what} ...")
            if subprocess.run([sys.executable, "-m", *args]).returncode != 0:
                log(f"step {i}/{len(STEPS)} stopped with an error: python -m {' '.join(args)}")
                return 1
        log("finished: results/timing_check/before_after.md and results/summary.md")
        return 0
    finally:
        keep_awake(False)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["replay", "compare", "all"])
    a = ap.parse_args(argv)
    log = Logger("12_timing_check")
    if a.what == "all":
        return run_all(log)
    try:
        return replay(log) if a.what == "replay" else compare(log)
    except Exception as e:
        import traceback

        log(f"STOPPED: {e.__class__.__name__}: {e}")
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
