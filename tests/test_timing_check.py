"""Smoke test of plj.timing_check on a synthetic deadlift clip: replay (old vs new lift timing,
pictures) and compare (panel-3 before / after), with the pose file, clip and tables in a temp folder."""

import importlib

import numpy as np
import pandas as pd
import pytest

import synthetic as syn


def _cut_deadlift():
    fs, dur = 15.0, 20.0
    t = np.arange(0, dur, 1 / fs)
    u = 1 - syn.ramp(t, 3.0, 4.0) + syn.ramp(t, 6.0, 8.0) - syn.ramp(t, 15.0, 16.0) + syn.ramp(t, 16.5, 17.5)
    tt, k, c = syn.deadlift(fs=fs, dur=dur, u=u)
    seen = ~((tt >= 9.0) & (tt < 16.5))                      # close-up from 1 s into the hold
    return tt, k, seen


def _pose_file(tt, k, seen):
    T = len(tt)
    ids = np.where(seen, 0, -1)[:, None]
    lo, hi = np.nanmin(k, axis=1), np.nanmax(k, axis=1)
    boxes = np.where(seen[:, None], np.c_[lo - 20, hi + 20], np.nan)[:, None, :]
    kps = np.where(seen[:, None, None], k, np.nan)[:, None]
    kc = np.where(seen[:, None], 0.9, 0.0)[:, None]
    return {"t": tt, "ids": ids, "boxes": boxes, "box_conf": np.where(seen, 0.9, 0.0)[:, None],
            "kps": kps, "kps_conf": kc, "meta": {"fps": 15.0, "stride": 1, "width": 1280, "height": 720}}


def _clip(path, n, fs=15.0):
    cv2 = pytest.importorskip("cv2")
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fs, (640, 360))
    for i in range(n):
        fr = np.full((360, 640, 3), 90, np.uint8)
        cv2.putText(fr, str(i), (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 2)
        w.write(fr)
    w.release()


def test_replay_and_compare(tmp_path, monkeypatch):
    pytest.importorskip("imageio_ffmpeg")
    data, shared = tmp_path / "data", tmp_path / "shared"
    monkeypatch.setenv("PLJ_DATA", str(data))
    monkeypatch.setenv("PLJ_SHARED", str(shared))
    import plj.paths
    import plj.process
    import plj.timing_check
    mods = (plj.paths, plj.process, plj.timing_check)
    for m in mods:
        importlib.reload(m)
    try:
        _run(data, shared)
    finally:                                                # later tests see the real folders again
        monkeypatch.undo()
        for m in mods:
            importlib.reload(m)


def _run(data, shared):
    from plj import pose, timing_check as tc

    tt, k, seen = _cut_deadlift()
    pose.save(data / "pose" / "s1" / "s1_000.npz", _pose_file(tt, k, seen))
    clip = data / "clips" / "s1" / "s1_000.mp4"
    clip.parent.mkdir(parents=True)
    _clip(clip, len(tt))
    t0, t_on = 100.0, 113.0                                 # lights 5 s after the lockout (clip time 13 s)
    row = {"attempt_id": "s1_000", "stream_id": "s1", "competition": "IPF World Classic Open 2024",
           "session": "x", "t_on": t_on, "t_off": t_on + 5, "decision": "good", "card": None,
           "lift_hint": "deadlift", "lift_block": "deadlift", "lift_session_order": "deadlift", "clip": str(clip),
           "clip_t0": t0, "lift": "deadlift", "found": True,
           "t_lift_key": t0 + 1.0, "t_lift_top": t0 + 2.0, "lift_score": 0.01}     # the old, early pick
    bench = {**row, "attempt_id": "s1_001", "lift": "bench", "t_lift_top": t0 + 2.0}  # a late bench
    shared.mkdir(parents=True)
    pd.DataFrame([row, bench]).to_csv(shared / "attempts.csv", index=False)
    (shared / "results").mkdir()
    pred = pd.DataFrame({"split": "x", "attempt_id": ["s1_000", "s1_001"], "model": "panel-3",
                         "pred_no": [True, False]})
    pred.to_csv(shared / "results" / "predictions.csv", index=False)

    assert tc.main(["replay"]) == 0
    q = pd.read_csv(shared / "results" / "timing_check" / "deadlift_replay.csv")
    assert len(q) == 1 and bool(q["changed"].iloc[0]), q.T
    assert 7.0 - 13.0 <= q["new_key"].iloc[0] <= 8.5 - 13.0
    md = (shared / "results" / "timing_check" / "deadlift_timing.md").read_text(encoding="utf-8")
    assert "s1_000" in md
    assert (shared / "results" / "timing_check" / "deadlift_changed.jpg").exists()
    assert (shared / "results" / "timing_check" / "bench_late.jpg").exists()
    assert (shared / "results_before_dl_timing" / "attempts.csv").exists()

    pred.assign(pred_no=[False, False]).to_csv(shared / "results" / "predictions.csv", index=False)
    assert tc.main(["compare"]) == 0
    ba = (shared / "results" / "timing_check" / "before_after.md").read_text(encoding="utf-8")
    assert "deadlift" in ba and "relocated" in ba
