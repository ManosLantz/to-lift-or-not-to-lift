import numpy as np

import synthetic as syn
from plj import features, kinematics, rules


def analyse(t, k, c, lift=None):
    sig = kinematics.make_signals(t, k, c)
    guess, info = kinematics.classify_lift(sig)
    lift = lift or guess
    seg = kinematics.find_lift(sig, lift)
    assert seg is not None
    f = features.compute(sig, lift, seg)
    return guess, seg, f, rules.judge(f)


def test_squat_good_and_shallow():
    guess, seg, f, j = analyse(*syn.squat(depth_deg=12))
    assert guess == "squat"
    assert 1.5 < seg["start"] / 15 < 2.6 and 3.0 < seg["key"] / 15 < 4.0
    assert f["depth_margin"] > 0
    assert j["decision"] == "good", (f, j)
    _, _, f2, j2 = analyse(*syn.squat(depth_deg=-25))
    assert f2["depth_margin"] < f["depth_margin"] - 0.2
    assert j2["decision"] == "no" and j2["card"] == "red"


def test_squat_downward_movement():
    _, _, f, j = analyse(*syn.squat(depth_deg=12, redip=0.12))
    assert f["ascent_redip"] > 0.06
    assert j["decision"] == "no" and j["card"] == "blue"


def test_bench():
    guess, seg, f, j = analyse(*syn.bench(elbow_below=0.05, pause=0.6))
    assert guess == "bench"
    assert f["pause_s"] > 0.3
    assert j["decision"] == "good", (f, j)
    _, _, f2, j2 = analyse(*syn.bench(elbow_below=-0.4, pause=0.6))
    assert j2["decision"] == "no" and j2["card"] == "red"
    _, _, f3, j3 = analyse(*syn.bench(elbow_below=0.05, pause=0.0))
    assert f3["pause_s"] < f["pause_s"]


def test_bench_lift_near_the_lights_wins():
    """The lights come 1-4 s after the bench lockout: a bigger movement 12 s earlier (the set-up or the
    unrack) must not be taken for the lift when a press ends 3 s before the lights."""
    fs, dur = 15.0, 22.0
    t = np.arange(0, dur, 1 / fs)
    s = syn.bump(t, 2.0, 6.0, hold=0.5) + 0.6 * syn.bump(t, 13.0, 17.5, hold=0.6)    # the press: smaller
    tt, k, c = syn.bench(fs=fs, dur=dur, s=s)
    sig = kinematics.make_signals(tt, k, c)
    seg = kinematics.find_lift(sig, "bench", t_ref=20.5)
    assert 13.0 <= tt[seg["key"]] <= 17.5, tt[seg["key"]]
    assert kinematics.timing_prior(4.0, 3.0, "bench") == 1.0
    assert kinematics.timing_prior(13.0, 12.0, "bench") < 0.05
    assert kinematics.timing_prior(13.0, 12.0, "squat") == 1.0       # other lifts unchanged


def test_deadlift():
    guess, seg, f, j = analyse(*syn.deadlift())
    assert guess == "deadlift"
    assert f["knee_angle_top"] > 165 and f["torso_tilt_top"] < 10
    assert j["decision"] == "good", (f, j)
    _, _, f2, j2 = analyse(*syn.deadlift(lock_deg=145))
    assert j2["decision"] == "no" and j2["card"] == "red"
    _, _, f3, j3 = analyse(*syn.deadlift(hold=0.0))
    assert f3["top_hold_s"] < f["top_hold_s"]


def test_session_order():
    lifts = ["squat", "squat", "deadlift", "squat", "bench", "bench", "squat", "deadlift", "deadlift"]
    conf = [1, 1, 0.2, 1, 1, 1, 0.1, 1, 1]
    assert kinematics.enforce_session_order(lifts, conf) == [
        "squat", "squat", "squat", "squat", "bench", "bench", "bench", "deadlift", "deadlift"]


def test_sequence_shape():
    t, k, c = syn.squat()
    sig = kinematics.make_signals(t, k, c)
    seg = kinematics.find_lift(sig, "squat")
    X = features.sequence(sig, "squat", seg)
    assert X.shape == (len(features.SEQ_JOINTS) * 2 + 5, 64)
    assert np.isfinite(X).all()


def test_rule_tuning_recovers_threshold():
    rng = np.random.default_rng(0)
    rows = []
    for _ in range(200):
        d = rng.normal(0.0, 0.15)
        rows.append({"lift": "squat", "depth_margin": d, "knee_angle_end": 175, "ascent_redip": 0.0,
                     "decision": "good" if d > -0.05 else "no"})
    tuned = rules.tune(rows)
    thr = [r for r in tuned["squat"] if r["feature"] == "depth_margin"][0]["thr"]
    assert abs(thr - (-0.05)) < 0.03


def test_zoom_and_pan_invariance():
    t, k, c = syn.squat(depth_deg=12)
    zoom = np.linspace(1.0, 1.7, len(t))[:, None, None]
    pan = np.stack([np.linspace(0, 120, len(t)), np.linspace(0, -60, len(t))], axis=1)[:, None, :]
    kz = np.array([640.0, 360.0]) + zoom * (k - np.array([640.0, 360.0])) + pan
    _, seg, f, _ = analyse(t, k, c)
    _, segz, fz, _ = analyse(t, kz, c)
    assert abs(seg["key"] - segz["key"]) <= 1
    assert abs(f["depth_margin"] - fz["depth_margin"]) < 0.05
    assert abs(f["amplitude"] - fz["amplitude"]) < 0.15


def test_session_breaks():
    times = [10 + 60 * i for i in range(30)] + [2700 + 60 * i for i in range(30)] + [5400 + 60 * i for i in range(30)]
    lifts = kinematics.blocks_from_gaps(times)
    assert lifts[:30] == ["squat"] * 30 and lifts[30:60] == ["bench"] * 30 and lifts[60:] == ["deadlift"] * 30
    assert kinematics.blocks_from_gaps([60 * i for i in range(40)]) is None
