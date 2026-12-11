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


def _cut(c, t, t0, t1):
    """The lifter is not seen between t0 and t1 (the broadcast cut to a close-up)."""
    c = c.copy()
    c[(t >= t0) & (t < t1)] = 0.0
    return c


def test_deadlift_pull_cut_off_during_the_hold():
    """9 Dec 2026: the broadcast often cuts away while the lifter holds the lockout, so the pull's
    stretch of measurable frames ENDS at the lockout. That pull must win over the lifter standing
    at the bar before the set-up bend, which comes 10+ s before the lights."""
    fs, dur = 15.0, 20.0
    t = np.arange(0, dur, 1 / fs)
    u = 1 - syn.ramp(t, 3.0, 4.0) + syn.ramp(t, 6.0, 8.0)        # stand, bend to the bar, set up, pull
    u = u - syn.ramp(t, 15.0, 16.0)                              # lowered (unseen) ...
    u = u + syn.ramp(t, 16.5, 17.5)                              # ... and standing up again
    tt, k, c = syn.deadlift(fs=fs, dur=dur, u=u)
    c = _cut(c, tt, 9.0, 16.5)                                   # close-up from 1 s into the hold
    sig = kinematics.make_signals(tt, k, c)
    seg = kinematics.find_lift(sig, "deadlift", t_ref=13.0)      # lights 5 s after the lockout
    assert seg is not None and seg.get("open_end"), seg
    assert 7.0 <= tt[seg["key"]] <= 8.5, tt[seg["key"]]
    # phone mode (no lights): unchanged, no open-ended candidates
    seg0 = kinematics.find_lift(sig, "deadlift")
    assert seg0 is None or not seg0.get("open_end")


def test_deadlift_standing_up_into_a_cut_is_not_the_lift():
    """A clean pull, hold and lowering, then the lifter stands up right before a cut and the lights:
    the stand-up (open-ended, lockout < 2 s before the lights) is not a candidate at all."""
    fs, dur = 15.0, 14.0
    t = np.arange(0, dur, 1 / fs)
    u = syn.ramp(t, 3.0, 5.0) - syn.ramp(t, 6.5, 7.5) + syn.ramp(t, 8.5, 9.5)
    tt, k, c = syn.deadlift(fs=fs, dur=dur, u=u)
    c = _cut(c, tt, 9.8, dur)
    sig = kinematics.make_signals(tt, k, c)
    seg = kinematics.find_lift(sig, "deadlift", t_ref=10.5)
    assert seg is not None and 4.0 <= tt[seg["key"]] <= 6.0, tt[seg["key"]]
    assert not seg.get("open_end")
    assert kinematics.timing_prior(1.0, 0.5, "deadlift", open_end=True) == 0.0
    assert kinematics.timing_prior(3.0, 0.5, "deadlift", open_end=True) == kinematics.timing_prior(3.0, 0.5, "deadlift")


def test_cut_off_deadlift_leaves_the_unseen_lowering_unknown():
    """The hold and the lowering after the cut are not filmed: no evidence for or against them."""
    fs, dur = 15.0, 20.0
    t = np.arange(0, dur, 1 / fs)
    u = 1 - syn.ramp(t, 3.0, 4.0) + syn.ramp(t, 6.0, 8.0) - syn.ramp(t, 15.0, 16.0)
    tt, k, c = syn.deadlift(fs=fs, dur=dur, u=u)
    sig = kinematics.make_signals(tt, k, _cut(c, tt, 8.5, dur))
    seg = kinematics.find_lift(sig, "deadlift", t_ref=13.0)
    f = features.compute(sig, "deadlift", seg)
    assert seg["open_end"] and f["knee_angle_top"] > 165
    assert np.isnan(f["lowered_frac"]) and np.isnan(f["top_hold_s"]) and np.isnan(f["lower_speed"])


def test_stand_up_into_a_cut_is_never_picked_even_without_a_better_candidate():
    """A failed pull that never shows up as a movement, then the lifter stands up into a cut
    right before the lights: the stand-up must not be returned (9 Dec 2026: such picks showed
    the lifter walking away)."""
    fs, dur = 15.0, 14.0
    t = np.arange(0, dur, 1 / fs)
    u = syn.ramp(t, 8.8, 9.8)                    # hands at the floor (failed pull not seen), then up
    tt, k, c = syn.deadlift(fs=fs, dur=dur, u=u)
    sig = kinematics.make_signals(tt, k, _cut(c, tt, 9.9, dur))
    seg = kinematics.find_lift(sig, "deadlift", t_ref=10.8)
    assert seg is None or not seg.get("open_end"), (tt[seg["key"]], seg)   # a 0.1 weight returned it

