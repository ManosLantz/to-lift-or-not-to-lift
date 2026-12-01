import numpy as np

import synthetic as syn
from plj import kinematics, pose


def _det(boxes, conf, kps, kc):
    return {"boxes": np.array(boxes, float), "box_conf": np.array(conf, float),
            "kps": np.array(kps, float), "kps_conf": np.array(kc, float)}


def test_unrotate_is_exact_inverse():
    W, H = 1280, 720
    k = np.random.default_rng(0).uniform(0, 700, (2, 17, 2))
    d = _det([[100, 50, 300, 400], [500, 100, 700, 600]], [0.9, 0.5], k, np.ones((2, 17)))
    r = pose._unrotate(pose._unrotate(d, W, H), W, H)
    assert np.allclose(r["boxes"], d["boxes"]) and np.allclose(r["kps"], d["kps"])
    once = pose._unrotate(d, W, H)
    assert (once["boxes"][:, 2] > once["boxes"][:, 0]).all() and (once["boxes"][:, 3] > once["boxes"][:, 1]).all()


def test_merge_keeps_best_joints_and_unmatched_people():
    k1 = np.zeros((1, 17, 2))
    k2 = np.ones((1, 17, 2))
    c1 = np.full((1, 17), 0.2)
    c2 = np.full((1, 17), 0.9)
    c2[0, :5] = 0.1                                   # the rotated pass is worse on the head
    a = _det([[100, 100, 300, 400]], [0.1], k1, c1)
    b = _det([[105, 98, 302, 405], [800, 100, 900, 400]], [0.7, 0.8], np.concatenate([k2, k2]),
             np.concatenate([c2, c2]))
    m = pose.merge_detections(a, b)
    assert len(m["boxes"]) == 2
    i = int(np.argmin(m["boxes"][:, 0]))
    assert m["box_conf"][i] == 0.7
    assert (m["kps"][i, :5] == 0).all() and (m["kps"][i, 5:] == 1).all()


def test_variant_switches_between_upright_and_rotated():
    d = {"t": np.arange(3.0), "meta": {}, "ids": np.zeros((3, 1)), "boxes": np.zeros((3, 1, 4)),
         "box_conf": np.zeros((3, 1)), "kps": np.zeros((3, 1, 17, 2)), "kps_conf": np.zeros((3, 1, 17))}
    d.update({f"rot_{k}": v + 1 for k, v in d.items() if k in pose.KEYS})
    assert (pose.variant(d, "rotated")["kps"] == 1).all() and (pose.variant(d)["kps"] == 0).all()
    assert "rot_kps" not in pose.variant(d, "rotated")


def test_iou_tracker_keeps_ids_through_a_short_miss():
    tr = pose.IoUTracker(max_age=5)
    a = np.array([[100, 100, 200, 400], [600, 100, 700, 400]], float)
    ids0 = tr.update(a)
    ids1 = tr.update(a[::-1] + 3)
    assert ids1[0] == ids0[1] and ids1[1] == ids0[0]
    tr.update(a[:1])                                  # second person missed for one frame
    ids3 = tr.update(a + 2)
    assert set(ids3) == set(ids0)


def test_bench_followed_across_a_camera_cut():
    t, k, c = syn.bench(elbow_below=0.05, pause=0.8)
    n = len(t)
    cut = int(np.searchsorted(t, 3.2))               # the camera changes during the descent
    k2 = k.copy()
    k2[cut:] = np.array([900.0, 200.0]) + 0.6 * (k[cut:] - k[cut:, :1].mean(axis=1, keepdims=True))
    sig = kinematics.make_signals(t, k2, c, shots=[(0, cut - 1), (cut, n - 1)])
    seg = kinematics.find_lift(sig, "bench")
    assert seg is not None and seg["start"] < cut < seg["key"]
    assert 0.5 < seg["amplitude"] < 1.5


def test_session_order_prefers_switching_at_breaks():
    guesses = ["squat"] * 6 + ["bench", "squat", "bench", "bench", "bench", "bench"]
    conf = [1.0] * 6 + [0.3, 0.3, 1, 1, 1, 1]
    gaps = [60.0] * 12
    gaps[6] = 900.0                                   # the long break is before attempt 6
    assert kinematics.enforce_session_order(guesses, conf, gaps)[6:8] == ["bench", "bench"]


def test_two_sessions_in_one_stream():
    one = ["squat"] * 8 + ["bench"] * 8 + ["deadlift"] * 8
    guesses = one + one
    conf = [0.8] * len(guesses)
    guesses[3], guesses[30] = "deadlift", "squat"       # two wrong guesses
    gaps = [90.0] * len(guesses)
    for i in (8, 16, 24, 32, 40):
        gaps[i] = 1200.0
    out = kinematics.enforce_session_order(guesses, conf, gaps, cyclic=True)
    assert out == one + one
