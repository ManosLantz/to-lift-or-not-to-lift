import numpy as np
import pandas as pd

from plj import depth3d as D3
from plj import rulebook as RB


def _squat(depth: float, shin_lean_deg: float = 30.0, thigh: float = 0.45, shin: float = 0.42) -> np.ndarray:
    """70 x 3 keypoints of a side-on squat in a y-up world: feet flat at y = 0, thighs pointing forward (+x) from
    the hips to the knees; `depth` = how far the hips are below the knees in thigh lengths."""
    kp = np.zeros((70, 3))
    lean = np.radians(shin_lean_deg)
    for side, z in ((0, 0.12), (1, -0.12)):
        ankle = np.array([0.0, 0.08, z])
        knee = ankle + shin * np.array([np.sin(lean), np.cos(lean), 0.0])
        hip = knee + thigh * np.array([-np.sqrt(1 - depth ** 2), -depth, 0.0])
        h, k, a = D3.LEGS[side]
        kp[h], kp[k], kp[a] = hip, knee, ankle
        big, small, heel = (15, 16, 17) if side == 0 else (18, 19, 20)
        kp[big] = [0.18, 0.0, z + 0.02]
        kp[small] = [0.17, 0.0, z - 0.03]
        kp[heel] = [-0.06, 0.0, z]
    return kp


def _rot(kp, deg_x, deg_y, shift=(0.3, -1.2, 4.0)):
    ax, ay = np.radians(deg_x), np.radians(deg_y)
    rx = np.array([[1, 0, 0], [0, np.cos(ax), -np.sin(ax)], [0, np.sin(ax), np.cos(ax)]])
    ry = np.array([[np.cos(ay), 0, np.sin(ay)], [0, 1, 0], [-np.sin(ay), 0, np.cos(ay)]])
    return kp @ (rx @ ry).T + np.array(shift)


def test_depth_and_knee_angle_of_a_known_squat():
    kp = _squat(0.10)
    assert abs(D3.frame_depth(kp) - 0.10) < 1e-6
    # thigh 5.7 degrees below parallel, shin leaning 30 degrees: knee angle = 90 - 30 - 5.7
    assert abs(D3.frame_knee_angle(kp) - (90 - 30 - np.degrees(np.arcsin(0.10)))) < 1e-6


def test_camera_tilt_and_mirror_do_not_change_the_measures():
    kp = _squat(-0.05)
    for dx, dy in ((10, 0), (-25, 70), (40, -120)):
        r = _rot(kp, dx, dy)
        assert abs(D3.frame_depth(r) + 0.05) < 1e-6
        assert abs(D3.frame_knee_angle(r) - D3.frame_knee_angle(kp)) < 1e-6
    flipped = kp * np.array([1, -1, 1])          # camera space, y down: "up" comes from the feet, not the axis
    assert abs(D3.frame_depth(flipped) + 0.05) < 1e-6


def test_squat_features_take_the_deepest_frame(tmp_path):
    frames = np.stack([_squat(d) for d in (-0.4, -0.1, 0.12, 0.05)])
    f = D3.squat_features(frames)
    assert abs(f["depth_3d"] - 0.12) < 1e-6
    assert abs(f["knee_angle_3d"] - D3.frame_knee_angle(_squat(0.12))) < 1e-6
    bad = np.full((2, 70, 3), np.nan)
    assert np.isnan(D3.squat_features(bad)["depth_3d"])


def test_load_caches_and_rebuilds(tmp_path):
    npz = tmp_path / "results" / "sam3d" / "npz"
    npz.mkdir(parents=True)
    assert D3.load(tmp_path) is None
    np.savez_compressed(npz / "a1.npz", kp3d=np.stack([_squat(0.1)]).astype(np.float32))
    d = D3.load(tmp_path)
    assert list(d["attempt_id"]) == ["a1"] and (tmp_path / "depth3d.csv").exists()
    np.savez_compressed(npz / "a2.npz", kp3d=np.stack([_squat(-0.2), _squat(0.0)]).astype(np.float32))
    d = D3.load(tmp_path)                        # a new squat: the cache is rebuilt
    assert sorted(d["attempt_id"]) == ["a1", "a2"]
    assert abs(d.set_index("attempt_id").loc["a2", "depth_3d"]) < 1e-5


def test_merge_needs_most_squats_measured():
    df = pd.DataFrame({"attempt_id": [f"s{i}" for i in range(10)] + ["b0"], "lift": ["squat"] * 10 + ["bench"],
                       "found": [True] * 11}, index=range(100, 111))
    d3 = pd.DataFrame({"attempt_id": [f"s{i}" for i in range(9)], "depth_3d": np.linspace(-0.1, 0.3, 9),
                       "knee_angle_3d": 50.0})
    out, msg = D3.merge(df, d3)
    assert "9 of 10" in msg and list(out.index) == list(df.index)
    assert out.loc[100, "depth_3d"] == -0.1 and np.isnan(out.loc[109, "depth_3d"]) and np.isnan(out.loc[110, "depth_3d"])
    out, msg = D3.merge(df, d3.iloc[:5])         # only half of the squats: not used
    assert "depth_3d" not in out and "not used" in msg
    out, msg = D3.merge(df, None)
    assert "depth_3d" not in out
    out, msg = D3.merge(df, d3.iloc[:5], full_run=True)      # every squat aimed at was done: used
    assert "depth_3d" in out and "5 of 10" in msg
    out, msg = D3.merge(df, d3, full_run=False)               # the full run stopped half-way: not used
    assert "depth_3d" not in out and "not finished" in msg


def test_complete_checks_the_full_run(tmp_path):
    import json

    sam = tmp_path / "results" / "sam3d"
    (sam / "npz").mkdir(parents=True)
    assert D3.complete(tmp_path) is None
    (sam / "jobs_all.json").write_text(json.dumps([{"id": "a1"}, {"id": "a2"}]), encoding="utf-8")
    np.savez_compressed(sam / "npz" / "a1.npz", kp3d=np.stack([_squat(0.1)]).astype(np.float32))
    assert D3.complete(tmp_path) is False
    np.savez_compressed(sam / "npz" / "a2.npz", kp3d=np.stack([_squat(0.1)]).astype(np.float32))
    assert D3.complete(tmp_path) is True
    ids = [{"id": f"b{i}"} for i in range(100)]              # 98 of 100 done: a clip or two unreadable - finished
    (sam / "jobs_all.json").write_text(json.dumps(ids), encoding="utf-8")
    for i in range(98):
        np.savez_compressed(sam / "npz" / f"b{i}.npz", kp3d=np.stack([_squat(0.1)]).astype(np.float32))
    assert D3.complete(tmp_path) is True


def test_rule_book_uses_3d_rules_only_when_measured():
    rng = np.random.default_rng(0)
    rows = []
    for _ in range(300):
        d = rng.normal(0.18, 0.12)
        rows.append({"lift": "squat", "found": True, "depth_margin": rng.normal(0, 0.3), "knee_angle_end": 175.0,
                     "ascent_redip": 0.0, "depth_3d": d, "knee_angle_3d": 52 - 40 * (d - 0.18) + rng.normal(0, 8),
                     "y": int(d < 0.07)})
    m = RB.fit(rows)["squat"]
    rule = {q["feature"]: q for q in m["rules"]}
    assert rule["depth_3d"]["reliability"] > 0.5 and abs(rule["depth_3d"]["thr"] - 0.07) < 0.03
    without = [{k: v for k, v in r.items() if k not in D3.COLS} for r in rows]
    m2 = RB.fit(without)["squat"]
    assert not any(q["feature"] in D3.COLS for q in m2["rules"])


def test_deadlift_lockout_measures():
    kp = np.zeros((70, 3))
    for side, z in ((0, 0.12), (1, -0.12)):
        h, k, a = D3.LEGS[side]
        kp[a], kp[k] = [0, 0.08, z], [0, 0.5, z]
        bend = np.radians(10)                                      # knees 10 degrees short of straight
        kp[h] = kp[k] + 0.45 * np.array([-np.sin(bend), np.cos(bend), 0])
        kp[5 + side] = kp[h] + [0.0, 0.5, 0]                       # torso upright
        big, small, heel = (15, 16, 17) if side == 0 else (18, 19, 20)
        kp[big], kp[small], kp[heel] = [0.18, 0, z], [0.17, 0, z - 0.03], [-0.06, 0, z]
    f = D3.deadlift_features(np.stack([_rot(kp, 15, 40)]))      # any camera
    assert abs(f["knee_angle_top_3d"] - 170) < 1e-6
    assert abs(f["torso_lean_top_3d"]) < 1e-6
    assert abs(f["hip_angle_top_3d"] - 170) < 1e-6           # hip-knee line 10 degrees off the upright torso
