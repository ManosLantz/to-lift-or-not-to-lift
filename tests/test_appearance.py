import numpy as np

from plj.appearance import square_crop
from plj.process import crop_track


def test_square_crop_centres_the_lifter_and_pads_outside_the_frame():
    fr = np.zeros((360, 640, 3), np.uint8)
    fr[100:200, 300:340] = 255                                  # the "lifter"
    c = square_crop(fr, np.array([300.0, 100.0, 340.0, 200.0]), size=125)
    assert c.shape == (125, 125, 3)
    assert c[62, 62].mean() == 255 and c[62, 5].mean() == 0      # lifter in the middle, context around
    edge = square_crop(fr, np.array([600.0, 300.0, 660.0, 380.0]), size=64)
    assert edge.shape == (64, 64, 3)                            # partly outside the frame: padded


def test_crop_track_follows_the_sequence_and_fills_missing_boxes():
    t = np.arange(100) / 15.0
    box = np.tile(np.array([10.0, 20.0, 30.0, 60.0]), (100, 1))
    box[:, 0] += np.arange(100)
    box[40:60] = np.nan                                         # lifter not found in another shot
    out = crop_track(t, box, 10, 90, 64)
    assert out["crop_t"].shape == (64,) and out["crop_box"].shape == (64, 4)
    assert np.isclose(out["crop_t"][0], t[10]) and np.isclose(out["crop_t"][-1], t[90])
    assert np.isfinite(out["crop_box"]).all()
    assert np.all(np.diff(out["crop_box"][:, 0]) >= -1e-4)
    inside = (out["crop_t"] > t[41]) & (out["crop_t"] < t[58])
    assert set(np.round(out["crop_box"][inside, 0]).tolist()) <= {49.0, 70.0}   # nearest known box in the gap


def test_decision_window_sequence_keeps_real_time_and_masks_unseen_moments():
    import numpy as np

    from plj.features import sequence_window
    from plj.kinematics import make_signals

    T = 150
    t = np.arange(T) / 15.0                                   # 10 s at 15 fps
    kps = np.zeros((T, 17, 2))
    kps[:, :, 0] = 300 + np.arange(17)[None] * 3.0
    kps[:, :, 1] = 100 + np.arange(17)[None] * 12.0
    conf = np.ones((T, 17))
    kps[60:90] = np.nan                                        # lifter not seen for 2 s
    conf[60:90] = 0
    sig = make_signals(t, kps, conf, [(0, T - 1)])
    X = sequence_window(sig, "squat", -2.0, 10.0, 100)
    assert X.shape == (29, 100) and np.isfinite(X).all()
    tt = np.linspace(-2.0, 10.0, 100)
    assert X[-1][tt < -0.2].sum() == 0                         # before the clip starts: masked
    assert X[-1][(tt > 4.2) & (tt < 5.8)].sum() == 0           # while the lifter is unseen: masked
    assert X[-1][(tt > 1.0) & (tt < 3.5)].min() == 1


def test_broadcast_alignment_removes_a_session_offset():
    import numpy as np
    import pandas as pd

    from plj.align import align

    rng = np.random.default_rng(0)
    a = pd.DataFrame({"stream_id": "A", "lift": "bench", "found": True, "x": rng.normal(150, 5, 60)})
    b = pd.DataFrame({"stream_id": "B", "lift": "bench", "found": True, "x": rng.normal(140, 5, 60)})
    df = pd.concat([a, b], ignore_index=True)
    out = align(df, {"bench": ["x"]}, (df["stream_id"] == "A").values)
    assert abs(out.loc[out.stream_id == "B", "x"].median() - out.loc[out.stream_id == "A", "x"].median()) < 1e-6
    assert np.allclose(out.loc[out.stream_id == "A", "x"], df.loc[df.stream_id == "A", "x"])
