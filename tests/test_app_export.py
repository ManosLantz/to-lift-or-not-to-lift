import math

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from plj import app_export as AE
from plj import train_eval as TE
from plj import transformer as TF


def _toy(n=60, C=29, T=64, seed=0):
    """Pose-like sequences (N, C, T): no-lifts have the bar channel sink in the middle of the lift."""
    rng = np.random.default_rng(seed)
    X = rng.normal(0, 0.05, (n, C, T)).astype(np.float32)
    X[:, :TF.N_JOINT_CH] += rng.normal(0, 0.5, (n, TF.N_JOINT_CH, 1)).astype(np.float32)   # a body shape
    y = ((np.arange(n) // 3) % 2).astype(int)
    X[y == 1, 24, 30:40] += 1.0
    lifts = np.array([["squat", "bench", "deadlift"][i % 3] for i in range(n)])
    return X, y, lifts


def test_view_augment_is_a_rotation_of_each_left_right_pair():
    gen = torch.Generator().manual_seed(0)
    X, _, _ = _toy(16)
    xb = torch.tensor(np.transpose(X, (0, 2, 1)))
    out = TF.view_augment(xb, gen, 1.0, 30.0)
    t0 = math.radians(30.0)
    for b in range(len(xb)):
        j = 12                                              # the hips (l_x, l_y, r_x, r_y)
        m0, d0 = (xb[b, :, j] + xb[b, :, j + 2]) / 2, (xb[b, :, j] - xb[b, :, j + 2]) / 2
        m1, d1 = (out[b, :, j] + out[b, :, j + 2]) / 2, (out[b, :, j] - out[b, :, j + 2]) / 2
        km = float((m1 * m0).sum() / (m0 * m0).sum())     # one camera yaw per sequence
        kd = float((d1 * d0).sum() / (d0 * d0).sum())
        assert torch.allclose(m1, km * m0, atol=1e-5) and torch.allclose(d1, kd * d0, atol=1e-5)
        assert (km * math.sin(t0)) ** 2 + (kd * math.cos(t0)) ** 2 == pytest.approx(1.0, abs=1e-4)
    assert torch.equal(out[:, :, 1:TF.N_JOINT_CH:2], xb[:, :, 1:TF.N_JOINT_CH:2])   # y unchanged
    ang = out[:, :, TF.N_JOINT_CH + 1:TF.N_JOINT_CH + 4]
    assert torch.isfinite(ang).all() and (ang >= 0).all() and (ang <= 1).all()
    assert torch.equal(TF.view_augment(xb, gen, 0.0), xb)                                 # p = 0: unchanged
    keep = torch.zeros(len(xb), dtype=torch.bool)
    assert torch.equal(TF.view_augment(xb, gen, 1.0, mask=keep), xb)                     # masked out: unchanged


def test_drop_arms_zeroes_only_the_arm_channels_of_the_masked_lifts():
    X, _, lifts = _toy(9)
    xb = torch.tensor(np.transpose(X, (0, 2, 1))).clone()
    le = torch.tensor([TF.LIFT_IDS[l] for l in lifts])
    TF.drop_arms(xb, TF._lift_mask(le, ["squat"]))
    sq = torch.tensor(lifts == "squat")
    assert (xb[sq][:, :, TF.ARM_CH] == 0).all()
    other = [c for c in range(xb.shape[2]) if c not in TF.ARM_CH]
    assert torch.equal(xb[sq][:, :, other], torch.tensor(np.transpose(X, (0, 2, 1)))[sq][:, :, other])
    assert not (xb[~sq][:, :, TF.ARM_CH] == 0).all()
    assert TF._lift_mask(le, "['squat']").tolist() == sq.tolist()                        # from a trials table


def test_cnn_with_phone_settings_ignores_the_arms():
    X, y, lifts = _toy(48)
    models = AE.cnn_nets(X, y, seeds=2, epochs=3, view=0.5, theta0=30.0, drop=True)
    p = AE.cnn_predict(models, X, drop=True)
    assert p.shape == (48,) and ((p >= 0) & (p <= 1)).all()
    X2 = X.copy()
    X2[:, TF.ARM_CH] = np.random.default_rng(1).normal(0, 3, X2[:, TF.ARM_CH].shape)
    assert np.allclose(AE.cnn_predict(models, X2, drop=True), p)
    js = AE.cnn_json(models[0])
    assert len(js["convs"]) == 3 and js["fc_w"]["shape"] == [2, 32]


def test_check_runs_with_a_tuned_config_that_predates_the_phone_settings(tmp_path, monkeypatch):
    """Regression: the tuned transformer config (results/transformer_best.json) has no view keys."""
    X, y, lifts = _toy(90)
    comps = np.where(np.arange(90) < 30, "test meet", "train meet")
    d = pd.DataFrame({"competition": comps, "lift": lifts})
    cards = np.where(y == 1, "red", "good")
    monkeypatch.setattr(TE, "official_test", lambda df: "test meet")
    cfg = {k: v for k, v in TF.DEFAULT_CFG.items() if k not in ("view", "view_theta0", "drop_arms")}
    cfg.update(steps=30, inputs="pose")
    phone = tmp_path / "phone.json"
    phone.write_text(__import__("json").dumps([{"X": X[i].tolist()} for i in range(3)]), encoding="utf-8")
    lines = []
    AE.check(d, X, lifts, y, cards, cfg, 1, lines.append, str(phone), tmp_path, epochs=2)
    md = (tmp_path / "check.md").read_text(encoding="utf-8")
    assert "| cnn squat |" in md and "| transformer phone squats no-lift |" in md
    assert any(ln.startswith("check meet:") for ln in lines) and any(ln.startswith("check phone:") for ln in lines)
