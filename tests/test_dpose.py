"""D-PoSE's SMPL-X joints are measured by the same code as SAM 3D Body's (app/test/meet_dpose.py -> plj/depth3d.py)."""
import sys
from pathlib import Path

import numpy as np

from plj import depth3d as D3
from test_depth3d import _rot, _squat

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app" / "test"))
import meet_dpose as M  # noqa: E402


def _smplx_from_mhr(kp: np.ndarray) -> np.ndarray:
    """66 x 3 SMPL-X joints (smplx package order) holding the hips, knees, ankles, shoulders and feet of an MHR70
    skeleton; the rest are junk that must not be read."""
    j = np.full((66, 3), 99.0)
    j[[1, 2]], j[[4, 5]], j[[7, 8]], j[[16, 17]] = kp[[9, 10]], kp[[11, 12]], kp[[13, 14]], kp[[5, 6]]
    j[60:66] = kp[15:21]
    return j


def test_same_measures_as_sam3d():
    for depth in (-0.3, 0.0, 0.2):
        kp = _rot(_squat(depth), 12, 25)
        kp[[5, 6]] = kp[[9, 10]] + [0.0, 0.5, 0.0]
        back = M.to_mhr70(_smplx_from_mhr(kp))
        assert np.isclose(D3.frame_depth(back), D3.frame_depth(kp))
        assert np.isclose(D3.frame_knee_angle(back), D3.frame_knee_angle(kp))
        assert np.isclose(M.frame_features(_smplx_from_mhr(kp))["margin_feet"], depth, atol=1e-6)


def test_deeper_squat_scores_deeper():
    deep, high = (_smplx_from_mhr(_rot(_squat(d), 8, 30)) for d in (0.15, -0.25))
    assert M.frame_features(deep)["margin_feet"] > M.frame_features(high)["margin_feet"]
    assert M.frame_features(deep)["knee_angle"] < M.frame_features(high)["knee_angle"]


def test_camera_up_sign():
    j = np.zeros((66, 3))
    j[[1, 2], 1] = 1.0                       # camera y points down: hips lower than the knees
    j[[1, 2], 0], j[[4, 5], 0] = [-0.1, 0.1], [-0.1, 0.1]
    j[[4, 5], 2] = -0.5
    assert M.frame_features(j)["margin_cam"] > 0
