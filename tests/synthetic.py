"""Stick-figure lifts (side view, image coordinates with y down) for unit tests."""

import numpy as np

from plj.pose import KP

S = 200.0          # pixels per metre-ish unit
SHANK, THIGH, TORSO, UPPER, FORE = 0.45, 0.45, 0.55, 0.30, 0.28
ANKLE = np.array([300.0, 650.0])


def _empty(T):
    return np.zeros((T, 17, 2))


def _set(k, i, name, p, off=np.array([0.0, 0.0])):
    k[i, KP["l_" + name]] = p + off
    k[i, KP["r_" + name]] = p - off


def ramp(t, t0, t1):
    """Smooth 0 -> 1 between t0 and t1 (0 before, 1 after)."""
    x = np.clip((t - t0) / (t1 - t0), 0, 1)
    return 0.5 - 0.5 * np.cos(np.pi * x)


def bump(t, t0, t1, hold=0.0):
    """0 -> 1 -> 0 smooth profile between t0 and t1 with an optional hold at 1."""
    mid = (t0 + t1) / 2
    half = (t1 - t0 - hold) / 2
    out = np.zeros_like(t)
    down = (t >= t0) & (t < t0 + half)
    out[down] = 0.5 - 0.5 * np.cos(np.pi * (t[down] - t0) / half)
    out[(t >= t0 + half) & (t <= t0 + half + hold)] = 1.0
    up = (t > t0 + half + hold) & (t <= t1)
    out[up] = 0.5 + 0.5 * np.cos(np.pi * (t[up] - (t0 + half + hold)) / half)
    return out


def squat(depth_deg=10.0, fs=15.0, dur=8.0, redip=0.0, lock_deg=178.0):
    """depth_deg: thigh angle below horizontal at the bottom (negative = above parallel).
    redip: size of a downward bar movement during the ascent (torso lengths)."""
    t = np.arange(0, dur, 1 / fs)
    s = bump(t, 2.0, 5.0, hold=0.2)
    if redip:
        s = s + redip * 3 * np.exp(-((t - 4.3) / 0.15) ** 2)  # a dip during the ascent
    k = _empty(len(t))
    for i, si in enumerate(s):
        alpha = np.radians(35 * si)
        knee = ANKLE + S * SHANK * np.array([np.sin(alpha), -np.cos(alpha)])
        a = np.radians(90 - si * (90 + depth_deg))
        hip = knee + S * THIGH * np.array([-np.cos(a), -np.sin(a)])
        g = np.radians(40 * si)
        sh = hip + S * TORSO * np.array([np.sin(g), -np.cos(g)])
        end_lock = 180 - lock_deg
        if t[i] > 5.0 and end_lock:  # knees not locked at the end
            knee = knee + np.array([S * 0.05, 0])
        off = np.array([2.0, 0.0])
        _set(k, i, "ankle", ANKLE, off)
        _set(k, i, "knee", knee, off)
        _set(k, i, "hip", hip, off)
        _set(k, i, "shoulder", sh, off)
        _set(k, i, "elbow", sh + S * np.array([-0.1, 0.2]), off)
        _set(k, i, "wrist", sh + S * np.array([0.05, 0.05]), off)
        k[i, KP["nose"]] = sh + S * np.array([0.05, -0.2])
    return t, k, np.ones((len(t), 17))


def bench(elbow_below=0.05, pause=0.6, fs=15.0, dur=8.0, redip=0.0, s=None):
    """Lying lifter (torso horizontal). elbow_below: elbow below shoulder at the bottom (torso lengths).
    s: the bar's path (0 = arms up, 1 = on the chest) per frame, instead of one press at 2-5 s."""
    t = np.arange(0, dur, 1 / fs)
    if s is None:
        s = bump(t, 2.0, 5.0 + pause, hold=pause)
    if redip:
        s = s + redip * 3 * np.exp(-((t - (4.0 + pause)) / 0.15) ** 2)
    k = _empty(len(t))
    hip = np.array([250.0, 450.0])
    sh = hip + np.array([S * TORSO, 0.0])
    L = S * TORSO
    for i, si in enumerate(s):
        wrist_y = sh[1] - S * 0.55 + si * (S * 0.55 - S * 0.12)
        elbow_y = sh[1] - S * 0.30 + si * (S * 0.30 + elbow_below * L)
        off = np.array([0.0, 1.0])
        _set(k, i, "hip", hip, off)
        _set(k, i, "shoulder", sh, off)
        _set(k, i, "knee", hip + np.array([-S * 0.45, 0.1 * S]), off)
        _set(k, i, "ankle", hip + np.array([-S * 0.55, 0.5 * S]), off)
        _set(k, i, "elbow", np.array([sh[0] + 0.05 * S, elbow_y]), off)
        _set(k, i, "wrist", np.array([sh[0], wrist_y]), off)
        k[i, KP["nose"]] = sh + np.array([S * 0.2, -0.05 * S])
    return t, k, np.ones((len(t), 17))


def deadlift(lock_deg=178.0, fs=15.0, dur=8.0, hold=1.0, redip=0.0, u=None):
    """u: the bar's height per frame (0 = floor, 1 = lockout / standing), instead of one pull at 2-4 s."""
    t = np.arange(0, dur, 1 / fs)
    if u is None:
        u = np.clip((t - 2.0) / 2.0, 0, 1)
        u = 0.5 - 0.5 * np.cos(np.pi * u)                  # 0 at floor -> 1 at lockout
        down = t > 4.0 + hold
        u[down] = np.clip(1 - (t[down] - 4.0 - hold) / 1.0, 0, 1)
    u = np.asarray(u, dtype=float).copy()
    if redip:
        u = u - redip * 3 * np.exp(-((t - 3.2) / 0.15) ** 2)
    k = _empty(len(t))
    for i, ui in enumerate(u):
        knee_ang = 120 + ui * (lock_deg - 120)
        tilt = 55 * (1 - ui)
        alpha = np.radians(25 * (1 - ui))
        knee = ANKLE + S * SHANK * np.array([np.sin(alpha), -np.cos(alpha)])
        # thigh direction so that the knee angle is knee_ang
        a = np.radians(90 - alpha * 180 / np.pi) + np.radians(180 - knee_ang)
        hip = knee + S * THIGH * np.array([-np.cos(a), -np.sin(a)])
        g = np.radians(tilt)
        sh = hip + S * TORSO * np.array([np.sin(g), -np.cos(g)])
        wrist = sh + S * np.array([0.0, UPPER + FORE])
        off = np.array([2.0, 0.0])
        _set(k, i, "ankle", ANKLE, off)
        _set(k, i, "knee", knee, off)
        _set(k, i, "hip", hip, off)
        _set(k, i, "shoulder", sh, off)
        _set(k, i, "elbow", sh + S * np.array([0.0, UPPER]), off)
        _set(k, i, "wrist", wrist, off)
        k[i, KP["nose"]] = sh + S * np.array([0.1, -0.2])
    return t, k, np.ones((len(t), 17))
