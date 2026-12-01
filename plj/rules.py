"""Rule-based judge: the IPF rules turned into checks on the measured features.

Each rule is (name, feature, direction, threshold, card):
    direction "min": the lift fails if feature < threshold
    direction "max": the lift fails if feature > threshold
A missing (NaN) feature never fails a rule. The first failed rule decides the
card colour. Default thresholds come from the rule book translated to keypoint
geometry; `tune()` adjusts each threshold on training data (one at a time, a
few rounds) to maximise balanced accuracy of good lift / no lift.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

RULES: dict[str, list[dict]] = {
    "squat": [
        # hip joint centre may sit slightly above the knee joint centre: crease vs top of knee
        {"name": "depth", "feature": "depth_margin", "dir": "min", "thr": -0.10, "card": "red"},
        {"name": "knee lockout", "feature": "knee_angle_end", "dir": "min", "thr": 160.0, "card": "blue"},
        {"name": "downward movement", "feature": "ascent_redip", "dir": "max", "thr": 0.06, "card": "blue"},
    ],
    "bench": [
        {"name": "elbow depth", "feature": "elbow_margin", "dir": "min", "thr": -0.15, "card": "red"},
        {"name": "downward movement", "feature": "press_redip", "dir": "max", "thr": 0.06, "card": "blue"},
        {"name": "arm lockout", "feature": "elbow_angle_end", "dir": "min", "thr": 155.0, "card": "blue"},
        {"name": "no pause", "feature": "pause_s", "dir": "min", "thr": 0.20, "card": "yellow"},
    ],
    "deadlift": [
        {"name": "knee lockout", "feature": "knee_angle_top", "dir": "min", "thr": 160.0, "card": "red"},
        {"name": "standing erect", "feature": "torso_tilt_top", "dir": "max", "thr": 25.0, "card": "red"},
        {"name": "downward movement", "feature": "pull_redip", "dir": "max", "thr": 0.06, "card": "blue"},
        {"name": "hitching", "feature": "hitch_deg", "dir": "max", "thr": 15.0, "card": "blue"},
        {"name": "lowered too early", "feature": "top_hold_s", "dir": "min", "thr": 0.15, "card": "yellow"},
    ],
}


def fails(rule: dict, value) -> bool:
    if value is None or not np.isfinite(value):
        return False
    return value < rule["thr"] if rule["dir"] == "min" else value > rule["thr"]


def judge(features: dict, rules: dict | None = None) -> dict:
    """{'decision': 'good'|'no', 'card': '-'|'red'|'blue'|'yellow', 'failed': [rule names]}"""
    rules = rules or RULES
    lift = features.get("lift")
    failed = [r for r in rules.get(lift, []) if fails(r, features.get(r["feature"]))]
    if not failed:
        return {"decision": "good", "card": "-", "failed": []}
    return {"decision": "no", "card": failed[0]["card"], "failed": [r["name"] for r in failed]}


def balanced_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true, y_pred = np.asarray(y_true, bool), np.asarray(y_pred, bool)
    tpr = (y_pred & y_true).sum() / max(1, y_true.sum())
    tnr = (~y_pred & ~y_true).sum() / max(1, (~y_true).sum())
    return 0.5 * (tpr + tnr)


def tune(rows: list[dict], rounds: int = 3, rules: dict | None = None) -> dict:
    """Adjust thresholds per lift on training rows (dicts with features + 'decision')."""
    import copy

    rules = copy.deepcopy(rules or RULES)
    for lift, rl in rules.items():
        data = [r for r in rows if r.get("lift") == lift]
        if len(data) < 10:
            continue
        y = np.array([r["decision"] == "no" for r in data])
        if y.all() or (~y).all():
            continue

        def score() -> float:
            pred = np.array([judge(r, {lift: rl})["decision"] == "no" for r in data])
            return balanced_accuracy(y, pred)

        for _ in range(rounds):
            for rule in rl:
                vals = np.array([r.get(rule["feature"], np.nan) for r in data], float)
                vals = vals[np.isfinite(vals)]
                if len(vals) < 5:
                    continue
                cands = np.unique(np.concatenate([[rule["thr"]], np.percentile(vals, np.linspace(0, 100, 41))]))
                # "off" = threshold beyond the data so the rule never fires
                off = vals.min() - 1 if rule["dir"] == "min" else vals.max() + 1
                cands = np.append(cands, off)
                best_thr, best = rule["thr"], score()
                for c in cands:
                    rule["thr"] = float(c)
                    sc = score()
                    if sc > best + 1e-9:
                        best, best_thr = sc, float(c)
                rule["thr"] = best_thr
    return rules


def save_rules(rules: dict, path: str | Path) -> None:
    Path(path).write_text(json.dumps(rules, indent=2), encoding="utf-8")


def load_rules(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))
