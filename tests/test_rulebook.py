import numpy as np

from plj import rulebook as RB


def _rows(n=400, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        knee = rng.normal(165, 8)                       # knee angle at lockout
        tilt = rng.normal(15, 8)
        amp = rng.normal(1.1, 0.25)
        no = knee < 156 or amp < 0.7                    # the "true" rule book of this toy world
        if rng.random() < 0.05:                         # a few judging mistakes
            no = not no
        rows.append({"lift": "deadlift", "found": True, "knee_angle_top": knee, "torso_tilt_top": tilt,
                     "amplitude": amp, "pull_redip": 0.0, "hitch_deg": 0.0, "top_hold_s": 1.0,
                     "lowered_frac": 1.0, "y": int(no)})
    return rows


def test_learned_rule_book_finds_the_thresholds():
    rows = _rows()
    m = RB.fit(rows)["deadlift"]
    rule = {q["feature"]: q for q in m["rules"]}
    assert abs(rule["knee_angle_top"]["thr"] - 156) < 3              # moved from the rule book's 160
    assert rule["knee_angle_top"]["reliability"] > 0.7
    assert abs(rule["amplitude"]["thr"] - 0.7) < 0.1
    test = _rows(seed=1)
    pred = RB.predict({"deadlift": m}, test)
    y = np.array([r["y"] for r in test], bool)
    p = np.array([q["decision"] == "no" for q in pred])
    ba = 0.5 * ((p & y).sum() / y.sum() + (~p & ~y).sum() / (~y).sum())
    assert ba > 0.85
    assert "knee lockout" in RB.describe({"deadlift": m})


def test_missing_measurement_never_breaks_a_rule():
    m = RB.fit(_rows())
    out = RB.predict(m, [{"lift": "deadlift", "found": True}])
    assert out[0]["decision"] == "good"
    assert RB.predict(m, [{"lift": "deadlift", "found": False}])[0]["p_no"] == 0.0


def test_exact_gradient_matches_central_differences():
    rng = np.random.default_rng(3)
    n, k = 200, 4
    X = rng.normal(size=(n, k))
    X[rng.random((n, k)) < 0.1] = np.nan                           # missing measurements
    y = (rng.random(n) < 0.3).astype(float)
    cw = np.where(y == 1, 0.5 / y.sum(), 0.5 / (1 - y).sum())
    sign = np.array([1.0, -1.0, 1.0, -1.0])
    thr0, scale = np.zeros(k), np.ones(k)
    p = np.concatenate([rng.normal(0, 0.5, k), np.log(0.3) + rng.normal(0, 0.2, k), rng.normal(0, 1, k), [-1.5]])
    f, g = RB._loss_grad(p, X, y, cw, sign, thr0, scale, 0.1, 0.01)
    h = 1e-6
    num = np.array([(RB._loss_grad(p + h * e, X, y, cw, sign, thr0, scale, 0.1, 0.01)[0]
                     - RB._loss_grad(p - h * e, X, y, cw, sign, thr0, scale, 0.1, 0.01)[0]) / (2 * h) for e in np.eye(len(p))])
    assert np.allclose(g, num, rtol=1e-4, atol=1e-7)


def test_fit_is_stable_under_rounding_noise():
    rows = _rows()
    a = RB.fit(rows)["deadlift"]
    nudged = [{**r, "knee_angle_top": r["knee_angle_top"] * (1 + 1e-9)} for r in rows]
    b = RB.fit(nudged)["deadlift"]
    for qa, qb in zip(a["rules"], b["rules"]):
        assert abs(qa["thr"] - qb["thr"]) < 1e-3 * max(1.0, abs(qa["thr"]))


def test_rule_cards_are_learned_from_the_referees():
    rows = _rows()
    for r in rows:                                    # referees show yellow on every no-lift
        r["card"] = "yellow" if r["y"] == 1 else None
    m = RB.fit(rows)["deadlift"]
    knee = next(q for q in m["rules"] if q["feature"] == "knee_angle_top")
    assert knee["card_rulebook"] == "red" and knee["card"] == "yellow"
