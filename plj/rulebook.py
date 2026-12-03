"""Learned rule book ("rules-learned"): the IPF rules, with their numbers learned from the data.

The structure of the rule book is kept: an attempt is a no-lift if ANY rule is broken.
Rule i looks at one measured feature x_i and is broken when x_i is below ("min") or above
("max") a threshold. Made differentiable so the thresholds can be fitted:

    v_i      = sigmoid(s_i * (thr_i - x_i) / soft_i)      chance that rule i is broken
    P(no)    = 1 - (1 - leak) * prod_i (1 - w_i * v_i)    any broken rule fails the lift

    thr_i    threshold, in the feature's units; starts at the rule book translation and is
             gently pulled back towards it (the rule book is the prior)
    soft_i   how gradual the threshold is (measurement noise near the line), > 0
    w_i      how reliable a measured break is (1 = always a red light), 0..1
    leak     no-lifts for reasons that none of the features see
    s_i      +1 for "min" rules, -1 for "max" rules

Features are first aligned per broadcast (plj/align.py) in train_eval.
A missing measurement cannot break a rule (v_i = 0), as in rules.py. The fit minimises
class-balanced log loss (L-BFGS); the result still reads as a rule book, now with a
threshold, a softness and a reliability per rule - see results/rules_learned.md.

The fit uses the exact gradient (_loss_grad), thresholds and softness measured in units of
each feature's spread, and four fixed starts. Before (29 Nov afternoon) the gradient was
estimated numerically and the fit stopped half-way along a flat valley at a point set by
rounding noise: changing the data by 1e-9 moved the held-out balanced accuracy by up to 0.03.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np

from .rules import RULES

# Extra checks that the rule book implies but rules.py does not use (proxies of the same faults)
EXTRA = {
    "squat": [
        {"name": "knee bend at the bottom", "feature": "knee_angle_bottom", "dir": "max", "thr": 95.0, "card": "red"},
        {"name": "thigh foreshortening", "feature": "thigh_ratio_bottom", "dir": "max", "thr": 0.85, "card": "red"},
        # the 3D body model (plj/depth3d.py, 9_sam3d_depth.bat all); squats without it cannot break these.
        # Rule book line in 3D: hip crease at the top of the knee = hip joint 0.07 thigh lengths below the knee
        # joint (thigh 4 degrees below parallel); with a typical 30 degree shin lean that is a 55 degree knee
        {"name": "depth (3D body model)", "feature": "depth_3d", "dir": "min", "thr": 0.07, "card": "red"},
        {"name": "knee bend at the bottom (3D)", "feature": "knee_angle_3d", "dir": "max", "thr": 55.0, "card": "red"},
    ],
    "bench": [
        {"name": "elbow bend at the bottom", "feature": "elbow_angle_bottom", "dir": "max", "thr": 110.0,
         "card": "red"},
    ],
    "deadlift": [
        {"name": "bar raised far enough", "feature": "amplitude", "dir": "min", "thr": 0.8, "card": "red"},
        {"name": "bar lowered after the hold", "feature": "lowered_frac", "dir": "min", "thr": 0.6,
         "card": "yellow"},
    ],
}
PRIOR = 0.1           # weight of the pull towards the rule book threshold (chosen on the dev competitions)


def rule_set(lift: str) -> list[dict]:
    return copy.deepcopy(RULES.get(lift, []) + EXTRA.get(lift, []))


def auto_rules(data: list[dict], lift: str, features: list[str], have: set[str]) -> list[dict]:
    """Data-driven candidate rules for features the rule book does not mention: the direction
    is where the no-lifts lie (median of no-lifts vs good lifts), the start threshold half-way."""
    out = []
    y = np.array([float(r["y"]) if "y" in r else float(r.get("decision") == "no") for r in data])
    for f in features:
        if f in have:
            continue
        x = np.array([float(r.get(f)) if r.get(f) is not None else np.nan for r in data], float)
        ok = np.isfinite(x)
        if ok.sum() < 30 or len(np.unique(x[ok])) < 10 or y[ok].sum() < 5:
            continue
        mn, mg = np.median(x[ok & (y == 1)]), np.median(x[ok & (y == 0)])
        if mn == mg:
            continue
        out.append({"name": f"data: {f}", "feature": f, "dir": "min" if mn < mg else "max",
                    "thr": float((mn + mg) / 2), "card": "red", "auto": True})
    return out


def _sig(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def _matrix(rows: list[dict], rules: list[dict]) -> np.ndarray:
    return np.array([[float(r.get(q["feature"], np.nan)) if r.get(q["feature"]) is not None else np.nan
                      for q in rules] for r in rows], float).reshape(len(rows), len(rules))


def _unpack(p: np.ndarray, k: int):
    thr = p[:k]
    soft = np.exp(p[k:2 * k])
    w = _sig(p[2 * k:3 * k])
    leak = _sig(p[3 * k])
    return thr, soft, w, leak


def _broken(X: np.ndarray, thr, soft, sign) -> np.ndarray:
    v = _sig(sign * (thr - X) / soft)
    return np.where(np.isfinite(X), v, 0.0)


def _prob(X, p, sign):
    k = X.shape[1]
    thr, soft, w, leak = _unpack(p, k)
    v = _broken(X, thr, soft, sign)
    keep = np.prod(1.0 - w * v, axis=1)
    return 1.0 - (1.0 - leak) * keep, w * v


def _loss_grad(p, X, y, cw, sign, thr0, scale, prior, l1):
    """Training loss of fit_lift and its exact gradient (the optimiser used to estimate the
    gradient numerically, which made the fit depend on rounding noise)."""
    n, k = X.shape
    thr, soft, w, leak = _unpack(p, k)
    ls, ls0 = p[k:2 * k], np.log(0.3 * scale)
    seen = np.isfinite(X)
    z = np.where(seen, sign * (thr - np.where(seen, X, 0.0)) / soft, 0.0)
    v = np.where(seen, _sig(z), 0.0)
    a = 1.0 - w * v                                            # chance that rule j lets the lift pass
    K = np.prod(a, axis=1)
    P = 1.0 - (1.0 - leak) * K
    Pc = np.clip(P, 1e-6, 1 - 1e-6)
    loss = (-np.sum(cw * (y * np.log(Pc) + (1 - y) * np.log(1 - Pc)))
            + prior * np.mean(((thr - thr0) / scale) ** 2) * 0.05
            + 0.01 * np.mean((ls - ls0) ** 2)
            + l1 * np.sum(w))
    gP = -cw * (y / Pc - (1 - y) / (1 - Pc)) * ((P > 1e-6) & (P < 1 - 1e-6))
    pre = np.cumprod(np.c_[np.ones(n), a[:, :-1]], axis=1)    # product over the other rules,
    suf = np.c_[np.cumprod(a[:, ::-1], axis=1)[:, ::-1][:, 1:], np.ones(n)]   # without dividing
    g_wv = gP[:, None] * (1.0 - leak) * pre * suf             # dLoss / d(w_j v_ij)
    gz = np.where(seen, g_wv * w * v * (1.0 - v), 0.0)
    g = np.empty_like(p)
    g[:k] = (gz * sign / soft).sum(0) + prior * 0.05 * 2 * (thr - thr0) / scale ** 2 / k
    g[k:2 * k] = (gz * -z).sum(0) + 0.01 * 2 * (ls - ls0) / k
    g[2 * k:3 * k] = ((g_wv * v).sum(0) + l1) * w * (1.0 - w)
    g[3 * k] = np.sum(gP * K) * leak * (1.0 - leak)
    return loss, g


def fit_lift(rows: list[dict], lift: str, prior: float = PRIOR, l1: float = 0.0,
             auto_features: list[str] | None = None, exact: bool = True) -> dict | None:
    """Fit the learned rules of one lift on training rows (features + 'y' or 'decision').
    prior: pull of the thresholds towards the rule book; l1: price of every reliable rule
    (drops rules that do not help); auto_features: also try data-driven rules on these.
    exact: exact gradients (default); False = the old numerically estimated ones."""
    from scipy.optimize import minimize

    rules = rule_set(lift)
    data = [r for r in rows if r.get("lift") == lift]
    if auto_features:
        rules += auto_rules(data, lift, auto_features, {q["feature"] for q in rules})
    if len(data) < 20:
        return None
    y = np.array([float(r["y"]) if "y" in r else float(r.get("decision") == "no") for r in data])
    if y.min() == y.max():
        return None
    X = _matrix(data, rules)
    usable = [i for i in range(len(rules)) if np.isfinite(X[:, i]).sum() >= 10]
    rules = [rules[i] for i in usable]
    X = X[:, usable]
    k = len(rules)
    sign = np.array([1.0 if q["dir"] == "min" else -1.0 for q in rules])
    scale = np.array([max(1e-3, np.nanpercentile(X[:, i], 75) - np.nanpercentile(X[:, i], 25)) / 1.35
                      for i in range(k)])
    thr0 = np.array([q["thr"] for q in rules], float)
    p0 = np.concatenate([thr0, np.log(0.3 * scale), np.full(k, 1.0), [np.log(0.1 / 0.9)]])
    wpos = 0.5 / max(1.0, y.sum())
    wneg = 0.5 / max(1.0, (1 - y).sum())
    cw = np.where(y == 1, wpos, wneg)

    def loss(p):
        P, _ = _prob(X, p, sign)
        P = np.clip(P, 1e-6, 1 - 1e-6)
        ll = -np.sum(cw * (y * np.log(P) + (1 - y) * np.log(1 - P)))
        pull = prior * np.mean(((p[:k] - thr0) / scale) ** 2) * 0.05
        sharp = 0.01 * np.mean((p[k:2 * k] - np.log(0.3 * scale)) ** 2)   # keep the softness sensible
        sparse = l1 * np.sum(_sig(p[2 * k:3 * k]))
        return ll + pull + sharp + sparse

    best = None
    jit = np.random.default_rng(k).normal(0.0, 0.5, (2, k))       # fixed extra starts (deadlift has a
    starts = [(1.0, 0.0), (-1.0, 0.0)] + ([(1.0, jit[0]), (-1.0, jit[1])] if exact else [])   # few optima)
    for w_init, u_init in starts:                    # rules start trusted, or start doubtful
        p_start = p0.copy()
        p_start[2 * k:3 * k] = w_init
        if exact:
            # thresholds and softness on the scale of each feature's spread (u, t), so all parameters
            # are of similar size: the fit then converges in a few hundred steps instead of stopping
            # half-way along a flat valley at a point that depends on rounding noise
            ls_ref = np.log(0.3 * scale)

            def fun(q):
                f, g = _loss_grad(np.concatenate([thr0 + scale * q[:k], ls_ref + q[k:2 * k], q[2 * k:]]),
                                  X, y, cw, sign, thr0, scale, prior, l1)
                return f, np.concatenate([g[:k] * scale, g[k:]])

            q0 = np.concatenate([np.zeros(k) + u_init, np.zeros(k), np.full(k, w_init), [np.log(0.1 / 0.9)]])
            res = minimize(fun, q0, jac=True, method="L-BFGS-B",
                           options={"maxiter": 20000, "ftol": 1e-13, "gtol": 1e-9})
            res.x = np.concatenate([thr0 + scale * res.x[:k], ls_ref + res.x[k:2 * k], res.x[2 * k:]])
        else:
            res = minimize(loss, p_start, method="L-BFGS-B")
        if best is None or res.fun < best.fun:
            best = res
    thr, soft, w, leak = _unpack(best.x, k)
    # the card each rule shows = the card the referees showed most on the training no-lifts where the
    # rule broke (at least 5), else the rule book's: under the 2024 rules a lift the lifter cannot
    # finish (lockout, downward movement ...) mostly gets yellow, not the red / blue of the rule book
    V = _broken(X, thr, soft, sign)
    ref_cards = np.array([str(r.get("card")) for r in data])
    out_rules = []
    for j, (q, t, s_, wi, t0) in enumerate(zip(rules, thr, soft, w, thr0)):
        hit = (y == 1) & (np.nan_to_num(V[:, j]) >= 0.5) & np.isin(ref_cards, ["red", "blue", "yellow"])
        card = q["card"]
        if hit.sum() >= 5:
            vals, counts = np.unique(ref_cards[hit], return_counts=True)
            card = str(vals[np.argmax(counts)])
        out_rules.append({**q, "card_rulebook": q["card"], "card": card, "thr_rulebook": float(t0), "thr": float(t),
                          "soft": float(s_), "reliability": float(wi)})
    return {"lift": lift, "rules": out_rules, "leak": float(leak), "n": len(data), "no_lifts": int(y.sum())}


def fit(rows: list[dict], **kw) -> dict:
    """kw: prior, l1, auto_features ({lift: [features]}) - see fit_lift."""
    auto = kw.pop("auto_features", None) or {}
    return {lift: m for lift in ("squat", "bench", "deadlift")
            if (m := fit_lift(rows, lift, auto_features=auto.get(lift), **kw)) is not None}


def predict(model: dict, rows: list[dict]) -> list[dict]:
    """[{'p_no', 'decision', 'card', 'broken': rule names}] for each row (its own lift)."""
    out = []
    for r in rows:
        m = model.get(r.get("lift"))
        if m is None or not r.get("found", True):
            out.append({"p_no": 0.0, "decision": "good", "card": "-", "top_card": "-", "broken": []})
            continue
        rules = m["rules"]
        X = _matrix([r], rules)
        sign = np.array([1.0 if q["dir"] == "min" else -1.0 for q in rules])
        thr = np.array([q["thr"] for q in rules])
        soft = np.array([q["soft"] for q in rules])
        w = np.array([q["reliability"] for q in rules])
        wv = (w * _broken(X, thr, soft, sign))[0]
        p = 1.0 - (1.0 - m["leak"]) * float(np.prod(1.0 - wv))
        top = int(np.argmax(wv)) if len(wv) else 0
        no = p >= 0.5
        out.append({"p_no": p, "decision": "no" if no else "good",
                    "card": rules[top]["card"] if no and len(rules) else "-",
                    "top_card": rules[top]["card"] if len(rules) else "-",     # card of the rule closest to breaking
                    "broken": [q["name"] for q, x in zip(rules, wv) if x >= 0.5]})
    return out


def describe(model: dict) -> str:
    """The learned rule book as Markdown tables."""
    lines = ["# Learned rule book", "",
             "Fitted on all competitions. A lift fails if any rule is broken. *reliability* = how often a "
             "measured break goes with red lights; *softness* = how gradual the threshold is.", ""]
    for lift, m in model.items():
        lines += [f"## {lift} ({m['n']} attempts, {m['no_lifts']} no-lifts; unexplained no-lifts "
                  f"{m['leak']:.2f})", "",
                  "| Rule | Feature | Fails if | Rule book | Learned | Softness | Reliability | Card (rule book -> shown) |",
                  "|---|---|---|---|---|---|---|---|"]
        for q in m["rules"]:
            op = "<" if q["dir"] == "min" else ">"
            cb = q.get("card_rulebook", q["card"])
            lines.append(f"| {q['name']} | `{q['feature']}` | {op} thr | {q['thr_rulebook']:.3g} | {q['thr']:.3g} "
                         f"| {q['soft']:.2g} | {q['reliability']:.2f} | {cb}" + (f" -> {q['card']}" if cb != q["card"] else "") + " |")
        lines.append("")
    return "\n".join(lines)


def save(model: dict, path: str | Path) -> None:
    Path(path).write_text(json.dumps(model, indent=2), encoding="utf-8")
