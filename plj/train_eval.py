"""Step 3: train the judges and evaluate them on the held-out competition.

    python -m plj.train_eval

Judges compared, per lift:
    always-good     majority baseline (every attempt is a good lift)
    rules-default   the IPF rules with thresholds from the rule book
    rules-tuned     the same rules, thresholds tuned on the training competitions
    rules-learned   the rule book made differentiable (plj/rulebook.py): thresholds, softness and
                    reliability of every rule learned by gradient descent, any broken rule = no-lift
    gbm             gradient-boosted trees on the measured features
    cnn-pose        1D CNN on the joint trajectories of the lift
    transformer     skeleton transformer over the pose frames of the lift + the measured
                    features (plj/transformer.py); "transformer-motion" sees the frames only
    transformer-hybrid   CNN-transformer hybrid: the skeleton tokens + one image token per
                    frame (ResNet-18 features of the lifter crop, plj/appearance.py) + features
    transformer-image    the image tokens only (CNN + temporal transformer, no skeleton)
    ensemble        mean P(no lift) of rules-learned and transformer
    panel-3         referee panel: rules-learned, cnn-pose and transformer-motion (the best judge of
                    each of the three best model families) each give a white or red light (with a
                    card), the majority decides - as the three referees at a meet
    panel-5         the same, but on a 2-1 split gbm and transformer are called in and the majority
                    of the five decides
    panel-3-first   the first trio tried: rules-learned, gbm and transformer
    panel-copies    three copies of the tuned transformer (its seed networks tf-copy1..3) as the referees
    panel-top3      the three best settings of the search (tf-top1..3, one network each) as the referees
    rules-learned-2d, panel-3-2d   squats, when the 3D depth is used (plj/depth3d.py): the learned rule book
                    without its two 3D rules, and panel-3 with that rule book - what the 3D body model adds

Test set = every attempt of `test_competition` (configs/streams.yaml), so the
judges are tested on a venue and camera set-up they have never seen. When that
competition has not been processed yet, leave-one-stream-out cross-validation is
used instead. Results go to plj_shared/results/.
"""

from __future__ import annotations

import json
import warnings
import time

import numpy as np

from . import rules as R
from . import align as AL
from . import depth3d as D3
from . import rulebook as RB
from .kinematics import LIFTS
from .paths import SHARED_DIR, Logger, load_streams

RESULTS = SHARED_DIR / "results"
CARDS = ["good", "red", "blue", "yellow"]
RULE_COLS = {l: [r["feature"] for r in RB.rule_set(l)] for l in ("squat", "bench", "deadlift")}
# learned rule book settings, chosen on the dev competitions (IPF 2024 <-> Junior 2025, 2,524 attempts,
# 29 Nov evening, 48 settings, after the optimiser fix in rulebook.py) by mean balanced accuracy over
# the lifts: strong pull to the rule book thresholds, small price per reliable rule, no data-driven
# extra rules, features aligned per broadcast
RULES_LEARNED = {"prior": 3.0, "l1": 0.01, "auto": False, "align": True}


# ----------------------------------------------------------------------------- data

def load_data():
    import pandas as pd

    df = pd.read_csv(SHARED_DIR / "attempts.csv")
    if "lift" not in df.columns:
        df["lift"] = np.nan
    for col in ("lift_session_order", "lift_block", "lift_chapter"):
        if col in df.columns:
            df["lift"] = df["lift"].fillna(df[col])
    df["y"] = (df["decision"] == "no").astype(int)
    df["y_card"] = np.where(df["decision"] == "good", "good", df["card"].fillna("?"))
    try:                                   # squat depth from the 3D body model (plj/depth3d.py), if measured
        df, msg = D3.merge(df, D3.load(SHARED_DIR), full_run=D3.complete(SHARED_DIR))
    except Exception as e:
        msg = f"3D squat depth not loaded: {e}"
    df.attrs["depth3d"] = msg
    seq_path = SHARED_DIR / "sequences.npz"
    seqs = {}
    if seq_path.exists():
        z = np.load(seq_path)
        seqs = {i: x for i, x in zip(z["ids"], z["X"])}
    return df, seqs


def load_images(window: str = "lift") -> dict:
    """{attempt id: (T, 2, 512) float16 CNN features of the lifter crops, plain and mirrored}."""
    from .appearance import load_all

    return {a: np.stack([f, g], axis=1) for a, (f, g) in load_all(window).items()}


def load_sequences(window: str = "lift") -> dict:
    """Pose sequences of the located lift ("lift", 64 steps) or of the 12 s before the decision
    lights ("decision", 100 steps at 8 per second); {} if not available."""
    p = SHARED_DIR / "sequences.npz"
    if not p.exists():
        return {}
    z = np.load(p)
    if window == "lift":
        return {i: x for i, x in zip(z["ids"], z["X"])}
    if "X_dec" not in z:
        return {}
    return {i: x for i, x in zip(z["ids_dec"], z["X_dec"])}


FEATURES = {
    "squat": ["depth_margin", "depth_margin_l", "depth_margin_r", "knee_angle_bottom", "thigh_ratio_bottom", "knee_angle_end",
              "hip_angle_end", "torso_tilt_bottom", "descent_s", "ascent_s", "ascent_redip",
              "min_ascent_speed", "amplitude", "bottom_conf", "shoulder_ratio", "lifter_height_frac"]
             + D3.COLS,            # 3D body model (9_sam3d_depth.bat all); absent columns are skipped
    "bench": ["elbow_margin", "elbow_margin_l", "elbow_margin_r", "elbow_angle_bottom", "view_tilt", "pause_s",
              "press_redip", "elbow_angle_end",
              "wrist_asym_end", "hip_rise", "descent_s", "press_s", "amplitude", "bottom_conf",
              "shoulder_ratio", "lifter_height_frac"],
    "deadlift": ["knee_angle_top", "hip_angle_top", "torso_tilt_top", "pull_redip", "hitch_deg", "top_hold_s",
                 "lower_speed", "lowered_frac", "pull_seen", "pull_s", "amplitude", "top_conf", "shoulder_ratio",
                 "lifter_height_frac"],
}


def official_test(df) -> str | None:
    test_comp = load_streams().get("test_competition")
    return test_comp if test_comp and (df["competition"] == test_comp).sum() >= 10 else None


def splits(df, log):
    """Leave one competition out: train on the others, test on it. The official test
    competition (configs/streams.yaml) comes first; pooling all folds tests every attempt once."""
    test_comp = official_test(df)
    comps = sorted(df["competition"].unique())
    if test_comp and len(comps) >= 2:
        order = [test_comp] + [c for c in comps if c != test_comp]
        log(f"leave-one-competition-out over {len(comps)} competitions (official test: {test_comp})")
        return [(f"test: {c}", df.index[df["competition"] != c], df.index[df["competition"] == c]) for c in order]
    streams = sorted(df["stream_id"].unique())
    if len(streams) >= 2:
        log(f"test competition not available yet - leave-one-stream-out over {len(streams)} streams")
        return [(f"leave out {s}", df.index[df["stream_id"] != s], df.index[df["stream_id"] == s]) for s in streams]
    from sklearn.model_selection import StratifiedKFold

    log("only one stream processed - 5-fold cross-validation inside it (optimistic: same venue)")
    strat = df["lift"].astype(str) + "_" + df["y"].astype(str)
    skf = StratifiedKFold(5, shuffle=True, random_state=0)
    return [(f"fold {k + 1}", df.index[tr], df.index[te]) for k, (tr, te) in enumerate(skf.split(df, strat))]


# ----------------------------------------------------------------------------- metrics

def binary_metrics(y, pred, score=None) -> dict:
    y, pred = np.asarray(y).astype(bool), np.asarray(pred).astype(bool)
    tp, fp = int((pred & y).sum()), int((pred & ~y).sum())
    fn, tn = int((~pred & y).sum()), int((~pred & ~y).sum())
    prec = tp / (tp + fp) if tp + fp else float("nan")
    rec = tp / (tp + fn) if tp + fn else float("nan")
    out = {"n": len(y), "n_no_lift": int(y.sum()), "accuracy": (tp + tn) / max(1, len(y)),
           "balanced_accuracy": R.balanced_accuracy(y, pred), "precision_no": prec, "recall_no": rec,
           "f1_no": 2 * prec * rec / (prec + rec) if prec == prec and rec == rec and prec + rec else float("nan"),
           "tp": tp, "fp": fp, "fn": fn, "tn": tn}
    if score is not None and 0 < y.sum() < len(y):
        from sklearn.metrics import roc_auc_score

        out["roc_auc"] = float(roc_auc_score(y, score))
    return out


# ----------------------------------------------------------------------------- models

def fit_gbm(Xtr, ytr, multiclass=False):
    from sklearn.ensemble import HistGradientBoostingClassifier

    m = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200, min_samples_leaf=8,
                                       l2_regularization=1.0, class_weight="balanced", random_state=0)
    m.fit(Xtr, ytr)
    return m


def cnn_scores(Xtr, ytr, Xte, seeds=5, epochs=150, log=None):
    """Probability of no-lift from a small 1D CNN (ensemble of seeds)."""
    import torch
    from torch import nn

    if len(set(ytr.tolist())) < 2:
        return np.full(len(Xte), float(ytr.mean()))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    C = Xtr.shape[1]
    # left/right swap for mirror augmentation: joints come in (left, right) pairs of x,y channels
    perm = []
    for j in range(0, 24, 4):
        perm += [j + 2, j + 3, j, j + 1]
    perm += list(range(24, C))

    def net():
        w = 32
        return nn.Sequential(
            nn.Conv1d(C, w, 5, padding=2), nn.BatchNorm1d(w), nn.ReLU(), nn.Dropout(0.3),
            nn.Conv1d(w, w, 5, padding=4, dilation=2), nn.BatchNorm1d(w), nn.ReLU(), nn.Dropout(0.3),
            nn.Conv1d(w, w, 5, padding=8, dilation=4), nn.BatchNorm1d(w), nn.ReLU(),
            nn.AdaptiveMaxPool1d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(w, 2))

    xt = torch.tensor(Xtr, dtype=torch.float32)
    yt = torch.tensor(ytr, dtype=torch.long)
    xe = torch.tensor(Xte, dtype=torch.float32).to(dev)
    pos = max(1, int(ytr.sum()))
    neg = max(1, len(ytr) - pos)
    weight = torch.tensor([len(ytr) / (2 * neg), len(ytr) / (2 * pos)], dtype=torch.float32).to(dev)
    probs = []
    for seed in range(seeds):
        torch.manual_seed(seed)
        model = net().to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
        lossf = nn.CrossEntropyLoss(weight=weight)
        n = len(xt)
        for ep in range(epochs):
            model.train()
            idx = torch.randperm(n)
            for b in range(0, n, 32):
                i = idx[b:b + 32]
                xb, yb = xt[i].clone(), yt[i]
                flip = torch.rand(len(i)) < 0.5
                if flip.any():
                    xf = xb[flip][:, perm]
                    xf[:, 0:24:2] *= -1          # mirror x coordinates
                    xb[flip] = xf
                xb = xb + 0.02 * torch.randn_like(xb)
                xb, yb = xb.to(dev), yb.to(dev)
                opt.zero_grad()
                loss = lossf(model(xb), yb)
                loss.backward()
                opt.step()
        model.eval()
        with torch.no_grad():
            probs.append(torch.softmax(model(xe), 1)[:, 1].cpu().numpy())
    return np.mean(probs, axis=0)


TRANSFORMERS = (  # name, measured features, image tokens, skeleton tokens
    ("transformer", True, False, True),
    ("transformer-motion", False, False, True),
    ("transformer-hybrid", True, True, True),
    ("transformer-image", False, True, False),
)
SEEDS = 3

# Referee panels, as at a meet: three judges give a white or red light each, majority decides;
# with a jury, two more judges are called in when the three split 2-1 (majority of five).
# Chosen on the development competitions (IPF 2024 + Junior 2025) on 29 Nov, before tonight's run:
# the panel = the best judge of each of the three best model families (rules, CNN, transformer) -
# they make different mistakes. The first trio tried (rules, boosting, transformer) is kept for
# comparison: the rules and boosting read the same measured numbers and outvote the transformer.
PANELS = {  # name: (judges, jury)
    "panel-3": (("rules-learned", "cnn-pose", "transformer-motion"), ()),
    "panel-5": (("rules-learned", "cnn-pose", "transformer-motion"), ("gbm", "transformer")),
    "panel-3-first": (("rules-learned", "gbm", "transformer"), ()),
    # three copies of the best model as the three referees (Manos, 29 Nov): the seed networks of the
    # tuned transformer, and the three best settings of the search (one network each)
    "panel-copies": (("tf-copy1", "tf-copy2", "tf-copy3"), ()),
    "panel-top3": (("tf-top1", "tf-top2", "tf-top3"), ()),
    # panel-3 with the rule book without the 3D body model's squat rules (squats, when the 3D depth is used):
    # what the 3D depth adds to the final judge, in the same run
    "panel-3-2d": (("rules-learned-2d", "cnn-pose", "transformer-motion"), ()),
}
PANEL, JURY = PANELS["panel-5"]
# whose card the panel shows when the red lights disagree on it: the networks trained on the referees' cards first
CARD_TRUST = ("transformer-motion", "transformer", "transformer-hybrid", "tf-copy1", "tf-copy2", "tf-copy3",
              "tf-top1", "tf-top2", "tf-top3", "gbm", "rules-learned", "transformer-image")


def panel_votes(ids, votes: dict, cards: dict, judges=PANEL, jury=(), fallback: dict | None = None,
                card_pref: tuple | None = None) -> list[dict]:
    """votes: {judge: {attempt id: red light?}}, cards: {judge: {attempt id: card}}.
    Per attempt: no (decision), red (red lights of the first judges), jury (called in?),
    frac (share of red lights among the judges who voted) and card - the most common card of
    the red lights (ties: the judge earliest in card_pref, else in the list). When no red light came with a card
    (e.g. only the CNN and a transformer without card output said no), the card is
    fallback[attempt id] (the rule book's most suspicious rule), else None.
    With a jury the result equals a plain majority of all five judges, since the jury can only
    tip a 2-1 split."""
    fallback = fallback or {}
    out = []
    for a in ids:
        lights = [bool(votes[j].get(a, False)) for j in judges]
        red = sum(lights)
        called = bool(jury) and 0 < red < len(judges)
        voters = list(judges) + (list(jury) if called else [])
        if called:
            lights += [bool(votes[j].get(a, False)) for j in jury]
        no = 2 * sum(lights) > len(lights)
        cs = [(j, cards.get(j, {}).get(a)) for j, x in zip(voters, lights) if x]
        cs = [(j, c) for j, c in cs if c in ("red", "blue", "yellow")]
        if no and cs:
            n_c = {c: sum(cc == c for _, cc in cs) for _, c in cs}
            rank = {j: i for i, j in enumerate(card_pref or ())}
            card = min(cs, key=lambda jc: (-n_c[jc[1]], rank.get(jc[0], len(rank)), voters.index(jc[0])))[1]
        else:
            card = fallback.get(a) if no else None
        out.append({"no": no, "red": red, "jury": called, "frac": sum(lights) / len(lights),
                    "card": card if card in ("red", "blue", "yellow") else None})
    return out


def best_transformer() -> tuple[dict | None, bool, str]:
    """The setting chosen by plj.tune (results/transformer_best.json): (cfg, align_feat, window)."""
    p = RESULTS / "transformer_best.json"
    if not p.exists():
        return None, False, "lift"
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
        return d.get("cfg"), bool(d.get("align_feat", False)), d.get("window", "lift")
    except Exception:
        return None, False, "lift"


COPY_VARIANT = {"pose": "transformer-motion", "pose+feat": "transformer", "pose+img": "transformer-hybrid",
                "pose+feat+img": "transformer-hybrid", "img": "transformer-image"}


def best_inputs() -> str:
    """Input combination of the tuned winner (results/transformer_best.json); 'pose+feat' if none."""
    try:
        return json.loads((RESULTS / "transformer_best.json").read_text(encoding="utf-8")).get("inputs") or "pose+feat"
    except Exception:
        return "pose+feat"


def top_settings(n: int = 3) -> list[dict]:
    """The n best transformer settings of the search (results/tuning.csv) without image inputs (those
    need the large image arrays and scored low): refined trials first (3 seeds), then the rest of
    the search, by dev AUC. Each: the full setting incl. inputs, window and align_feat."""
    from . import tune

    rows = tune.read_trials(RESULTS / "tuning.csv")
    out, seen = [], set()
    for phase in ("refine", "search"):
        ranked = sorted([r for r in rows if r.get("phase") == phase and r.get("auc") == r.get("auc")],
                        key=lambda r: -r["auc"])
        for r in ranked:
            if int(r["trial"]) in seen or "img" in str(r.get("inputs", "")):
                continue
            seen.add(int(r["trial"]))
            out.append({**tune._cfg_of(r), "trial": int(r["trial"]), "dev_auc": float(r["auc"])})
    return out[:n]


def _one_setting(c, tr, te, tr_aligned, te_aligned, seqs_lift, feat_cols, log, TF, cache, seed0=300) -> dict:
    """One network of setting c (one seed) for one split: {attempt id: (P(no lift), card)}."""
    inputs, window = c.get("inputs", "pose+feat"), c.get("window", "lift")
    use_feat, use_pose = "feat" in inputs, inputs != "img"
    seqs = seqs_lift
    if window == "decision":
        if "decision" not in cache:
            cache["decision"] = load_sequences("decision")
        seqs = cache["decision"] or seqs_lift
    if use_feat and c.get("align_feat") and tr_aligned is not None:
        tr, te = tr_aligned, te_aligned
    trm = tr[tr["attempt_id"].isin(list(seqs)) & tr["lift"].isin(LIFTS)]
    tem = te[te["attempt_id"].isin(list(seqs)) & te["lift"].isin(LIFTS)]
    if len(trm) < 40 or trm["y"].nunique() < 2 or not len(tem):
        return {}
    t0 = time.time()
    sc, pc = TF.scores(np.stack([seqs[a] for a in trm["attempt_id"]]), trm["lift"].values, trm["y"].values,
                       np.stack([seqs[a] for a in tem["attempt_id"]]), tem["lift"].values,
                       trm[feat_cols].astype(float).values if use_feat else None,
                       tem[feat_cols].astype(float).values if use_feat else None,
                       seeds=1, epochs=None, use_pose=use_pose, cfg={k: v for k, v in c.items() if k in TF.DEFAULT_CFG},
                       card_tr=trm["y_card"].values, return_cards=True, seed0=seed0)
    names = list(TF.CARD_IDS)
    cards = [names[1 + int(np.argmax(q[1:]))] for q in pc] if pc is not None else ["-"] * len(sc)
    log(f"   setting of trial {c.get('trial')} ({inputs}, {window}): trained on {len(trm)} lifts in {time.time() - t0:.0f} s")
    return {a: (float(p), cc) for a, p, cc in zip(tem["attempt_id"], sc, cards)}


def transformer_split(tr, te, seqs, feat_cols, log, imgs=None, tr_aligned=None, te_aligned=None) -> dict[str, dict]:
    """Transformer predictions for the test attempts of one split: {model name: {attempt id: P(no lift)}}.
    With a tuned setting that aligns the measured features per broadcast, tr_aligned / te_aligned
    (same rows, aligned features) feed the feature input. Also the judges of the two 'copies'
    panels: tf-copy1..3 = the seed networks of the tuned model (each one referee), tf-top1..3 = the
    three best settings of the search, one network each."""
    try:
        import torch  # noqa: F401
    except Exception:
        log("transformer skipped: PyTorch is not installed")
        return {}
    from . import transformer as TF

    imgs = imgs or {}
    seqs0, tr0, te0, cache = seqs, tr, te, {}
    cfg, align_feat, window = best_transformer()
    copy_of = COPY_VARIANT.get(best_inputs(), "transformer")
    if window == "decision":                  # the tuned setting judges the 12 s before the lights
        seqs_d = load_sequences("decision")
        cache["decision"] = seqs_d
        if seqs_d:
            seqs, imgs = seqs_d, (load_images("decision") if imgs else {})
    if align_feat and tr_aligned is not None:
        tr, te = tr_aligned, te_aligned
    out = {}
    for model_name, use_feat, use_img, use_pose in TRANSFORMERS:
        have = set(seqs) & set(imgs) if use_img else set(seqs)
        if use_img and not imgs:
            continue
        trm = tr[tr["attempt_id"].isin(list(have)) & tr["lift"].isin(LIFTS)]
        tem = te[te["attempt_id"].isin(list(have)) & te["lift"].isin(LIFTS)]
        if len(trm) < 40 or trm["y"].nunique() < 2 or not len(tem):
            continue
        Xtr = np.stack([seqs[a] for a in trm["attempt_id"]])
        Xte = np.stack([seqs[a] for a in tem["attempt_id"]])
        Ftr, Fte = trm[feat_cols].astype(float).values, tem[feat_cols].astype(float).values
        Itr = np.stack([imgs[a] for a in trm["attempt_id"]]) if use_img else None
        Ite = np.stack([imgs[a] for a in tem["attempt_id"]]) if use_img else None
        t0 = time.time()
        sd = {}
        sc, pc = TF.scores(Xtr, trm["lift"].values, trm["y"].values, Xte, tem["lift"].values,
                           Ftr if use_feat else None, Fte if use_feat else None, seeds=SEEDS, epochs=None,
                           I_tr=Itr, I_te=Ite, use_pose=use_pose, cfg=cfg, card_tr=trm["y_card"].values,
                           return_cards=True, out_seeds=sd)
        names = list(TF.CARD_IDS)
        cards = ([names[1 + int(np.argmax(q[1:]))] for q in pc] if pc is not None else ["-"] * len(sc))
        out[model_name] = {a: (float(p), c) for a, p, c in zip(tem["attempt_id"], sc, cards)}
        if model_name == copy_of and "p" in sd:                  # each seed's network = one referee
            for s, ps in enumerate(sd["p"], 1):
                out[f"tf-copy{s}"] = {a: (float(p), c) for a, p, c in zip(tem["attempt_id"], ps, cards)}
        log(f"   {model_name}: trained on {len(trm)} lifts in {time.time() - t0:.0f} s")
    try:                                                         # the three best settings of the search
        tops = top_settings(3)
    except Exception as e:
        log(f"   best settings of the search not read: {e}")
        tops = []
    for k, c in enumerate(tops, 1):
        try:
            out[f"tf-top{k}"] = _one_setting(c, tr0, te0, tr_aligned, te_aligned, seqs0, feat_cols, log, TF, cache)
        except Exception as e:
            log(f"   tf-top{k} (trial {c.get('trial')}) failed: {e}")
    return out


# ----------------------------------------------------------------------------- main

def rule_book_args(df) -> dict:
    auto = {l: [c for c in FEATURES[l] if c in df.columns] for l in LIFTS} if RULES_LEARNED["auto"] else None
    return {"prior": RULES_LEARNED["prior"], "l1": RULES_LEARNED["l1"], "auto_features": auto}


def evaluate(df, seqs, log, imgs=None) -> dict:
    results = {"generated": time.strftime("%Y-%m-%d %H:%M"), "coverage": {}, "splits": {}}
    found = df["found"].fillna(False).astype(bool) if "found" in df else np.ones(len(df), bool)
    results["coverage"] = {
        "attempts": int(len(df)), "lift_found": int(found.sum()),
        "per_lift": {l: {"attempts": int((df["lift"] == l).sum()),
                         "no_lift": int(((df["lift"] == l) & (df["y"] == 1)).sum()),
                         "lift_found": int(((df["lift"] == l) & found).sum())} for l in LIFTS},
    }
    preds = []
    tuned_all = {}
    feat_cols = [c for c in dict.fromkeys(sum(FEATURES.values(), [])) if c in df.columns]
    for name, tr_idx, te_idx in splits(df, log):
        tr, te = df.loc[tr_idx], df.loc[te_idx]
        split_res = {}
        dff = AL.align(df, FEATURES, df.index.isin(tr_idx))      # broadcast-aligned features (if tuned so)
        tf_scores = transformer_split(tr[found.loc[tr_idx]], te, seqs, feat_cols, log, imgs,
                                      dff.loc[tr_idx][found.loc[tr_idx]], dff.loc[te_idx])
        tuned = R.tune(tr[found.loc[tr_idx]].to_dict("records"))
        tuned_all[name] = tuned
        try:                                   # learned rule book (settings: RULES_LEARNED)
            dfa = AL.align(df, RULE_COLS, df.index.isin(tr_idx)) if RULES_LEARNED["align"] else df
            tra = dfa.loc[tr_idx]
            learned = RB.fit(tra[found.loc[tr_idx]].to_dict("records"), **rule_book_args(df))
        except Exception as e:
            log(f"   rules-learned failed: {e}")
            learned, dfa = None, df
        learned2d = None
        if learned and any(c in df.columns for c in D3.COLS):   # the squat rules without the 3D body model's
            try:
                args = rule_book_args(df)
                auto = [c for c in (args["auto_features"] or {}).get("squat", []) if c not in D3.COLS] or None
                rows2d = tra[found.loc[tr_idx]].drop(columns=[c for c in D3.COLS if c in tra.columns])
                m2 = RB.fit_lift(rows2d.to_dict("records"), "squat", prior=args["prior"], l1=args["l1"],
                                 auto_features=auto)
                learned2d = {"squat": m2} if m2 else None
            except Exception as e:
                log(f"   rules-learned-2d failed: {e}")
        for lift in LIFTS:
            trl = tr[(tr["lift"] == lift) & found.loc[tr.index]]
            tel = te[(te["lift"] == lift)]
            if len(tel) == 0:
                continue
            tel_f = tel[found.loc[tel.index]]
            y = tel["y"].values
            res = {"always-good": binary_metrics(y, np.zeros(len(y)))}
            lv, lc = {}, {}                    # each judge's light (red?) and card, for the panel
            # rules: attempts where the lift was not found are called good (no evidence of a fault)
            for rname, rset in (("rules-default", R.RULES), ("rules-tuned", tuned)):
                pr = np.array([R.judge(r, rset)["decision"] == "no" if r.get("found") else False
                               for r in tel.to_dict("records")])
                res[rname] = binary_metrics(y, pr)
                for aid, p, r in zip(tel["attempt_id"], pr, tel.to_dict("records")):
                    j = R.judge(r, rset) if r.get("found") else {"card": "-"}
                    preds.append({"split": name, "attempt_id": aid, "model": rname, "pred_no": bool(p),
                                  "pred_card": j["card"] if p else "good"})
            if learned and lift in learned:
                lp = RB.predict(learned, dfa.loc[tel.index].to_dict("records"))
                sc = np.array([q["p_no"] for q in lp])
                res["rules-learned"] = binary_metrics(y, sc >= 0.5, sc)
                lv["rules-learned"] = {aid: q["decision"] == "no" for aid, q in zip(tel["attempt_id"], lp)}
                lc["rules-learned"] = {aid: q["card"] for aid, q in zip(tel["attempt_id"], lp)}
                lc["_fallback"] = {aid: q.get("top_card") for aid, q in zip(tel["attempt_id"], lp)}
                for aid, q in zip(tel["attempt_id"], lp):
                    preds.append({"split": name, "attempt_id": aid, "model": "rules-learned",
                                  "pred_no": q["decision"] == "no", "score": float(q["p_no"]),
                                  "pred_card": q["card"] if q["decision"] == "no" else "good"})
            if learned2d and lift in learned2d:
                lp2 = RB.predict(learned2d, dfa.loc[tel.index].to_dict("records"))
                sc2 = np.array([q["p_no"] for q in lp2])
                res["rules-learned-2d"] = binary_metrics(y, sc2 >= 0.5, sc2)
                lv["rules-learned-2d"] = {aid: q["decision"] == "no" for aid, q in zip(tel["attempt_id"], lp2)}
                lc["rules-learned-2d"] = {aid: q["card"] for aid, q in zip(tel["attempt_id"], lp2)}
                lc["_fallback2d"] = {aid: q.get("top_card") for aid, q in zip(tel["attempt_id"], lp2)}
                for aid, q in zip(tel["attempt_id"], lp2):
                    preds.append({"split": name, "attempt_id": aid, "model": "rules-learned-2d",
                                  "pred_no": q["decision"] == "no", "score": float(q["p_no"]),
                                  "pred_card": q["card"] if q["decision"] == "no" else "good"})
            cols = [c for c in FEATURES[lift] if c in df.columns]
            if len(trl) >= 15 and trl["y"].nunique() == 2 and len(tel_f):
                Xtr, Xte = trl[cols].astype(float).values, tel_f[cols].astype(float).values
                gbm = fit_gbm(Xtr, trl["y"].values)
                score = np.zeros(len(tel))
                score_f = gbm.predict_proba(Xte)[:, 1]
                pos = {aid: s for aid, s in zip(tel_f["attempt_id"], score_f)}
                score = np.array([pos.get(a, 0.0) for a in tel["attempt_id"]])
                res["gbm"] = binary_metrics(y, score >= 0.5, score)
                # card (good / red / blue / yellow) with the same features
                ytr_card = trl["y_card"].where(trl["y_card"].isin(CARDS), "red")
                if ytr_card.nunique() >= 2:
                    gc = fit_gbm(Xtr, ytr_card.values, multiclass=True)
                    pc = dict(zip(tel_f["attempt_id"], gc.predict(Xte)))
                else:
                    pc = {}
                lv["gbm"] = {aid: bool(s >= 0.5) for aid, s in zip(tel["attempt_id"], score)}
                lc["gbm"] = dict(pc)
                for aid, s in zip(tel["attempt_id"], score):
                    preds.append({"split": name, "attempt_id": aid, "model": "gbm", "pred_no": bool(s >= 0.5),
                                  "score": float(s), "pred_card": pc.get(aid, "good")})
                try:
                    from sklearn.inspection import permutation_importance

                    imp = permutation_importance(gbm, Xte, tel_f["y"].values, scoring="balanced_accuracy",
                                                 n_repeats=10, random_state=0)
                    res["gbm_importance"] = dict(sorted(zip(cols, imp.importances_mean.round(4).tolist()),
                                                        key=lambda kv: -kv[1]))
                except Exception:
                    pass
            # CNN on sequences
            str_ids = [a for a in trl["attempt_id"] if a in seqs]
            ste_ids = [a for a in tel["attempt_id"] if a in seqs]
            if len(str_ids) >= 20 and len(ste_ids):
                Xs = np.stack([seqs[a] for a in str_ids])
                ys = trl.set_index("attempt_id").loc[str_ids, "y"].values
                sc = cnn_scores(Xs, ys, np.stack([seqs[a] for a in ste_ids]), log=log)
                m = dict(zip(ste_ids, sc))
                score = np.array([m.get(a, 0.0) for a in tel["attempt_id"]])
                res["cnn-pose"] = binary_metrics(y, score >= 0.5, score)
                lv["cnn-pose"] = {aid: bool(s >= 0.5) for aid, s in zip(tel["attempt_id"], score)}
                for aid, s in zip(tel["attempt_id"], score):
                    preds.append({"split": name, "attempt_id": aid, "model": "cnn-pose", "pred_no": bool(s >= 0.5),
                                  "score": float(s)})
            for model_name, sc in tf_scores.items():
                if not any(a in sc for a in tel["attempt_id"]):
                    continue
                score = np.array([sc.get(a, (0.0, "-"))[0] for a in tel["attempt_id"]])
                res[model_name] = binary_metrics(y, score >= 0.5, score)
                lv[model_name] = {aid: bool(s_ >= 0.5) for aid, s_ in zip(tel["attempt_id"], score)}
                lc[model_name] = {aid: sc.get(aid, (0.0, "-"))[1] for aid in tel["attempt_id"]}
                for aid, s_ in zip(tel["attempt_id"], score):
                    card = sc.get(aid, (0.0, "-"))[1]
                    preds.append({"split": name, "attempt_id": aid, "model": model_name, "pred_no": bool(s_ >= 0.5),
                                  "score": float(s_), "pred_card": (card if s_ >= 0.5 else "good") if card != "-" else None})
            # ensemble (fixed in advance): mean of the learned rule book and the skeleton transformer -
            # the rules catch failed lifts, the transformer sees the whole movement
            if learned and lift in learned and "transformer" in tf_scores:
                tsc = tf_scores["transformer"]
                if any(a in tsc for a in tel["attempt_id"]):
                    rsc = dict(zip(tel["attempt_id"], [q["p_no"] for q in lp]))
                    score = np.array([(rsc[a] + tsc.get(a, (rsc[a], "-"))[0]) / 2 for a in tel["attempt_id"]])
                    res["ensemble"] = binary_metrics(y, score >= 0.5, score)
                    for aid, s_ in zip(tel["attempt_id"], score):
                        preds.append({"split": name, "attempt_id": aid, "model": "ensemble",
                                      "pred_no": bool(s_ >= 0.5), "score": float(s_)})
            # referee panels (PANELS): majority of 3, and with the jury on 2-1 splits
            ids = list(tel["attempt_id"])
            for pname, (judges, jury) in PANELS.items():
                if not all(j in lv for j in tuple(judges) + tuple(jury)):
                    continue
                fb = lc.get("_fallback2d" if pname.endswith("-2d") else "_fallback")
                pv = panel_votes(ids, lv, lc, judges, jury, fallback=fb, card_pref=CARD_TRUST)
                res[pname] = binary_metrics(y, [q["no"] for q in pv], [q["frac"] for q in pv])
                for aid, q in zip(ids, pv):
                    preds.append({"split": name, "attempt_id": aid, "model": pname, "pred_no": bool(q["no"]),
                                  "score": float(q["frac"]), "pred_card": (q["card"] or "-") if q["no"] else "good",
                                  "n_red": int(q["red"]), "jury": bool(q["jury"])})
            split_res[lift] = res
            log(f"[{name}] {lift}: n={len(tel)} no-lift={int(y.sum())}  " + "  ".join(
                f"{k}: BA={v['balanced_accuracy']:.2f}" for k, v in res.items() if isinstance(v, dict) and "balanced_accuracy" in v))
        results["splits"][name] = split_res
    results["tuned_rules"] = tuned_all
    return results, preds


def _table(pdf, df, models) -> list[str]:
    lines = ["| Lift | Judge | n | no-lifts | Accuracy | Balanced acc. | Precision (no-lift) | Recall (no-lift) | F1 |",
             "|---|---|---|---|---|---|---|---|---|"]
    f = lambda v: "–" if v != v else f"{v:.2f}"
    for lift in LIFTS:
        sub = pdf[pdf["lift"] == lift]
        ids = sub["attempt_id"].unique()
        base = df[(df["lift"] == lift) & df["attempt_id"].isin(ids)]
        if len(base):
            m = binary_metrics(base["y"].values, np.zeros(len(base)))
            lines.append(f"| {lift} | always-good | {m['n']} | {m['n_no_lift']} | {f(m['accuracy'])} | 0.50 | – | 0.00 | – |")
        for model in models:
            s = sub[sub["model"] == model]
            if not len(s):
                continue
            m = binary_metrics(s["y"].values, s["pred_no"].values)
            lines.append(f"| {lift} | {model} | {m['n']} | {m['n_no_lift']} | {f(m['accuracy'])} | {f(m['balanced_accuracy'])} | "
                         f"{f(m['precision_no'])} | {f(m['recall_no'])} | {f(m['f1_no'])} |")
    return lines + [""]


def card_tables(pdf, df, models) -> list[str]:
    """Recall per referee card, and the judges on technical faults only (red / blue cards vs good
    lifts; yellow no-lifts - mostly failed or incomplete lifts, also signals / feet / spotters -
    left out). Folds pooled."""
    f = lambda v: "–" if v != v else f"{v:.2f}"
    cards = ("red", "blue", "yellow")
    lines = ["## Recall per referee card (folds pooled)", "",
             "Share of the no-lifts with that card that the judge called a no-lift (n = number of such no-lifts).", "",
             "| Lift | Judge | " + " | ".join(f"{c} recall (n)" for c in cards) + " |",
             "|---|---|" + "---|" * len(cards)]
    for lift in LIFTS:
        sub = pdf[(pdf["lift"] == lift) & (pdf["y"] == 1)]
        for model in models:
            s = sub[sub["model"] == model]
            if not len(s):
                continue
            cells = []
            for c in cards:
                q = s[s["y_card"] == c]
                cells.append(f"{f(q['pred_no'].mean()) if len(q) else '–'} ({len(q)})")
            lines.append(f"| {lift} | {model} | " + " | ".join(cells) + " |")
    lines += ["", "## Technical faults only: red and blue no-lifts vs good lifts (folds pooled)", "",
              "Yellow no-lifts removed - they are mostly failed or incomplete lifts, and the part that depends on "
              "the referee's signals cannot be seen in the video.", ""]
    keep = pdf[(pdf["y"] == 0) | pdf["y_card"].isin(["red", "blue"])]
    lines += _table(keep, df[(df["y"] == 0) | df["y_card"].isin(["red", "blue"])], models)
    return lines


def panel_section(pdf) -> list[str]:
    """How the referee panel decides: unanimous vs 2-1 splits, how often the two extra judges
    overturn a split and whether rightly, and accuracy on the attempts the human referees agreed on
    (3-0) vs split on (2-1). Folds pooled."""
    p3 = pdf[pdf["model"] == "panel-3"].set_index(["split", "attempt_id"])
    p5 = pdf[pdf["model"] == "panel-5"].set_index(["split", "attempt_id"])
    if not len(p3) or not len(p5):
        return []
    j = p3[["n_red", "pred_no", "y", "n_white", "lift"]].join(p5[["pred_no"]], rsuffix="_5", how="inner")
    acc = lambda q, col: f"{float((q[col].astype(bool) == (q['y'] == 1)).mean()):.2f}" if len(q) else "–"
    lines = ["## Referee panel (folds pooled)", "",
             f"Three judges ({', '.join(PANEL)}) give a white or red light each and the majority decides "
             f"(panel-3). When they split 2-1, two more ({', '.join(JURY)}) are called in and the majority of "
             f"the five decides (panel-5). panel-3-first = the first trio tried ({', '.join(PANELS['panel-3-first'][0])}).", "",
             "| Lift | attempts | panel unanimous | panel split 2-1 | overturned by the extra judges | of which rightly | "
             "panel-3 / panel-5 accuracy, referees 3-0 | same, referees split 2-1 |",
             "|---|---|---|---|---|---|---|---|"]
    for lift in LIFTS:
        s = j[j["lift"] == lift]
        if not len(s):
            continue
        split = s["n_red"].isin([1, 2])
        over = split & (s["pred_no_5"].astype(bool) != s["pred_no"].astype(bool))
        right = over & (s["pred_no_5"].astype(bool) == (s["y"] == 1))
        hs = s["n_white"].isin([1, 2])
        lines.append(f"| {lift} | {len(s)} | {int((~split).sum())} | {int(split.sum())} | {int(over.sum())} | "
                     f"{int(right.sum())} | {acc(s[~hs], 'pred_no')} / {acc(s[~hs], 'pred_no_5')} | "
                     f"{acc(s[hs], 'pred_no')} / {acc(s[hs], 'pred_no_5')} |")
    hs = j["n_white"].isin([1, 2])
    split = j["n_red"].isin([1, 2])
    if hs.any() and (~hs).any():
        lines += ["", f"The panel splits on {split[hs].mean():.0%} of the attempts the referees split on, "
                      f"and on {split[~hs].mean():.0%} of those they agreed on."]
    return lines + [""]


def card_naming(pdf, models) -> list[str]:
    """For the no-lifts a judge caught: how often the card it shows is the referees' card."""
    cards = ("red", "blue", "yellow")
    lines = ["## Card shown, on the no-lifts each judge caught (folds pooled)", "",
             "Share of caught no-lifts where the judge's card is the referees' card, and the balanced version "
             "(mean of the per-card hit rates over the cards present - always showing one card scores "
             "1/number of cards, about 0.33). Baseline: always showing the lift's most common card.", "",
             "| Lift | Judge | caught no-lifts with a card | card right | card right, balanced |", "|---|---|---|---|---|"]
    for lift in LIFTS:
        allno = pdf[(pdf["lift"] == lift) & (pdf["y"] == 1) & pdf["y_card"].isin(cards)].drop_duplicates("attempt_id")
        if not len(allno):
            continue
        top = allno["y_card"].value_counts()
        lines.append(f"| {lift} | always '{top.index[0]}' | {len(allno)} | {top.iloc[0] / len(allno):.2f} | "
                     f"{1 / allno['y_card'].nunique():.2f} |")
        sub = pdf[(pdf["lift"] == lift) & (pdf["y"] == 1) & pdf["pred_no"].astype(bool) & pdf["y_card"].isin(cards)]
        for model in models:
            s = sub[(sub["model"] == model) & sub["pred_card"].isin(cards)]
            if len(s) >= 5:
                bal = np.mean([float((g["pred_card"] == c).mean()) for c, g in s.groupby("y_card")])
                lines.append(f"| {lift} | {model} | {len(s)} | {float((s['pred_card'] == s['y_card']).mean()):.2f} | {bal:.2f} |")
    return lines + [""]


def summarise(results: dict, df, preds) -> str:
    import pandas as pd

    lines = [f"# Results ({results['generated']})", "",
             f"Attempts: {results['coverage']['attempts']}, lift located in {results['coverage']['lift_found']}.", ""]
    for lift, c in results["coverage"]["per_lift"].items():
        lines.append(f"- {lift}: {c['attempts']} attempts, {c['no_lift']} no-lifts, lift located in {c['lift_found']}")
    lines.append("")
    pdf = pd.DataFrame(preds)
    if not len(pdf):
        return "\n".join(lines)
    pdf = pdf.merge(df[["attempt_id", "y", "y_card", "lift", "n_white"]], on="attempt_id", how="left")
    models = ("rules-default", "rules-tuned", "rules-learned", "rules-learned-2d", "gbm", "cnn-pose", "transformer",
              "transformer-motion", "transformer-hybrid", "transformer-image", "ensemble", "panel-3", "panel-3-2d",
              "panel-5", "panel-3-first", "tf-copy1", "tf-copy2", "tf-copy3", "panel-copies", "tf-top1", "tf-top2",
              "tf-top3", "panel-top3")
    test_comp = official_test(df)
    if test_comp and (pdf["split"] == f"test: {test_comp}").any():
        lines += [f"## Held-out test competition: {test_comp}", "",
                  "Trained on the other competitions only (as planned in the proposal).", ""]
        lines += _table(pdf[pdf["split"] == f"test: {test_comp}"], df, models)
    if pdf["split"].nunique() > 1:
        lines += ["## All competitions (leave one competition out, folds pooled)", "",
                  "Every attempt is predicted by judges trained on the other competitions.", ""]
        lines += _table(pdf, df, models)
    lines += card_tables(pdf, df, models)
    lines += panel_section(pdf)
    lines += card_naming(pdf, models)
    # agreement with split decisions, pooled
    lines += ["## By referee agreement (pooled)", ""]
    for model in ("rules-learned", "gbm", "transformer", "transformer-hybrid", "panel-3"):
        s = pdf[pdf["model"] == model]
        for nw, lab in ((3, "3-0 good"), (2, "2-1 good"), (1, "2-1 no-lift"), (0, "3-0 no-lift")):
            q = s[s["n_white"] == nw]
            if len(q):
                acc = float((q["pred_no"] == (q["y"] == 1)).mean())
                lines.append(f"- {model}, {lab}: {len(q)} attempts, accuracy {acc:.2f}")
    lines.append("")
    return "\n".join(lines)


def figures(df) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    key = {"squat": ("depth_margin", "hip below knee at the bottom (body units)"),
           "bench": ("pause_s", "pause on the chest (s)"),
           "deadlift": ("knee_angle_top", "knee angle at lockout (deg)")}
    if "depth_3d" in df:
        key["squat"] = ("depth_3d", "hip below knee at the bottom, 3D body model (thigh lengths)")
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    for ax, lift in zip(axes, LIFTS):
        col, label = key[lift]
        sub = df[(df["lift"] == lift)]
        if col not in sub:
            continue
        for dec, colr in (("good", "#4a7"), ("no", "#d44")):
            v = sub.loc[sub["decision"] == dec, col].dropna()
            if len(v):
                ax.hist(v, bins=25, alpha=0.6, color=colr, label=f"{dec} lift (n={len(v)})")
        ax.set_title(lift)
        ax.set_xlabel(label)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS / "key_features.png", dpi=130)
    plt.close(fig)


def attention_figure(df, seqs, log) -> None:
    """Which limbs the skeleton transformer looks at, over the course of each lift
    (one model trained on every attempt; spatial attention of its last block)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from . import transformer as TF

    sub = df[df["attempt_id"].isin(list(seqs)) & df["lift"].isin(LIFTS) & df["found"].fillna(False).astype(bool)]
    if len(sub) < 40 or sub["y"].nunique() < 2:
        return
    X = np.stack([seqs[a] for a in sub["attempt_id"]])
    _, models = TF.scores(X, sub["lift"].values, sub["y"].values, X[:1], sub["lift"].values[:1],
                          seeds=1, return_models=True)
    att = TF.limb_attention(models[0], X, list(sub["lift"].values))           # (N, T, 12)
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8), sharey=True)
    for ax, lift in zip(axes, LIFTS):
        m = (sub["lift"] == lift).values
        if not m.any():
            continue
        a = att[m].mean(axis=0).T                                               # (12, T)
        im = ax.imshow(a / a.sum(axis=0, keepdims=True), aspect="auto", cmap="magma", origin="upper")
        ax.set_title(f"{lift} (n={int(m.sum())})")
        ax.set_xlabel("time in the lift (start -> end)")
        ax.set_xticks([0, a.shape[1] - 1], ["start", "end"])
    axes[0].set_yticks(range(len(TF.LIMB_NAMES)), TF.LIMB_NAMES)
    fig.colorbar(im, ax=axes, fraction=0.02, label="share of spatial attention")
    fig.savefig(RESULTS / "limb_attention.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    log("limb attention figure written")


def main(argv=None) -> int:
    warnings.filterwarnings("ignore", category=RuntimeWarning)   # all-NaN slices are expected
    log = Logger("3_train_eval")
    RESULTS.mkdir(parents=True, exist_ok=True)
    df, seqs = load_data()
    try:
        imgs = load_images()
    except Exception as e:
        log(f"appearance features not loaded: {e}")
        imgs = {}
    log(f"{len(df)} attempts, {int(df['y'].sum())} no-lifts, {len(seqs)} sequences, "
        f"{len(imgs)} with CNN image features")
    log(df.attrs.get("depth3d", ""))
    from .overnight import keep_awake

    keep_awake(True)                       # about 1.5 h on the GPU: Windows must not sleep
    try:
        results, preds = evaluate(df, seqs, log, imgs)
    finally:
        keep_awake(False)
    (RESULTS / "metrics.json").write_text(json.dumps(results, indent=1, default=float), encoding="utf-8")
    import pandas as pd

    pd.DataFrame(preds).to_csv(RESULTS / "predictions.csv", index=False)
    md = summarise(results, df, preds)
    (RESULTS / "summary.md").write_text(md, encoding="utf-8")
    try:                                   # the learned rule book, fitted on every competition
        found = df["found"].fillna(False).astype(bool) if "found" in df else np.ones(len(df), bool)
        dfa = AL.align(df, RULE_COLS, np.ones(len(df), bool)) if RULES_LEARNED["align"] else df
        book = RB.fit(dfa[found].to_dict("records"), **rule_book_args(df))
        RB.save(book, RESULTS / "rules_learned.json")
        (RESULTS / "rules_learned.md").write_text(RB.describe(book), encoding="utf-8")
    except Exception as e:
        log(f"learned rule book failed: {e}")
    try:
        figures(df)
    except Exception as e:
        log(f"figures failed: {e}")
    try:
        attention_figure(df, seqs, log)
    except Exception as e:
        log(f"attention figure failed: {e}")
    print(md)
    log("results written to", RESULTS)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
