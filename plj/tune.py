"""Step 3b: hyper-parameter search for the skeleton transformer (GPU, a few hours).

    python -m plj.tune [--hours 8]

Honest protocol - the official test competition (EPF 2025) is not used to choose anything:
  dev  = the other competitions, leave-one-competition-out among them
  test = train on all dev competitions, test on the official one, once, at the end

1. random search: every trial is one setting (size, depth, dropout, learning rate,
   augmentation, pooling, inputs, ...), trained once per dev fold, scored by the mean over
   the three lifts of ROC-AUC of the pooled dev predictions (threshold-free and steadier
   than balanced accuracy when a lift has only a few dozen no-lifts). Trial 0 is the
   setting used so far, as the reference.
2. the 5 best settings again with 3 seeds -> the winner
3. the winner with each input combination (skeleton only / + measured features / + CNN image
   tokens / both, and images only), 3 seeds, dev and official test
Results: results/tuning.csv (every trial, written as it goes - a re-run resumes),
results/tuning.md, results/transformer_best.json (used by step 3 from then on).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
import warnings

import numpy as np

from . import align as AL
from . import transformer as TF
from .paths import SHARED_DIR, Logger, write_status

RESULTS = SHARED_DIR / "results"
LIFTS = ("squat", "bench", "deadlift")
INPUTS = ("pose", "pose+feat", "pose+img", "pose+feat+img", "img")

SPACE = {
    "d": [32, 48, 64, 96],
    "layers": [1, 2, 3, 4],
    "heads": [2, 4],
    "dropout": [0.0, 0.1, 0.2, 0.3],
    "mlp_ratio": [2, 4],
    "lr": ("log", 2e-4, 3e-3),
    "wd": ("log", 1e-3, 0.2),
    "batch": [16, 32, 64],
    "steps": [2000, 4000, 8000],
    "feat_drop": [0.0, 0.3, 0.5],
    "img_drop": [0.2, 0.5],
    "mirror": [0.0, 0.5],
    "warp": [0.0, 0.25, 0.5, 0.8],
    "scale": [0.0, 0.1, 0.2, 0.3],
    "jitter": [0.0, 0.01, 0.02, 0.05],
    "label_smooth": [0.0, 0.05, 0.1],
    "pool": ["mean", "attn"],
    "hop_bias": [True, False],
    "inputs": ["pose", "pose+feat", "pose+img", "pose+feat+img"],
    "align_feat": [False, True],
    "window": ["lift", "decision"],          # the located lift, or the 12 s before the lights
    "card_aux": [0.0, 0.3, 1.0],             # second output: the card (failed lift vs technical fault)
}


def sample(rng: random.Random) -> dict:
    cfg = {}
    for k, v in SPACE.items():
        if isinstance(v, tuple) and v[0] == "log":
            cfg[k] = float(math.exp(rng.uniform(math.log(v[1]), math.log(v[2]))))
        else:
            cfg[k] = rng.choice(v)
    return cfg


def reference() -> dict:
    return {**TF.DEFAULT_CFG, "inputs": "pose+feat", "align_feat": False, "window": "lift"}


# ----------------------------------------------------------------------------- data

class Data:
    def __init__(self, log):
        from .train_eval import FEATURES, load_data, load_images, load_sequences, official_test

        df, seqs = load_data()
        found = df["found"].fillna(False).astype(bool) if "found" in df else np.ones(len(df), bool)
        df = df[found & df["lift"].isin(LIFTS) & df["attempt_id"].isin(list(seqs))].reset_index(drop=True)
        self.seqs_by = {"lift": seqs, "decision": load_sequences("decision")}
        self.imgs_by = {}
        for w in ("lift", "decision"):
            try:
                self.imgs_by[w] = load_images(w)
            except Exception as e:
                log(f"no CNN image features ({w}): {e}")
                self.imgs_by[w] = {}
        if not self.seqs_by["decision"]:
            SPACE["window"] = ["lift"]
            log("no decision-window sequences yet (step 2 with --redo-analysis) - lift window only")
        self.df = df
        imgs = self.imgs_by["lift"]
        self.feat_cols = [c for c in dict.fromkeys(sum(FEATURES.values(), [])) if c in df.columns]
        self.feat_by_lift = {l: [c for c in FEATURES[l] if c in df.columns] for l in LIFTS}
        self.test = official_test(df)
        comps = sorted(df["competition"].unique())
        self.dev_comps = [c for c in comps if c != self.test]
        log(f"{len(df)} lifts with sequences ({len(imgs)} with image features); dev: {', '.join(self.dev_comps)}; "
            f"test: {self.test}")

    def folds(self, which: str):
        df = self.df
        if which == "dev":
            dev = df["competition"].isin(self.dev_comps).values
            if len(self.dev_comps) >= 2:
                return [(dev & (df["competition"] != c).values, (df["competition"] == c).values)
                        for c in self.dev_comps]
            # one dev competition only: leave one stream out inside it
            return [(dev & (df["stream_id"] != s).values, dev & (df["stream_id"] == s).values)
                    for s in sorted(df.loc[dev, "stream_id"].unique())]
        return [(df["competition"].isin(self.dev_comps).values, (df["competition"] == self.test).values)]

    def run(self, cfg: dict, which: str, seeds: int, seed0: int = 0):
        """Pooled predictions over the folds: (y, lift, p) arrays."""
        inputs = cfg["inputs"]
        use_feat, use_img, use_pose = "feat" in inputs, "img" in inputs, inputs != "img"
        window = cfg.get("window", "lift")
        seqs, imgs = self.seqs_by.get(window) or {}, self.imgs_by.get(window) or {}
        if not seqs or (use_img and not imgs):
            return None
        ys, ls, ps = [], [], []
        for tr, te in self.folds(which):
            df = self.df
            if use_feat and cfg.get("align_feat"):
                df = AL.align(df, self.feat_by_lift, tr)
            ok = np.array(df["attempt_id"].isin(list(seqs)).values, bool)
            if use_img:
                ok = ok & df["attempt_id"].isin(list(imgs)).values
            tr, te = tr & ok, te & ok
            if tr.sum() < 40 or te.sum() == 0:
                continue
            a, b = df[tr], df[te]
            X = lambda d: np.stack([seqs[i] for i in d["attempt_id"]])
            I = (lambda d: np.stack([imgs[i] for i in d["attempt_id"]])) if use_img else (lambda d: None)
            F = (lambda d: d[self.feat_cols].astype(float).values) if use_feat else (lambda d: None)
            p = TF.scores(X(a), a["lift"].values, a["y"].values, X(b), b["lift"].values, F(a), F(b),
                          seeds=seeds, epochs=None, I_tr=I(a), I_te=I(b), use_pose=use_pose,
                          cfg={k: v for k, v in cfg.items() if k in TF.DEFAULT_CFG}, seed0=seed0,
                          card_tr=a["y_card"].values)
            ys.append(b["y"].values)
            ls.append(b["lift"].values)
            ps.append(p)
        if not ys:
            return None
        return np.concatenate(ys), np.concatenate(ls), np.concatenate(ps)


def score(res) -> dict:
    from sklearn.metrics import roc_auc_score

    from .rules import balanced_accuracy

    y, lift, p = res
    out = {}
    for l in LIFTS:
        m = lift == l
        if m.sum() and 0 < y[m].sum() < m.sum():
            out[f"auc_{l}"] = float(roc_auc_score(y[m], p[m]))
            out[f"ba_{l}"] = float(balanced_accuracy(y[m] == 1, p[m] >= 0.5))
    aucs = [out[k] for k in out if k.startswith("auc_")]
    bas = [out[k] for k in out if k.startswith("ba_")]
    out["auc"] = float(np.mean(aucs)) if aucs else float("nan")
    out["ba"] = float(np.mean(bas)) if bas else float("nan")
    return out


# ----------------------------------------------------------------------------- bookkeeping

SCORE_KEYS = [f"{m}_{l}" for l in LIFTS for m in ("auc", "ba")] + ["auc", "ba"]


def _val(s: str):
    if s == "":
        return float("nan")
    if s in ("True", "False"):
        return s == "True"
    for conv in (int, float):
        try:
            return conv(s)
        except ValueError:
            pass
    return s


def read_trials(path) -> list[dict]:
    """Every trial in tuning.csv. Files written before 29 Nov evening appended each row in its own
    key order under the first row's header (reference trial: DEFAULT_CFG order; sampled and refined
    trials: SPACE order; final rows: more columns), so their columns are rebuilt from those orders."""
    import csv
    from pathlib import Path

    path = Path(path)
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as fh:
        lines = [r for r in csv.reader(fh) if r]
    if len(lines) < 2:
        return []
    header, data = lines[0], lines[1:]
    ok_inputs = set(SPACE["inputs"]) | {"img"}
    i_in = header.index("inputs") if "inputs" in header else None
    legacy = i_in is not None and any(len(r) > i_in and r[i_in] not in ok_inputs for r in data[1:])
    out = []
    for n, r in enumerate(data):
        if not legacy or n == 0:
            keys = header
        else:
            cfg_keys = list(SPACE)
            keys = {"search": ["phase", "trial"] + cfg_keys + SCORE_KEYS + ["seconds"],
                    "refine": ["phase", "trial"] + cfg_keys + SCORE_KEYS,
                    "final": ["phase", "trial"] + cfg_keys + [f"dev_{k}" for k in SCORE_KEYS]
                             + [f"test_{k}" for k in SCORE_KEYS]}.get(r[0], header)
        if len(keys) != len(r):
            continue                                   # a row the orders above cannot explain
        out.append({k: _val(v) for k, v in zip(keys, r)})
    return out


def _load_trials(path) -> list[dict]:
    return read_trials(path)


def _append(path, row: dict) -> None:
    """Add a trial; the whole file is rewritten so every row has the same columns."""
    import pandas as pd

    rows = read_trials(path) + [row]
    pd.DataFrame(rows).to_csv(path, index=False)


def _cfg_of(row: dict) -> dict:
    cfg = {}
    for k in list(SPACE) + [k for k in TF.DEFAULT_CFG if k not in SPACE]:
        if k in row and row[k] == row[k]:                     # not NaN
            v = row[k]
            if isinstance(TF.DEFAULT_CFG.get(k), bool) or k in ("hop_bias", "align_feat"):
                v = v if isinstance(v, bool) else str(v).lower() == "true"
            elif isinstance(TF.DEFAULT_CFG.get(k), int) and k not in ("lr", "wd"):
                v = int(v)
            cfg[k] = v
    return cfg


def main(argv=None) -> int:
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=float, default=8.0, help="time budget of the whole search")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    log = Logger("3b_tune")
    RESULTS.mkdir(parents=True, exist_ok=True)
    data = Data(log)
    t_start = time.time()
    budget = args.hours * 3600
    trials_path = RESULTS / "tuning.csv"
    done = _load_trials(trials_path)
    rng = random.Random(args.seed)

    # 1) random search (trial 0 = the reference setting)
    k = 0
    durations = []
    while time.time() - t_start < 0.6 * budget:
        cfg = reference() if k == 0 else sample(rng)
        k += 1
        if any(int(r.get("trial", -1)) == k - 1 and r.get("phase") == "search" for r in done):
            continue                                            # finished in an earlier run
        if durations and time.time() - t_start + np.median(durations) > 0.6 * budget:
            break
        t0 = time.time()
        try:
            res = data.run(cfg, "dev", seeds=1)
        except Exception as e:
            log(f"trial {k - 1} failed: {e}")
            res = None
        if res is None:
            continue
        sc = score(res)
        dt = time.time() - t0
        durations.append(dt)
        row = {"phase": "search", "trial": k - 1, **cfg, **sc, "seconds": round(dt)}
        _append(trials_path, row)
        done.append(row)
        log(f"trial {k - 1}: dev AUC {sc['auc']:.3f} BA {sc['ba']:.3f} ({dt / 60:.1f} min) "
            f"{cfg['inputs']} d={cfg['d']} L={cfg['layers']} lr={cfg['lr']:.1e}")
        write_status("tune", {"phase": "search", "trials": len([r for r in done if r['phase'] == 'search']),
                              "best_auc": max(r["auc"] for r in done if r["phase"] == "search")})

    # 2) the 5 best settings with 3 seeds
    search = sorted([r for r in done if r["phase"] == "search" and r["auc"] == r["auc"]], key=lambda r: -r["auc"])
    top = search[:5]
    refined = [r for r in done if r["phase"] == "refine"]
    for r in top:
        if any(int(q["trial"]) == int(r["trial"]) for q in refined):
            continue
        if time.time() - t_start > 0.8 * budget:
            break
        cfg = _cfg_of(r)
        res = data.run(cfg, "dev", seeds=3, seed0=100)
        if res is None:
            continue
        sc = score(res)
        row = {"phase": "refine", "trial": int(r["trial"]), **cfg, **sc}
        _append(trials_path, row)
        refined.append(row)
        log(f"refine trial {int(r['trial'])}: dev AUC {sc['auc']:.3f} BA {sc['ba']:.3f} (3 seeds)")
    pool = refined or top
    if not pool:
        log("no finished trial - nothing to choose from")
        return 1
    best = max(pool, key=lambda r: r["auc"])
    best_cfg = _cfg_of(best)
    log(f"winner: trial {int(best['trial'])}, dev AUC {best['auc']:.3f}: {json.dumps(best_cfg)}")

    # 3) the winner with every input combination: dev and the official test, 3 seeds
    final = {}
    for inputs in INPUTS:
        cfg = {**best_cfg, "inputs": inputs}
        row = {"phase": "final", "trial": int(best["trial"]), **cfg}
        for which in ("dev", "test"):
            res = data.run(cfg, which, seeds=3, seed0=200)
            if res is None:
                continue
            sc = score(res)
            row.update({f"{which}_{k}": v for k, v in sc.items()})
        _append(trials_path, row)
        final[inputs] = row
        log(f"final {inputs}: dev AUC {row.get('dev_auc', float('nan')):.3f} BA {row.get('dev_ba', float('nan')):.3f}"
            f" | test AUC {row.get('test_auc', float('nan')):.3f} BA {row.get('test_ba', float('nan')):.3f}")
    (RESULTS / "transformer_best.json").write_text(json.dumps(
        {"cfg": {k: v for k, v in best_cfg.items() if k in TF.DEFAULT_CFG},
         "align_feat": bool(best_cfg.get("align_feat", False)), "inputs": best_cfg.get("inputs"),
         "window": best_cfg.get("window", "lift"),
         "trial": int(best["trial"]), "dev_auc": best["auc"],
         "chosen_on": data.dev_comps, "generated": time.strftime("%Y-%m-%d %H:%M")}, indent=2), encoding="utf-8")
    (RESULTS / "tuning.md").write_text(report(done, refined, final, best, data), encoding="utf-8")
    write_status("tune", {"phase": "done", "best_trial": int(best["trial"]), "best_dev_auc": best["auc"]})
    log(f"tuning finished after {(time.time() - t_start) / 3600:.1f} h")
    return 0


def report(done, refined, final, best, data) -> str:
    search = sorted([r for r in done if r["phase"] == "search" and r["auc"] == r["auc"]], key=lambda r: -r["auc"])
    ref = next((r for r in search if int(r["trial"]) == 0), None)
    lines = ["# Skeleton transformer: hyper-parameter search", "",
             f"Chosen on the dev competitions ({', '.join(data.dev_comps)}), leave-one-competition-out; "
             f"official test ({data.test}) used once at the end.", "",
             f"{len(search)} settings tried. Reference (the setting used before): dev AUC "
             f"{ref['auc']:.3f}" if ref else f"{len(search)} settings tried.", "",
             "## Best 10 settings (1 seed)", "",
             "| trial | dev AUC | dev BA | window | inputs | d | layers | heads | dropout | lr | wd | steps | pool | hop bias |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in search[:10]:
        lines.append(f"| {int(r['trial'])} | {r['auc']:.3f} | {r['ba']:.3f} | {r.get('window', 'lift')} | {r['inputs']} | {int(r['d'])} | "
                     f"{int(r['layers'])} | {int(r['heads'])} | {r['dropout']} | {r['lr']:.1e} | {r['wd']:.1e} | "
                     f"{int(r['steps'])} | {r['pool']} | {r['hop_bias']} |")
    lines += ["", "## Winner with each input combination (3 seeds)", "",
              "| inputs | dev AUC | dev BA | test AUC | test BA | test BA squat | bench | deadlift |",
              "|---|---|---|---|---|---|---|---|"]
    for inputs, r in final.items():
        f = lambda k: f"{r[k]:.3f}" if k in r and r[k] == r[k] else "–"
        lines.append(f"| {inputs} | {f('dev_auc')} | {f('dev_ba')} | {f('test_auc')} | {f('test_ba')} | "
                     f"{f('test_ba_squat')} | {f('test_ba_bench')} | {f('test_ba_deadlift')} |")
    lines += ["", f"Winner: trial {int(best['trial'])} - " + json.dumps(_cfg_of(best))]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
