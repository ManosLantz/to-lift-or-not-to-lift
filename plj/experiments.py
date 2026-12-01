"""Overnight experiments (6_experiments.bat): would the skeleton transformer gain from training much
longer (grokking?), from a bigger but strongly regularised model, or from more data?

    python -m plj.experiments [--seeds 2]

Dev competitions only (leave one competition out, as plj.tune); the test competition is not touched.
Starting point: the tuned setting (results/transformer_best.json).
  1. longer training: 1x, 3x and 10x the passes over the data (plj.transformer caps them at 120)
  2. bigger and regularised: 4 layers of 96 / 128 dimensions, dropout 0.3, weight decay 0.3 / 1.0
  3. learning curve: the tuned setting trained on 25 / 50 / 75 % of the training lifts (100 % = 1x)
Each point: mean of `seeds` networks. Output: results/experiments.md and experiments.csv
(rewritten after every run, so a stopped run keeps what it finished; a re-run skips finished points).
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np

from . import align as AL
from . import transformer as TF
from .paths import SHARED_DIR, Logger, ensure_dirs, write_status
from .tune import LIFTS, Data, score

RESULTS = SHARED_DIR / "results"

EXPERIMENTS = (
    [("longer", f"{m}x passes", {"passes_x": m}) for m in (1, 3, 10)]
    + [("bigger", f"d={d} 4 layers, dropout 0.3, wd {wd}", {"d": d, "layers": 4, "heads": 4, "dropout": 0.3, "wd": wd})
       for d in (96, 128) for wd in (0.3, 1.0)]
    + [("data", f"{int(f * 100)} % of the training lifts", {"frac": f}) for f in (0.25, 0.5, 0.75)]
)


def run(data: Data, cfg: dict, seeds: int, frac: float = 1.0, passes_x: float = 1.0, seed0: int = 500):
    """Pooled dev predictions (y, lift, p) like Data.run, with a share `frac` of the training lifts
    (stratified by lift and decision) and passes_x times the usual number of passes."""
    inputs = cfg["inputs"]
    use_feat, use_img, use_pose = "feat" in inputs, "img" in inputs, inputs != "img"
    seqs = data.seqs_by.get(cfg.get("window", "lift")) or {}
    imgs = data.imgs_by.get(cfg.get("window", "lift")) or {}
    tcfg = {k: v for k, v in cfg.items() if k in TF.DEFAULT_CFG}
    ys, ls, ps = [], [], []
    for k, (tr, te) in enumerate(data.folds("dev")):
        df = AL.align(data.df, data.feat_by_lift, tr) if (use_feat and cfg.get("align_feat")) else data.df
        ok = df["attempt_id"].isin(list(seqs)).values & (df["attempt_id"].isin(list(imgs)).values if use_img else True)
        tr, te = tr & ok, te & ok
        if frac < 1.0:
            rng = np.random.default_rng(1000 + k)
            keep = np.zeros(len(df), bool)
            for _, g in df[tr].groupby(["lift", "y"]):
                keep[rng.choice(g.index.values, max(1, int(round(frac * len(g)))), replace=False)] = True
            tr = keep
        a, b = df[tr], df[te]
        batches = (len(a) + int(tcfg["batch"]) - 1) // int(tcfg["batch"])
        epochs = int(round(np.clip(float(tcfg["steps"]) / batches, 40, 120) * passes_x))
        X = lambda d: np.stack([seqs[i] for i in d["attempt_id"]])
        I = (lambda d: np.stack([imgs[i] for i in d["attempt_id"]])) if use_img else (lambda d: None)
        F = (lambda d: d[data.feat_cols].astype(float).values) if use_feat else (lambda d: None)
        p = TF.scores(X(a), a["lift"].values, a["y"].values, X(b), b["lift"].values, F(a), F(b), seeds=seeds,
                      epochs=epochs, I_tr=I(a), I_te=I(b), use_pose=use_pose, cfg=tcfg, seed0=seed0,
                      card_tr=a["y_card"].values)
        ys.append(b["y"].values)
        ls.append(b["lift"].values)
        ps.append(p)
    return np.concatenate(ys), np.concatenate(ls), np.concatenate(ps)


def write(rows: list[dict], base: dict) -> None:
    import pandas as pd

    pd.DataFrame(rows).to_csv(RESULTS / "experiments.csv", index=False)
    lines = ["# Transformer experiments: longer training, bigger models, more data", "",
             f"Dev competitions only (leave one competition out). Starting point: tuned setting, trial "
             f"{base.get('trial')} ({base['cfg_full']['inputs']}, d={base['cfg_full']['d']}, "
             f"{base['cfg_full']['layers']} layers). Each row: mean of the seed networks.", "",
             "| experiment | setting | dev AUC | dev BA | AUC squat | bench | deadlift | minutes |",
             "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['experiment']} | {r['setting']} | {r['auc']:.3f} | {r['ba']:.3f} | "
                     + " | ".join(f"{r.get(f'auc_{l}', float('nan')):.3f}" for l in LIFTS) + f" | {r['minutes']:.0f} |")
    (RESULTS / "experiments.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None) -> int:
    import torch

    from .overnight import keep_awake

    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=2)
    args = ap.parse_args(argv)
    ensure_dirs()
    log = Logger("6_experiments")
    best = json.loads((RESULTS / "transformer_best.json").read_text(encoding="utf-8"))
    base = {**best["cfg"], "inputs": best.get("inputs", "pose"), "window": best.get("window", "lift"),
            "align_feat": bool(best.get("align_feat", False))}
    info = {"trial": best.get("trial"), "cfg_full": base}
    awake = keep_awake(True)
    log(f"experiments started on {'GPU' if torch.cuda.is_available() else 'CPU'} (keep-awake: {'on' if awake else 'off'}); "
        f"tuned setting: trial {best.get('trial')} {base['inputs']} d={base['d']} L={base['layers']}")
    data = Data(log)
    rows = []
    try:
        import pandas as pd

        old = pd.read_csv(RESULTS / "experiments.csv").to_dict("records") if (RESULTS / "experiments.csv").exists() else []
        done = {(r["experiment"], r["setting"]): r for r in old if r.get("seeds") == args.seeds}
        for n, (exp, label, change) in enumerate(EXPERIMENTS):
            write_status("experiments", {"running": f"{exp}: {label}", "done": n, "total": len(EXPERIMENTS)})
            if (exp, label) in done:
                rows.append(done[(exp, label)])
                continue
            t0 = time.time()
            cfg = {**base, **{k: v for k, v in change.items() if k not in ("frac", "passes_x")}}
            try:
                res = run(data, cfg, args.seeds, frac=change.get("frac", 1.0), passes_x=change.get("passes_x", 1.0))
            except Exception as e:
                log(f"{exp}: {label} failed: {e}")
                continue
            sc = score(res)
            rows.append({"experiment": exp, "setting": label, "seeds": args.seeds, **sc, "minutes": (time.time() - t0) / 60})
            log(f"{exp}: {label}: dev AUC {sc['auc']:.3f} BA {sc['ba']:.3f} ({(time.time() - t0) / 60:.1f} min)")
            write(rows, info)
        write_status("experiments", {"stage": "done", "total": len(EXPERIMENTS)})
        log("experiments finished - results/experiments.md")
    finally:
        keep_awake(False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
