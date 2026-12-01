"""Confirmation run (7_longer.bat): the pose transformer trained 10x longer, inside the referee panel.

    python -m plj.longer [--passes 10] [--extra 30]

The overnight experiments (results/experiments.md, dev competitions only) found that 10x more passes
over the data raised the dev AUC of the tuned pose transformer from 0.687 to 0.722 - for squat (+0.11)
and bench (+0.05), not for deadlift (-0.05). Chosen on dev before this run: 10x for squat and bench,
the usual length for deadlift ("transformer-motion-long").

This run trains the tuned setting with --passes x the usual passes on the same leave-one-competition-
out splits as plj.train_eval (3 seed networks, averaged, as there), and combines it with the judges of
the last full evaluation (results/predictions.csv: usual-length transformer-motion, cnn-pose) and the
learned rule book (refitted per split, same settings; decisions as before, cards now learned).
It compares the judges and the referee panel on the dev competitions and the test competition.
Then, dev only: one network per dev fold with --extra x passes, to see whether the trend goes on.
Output: results/longer.md, results/predictions_longer.csv (kept per split: a re-run resumes).
"""

from __future__ import annotations

import argparse
import gc
import json
import time

import numpy as np

from . import align as AL
from . import rulebook as RB
from . import train_eval as TE
from . import transformer as TF
from .paths import Logger, ensure_dirs, write_status

LIFTS = TE.LIFTS
RESULTS = TE.RESULTS
LONG_LIFTS = ("squat", "bench")            # where the longer training helped on dev


def tuned_setting() -> dict:
    best = json.loads((RESULTS / "transformer_best.json").read_text(encoding="utf-8"))
    return {**best["cfg"], "inputs": best.get("inputs", "pose"), "window": best.get("window", "lift"),
            "align_feat": bool(best.get("align_feat", False)), "trial": best.get("trial")}


def train_split(c, tr, te, seqs, feat_cols, passes, seeds, tr_al=None, te_al=None):
    """{attempt id: (P(no lift), card)} of the setting c trained with `passes` x the usual passes."""
    inputs = c["inputs"]
    use_feat, use_pose = "feat" in inputs, inputs != "img"
    if use_feat and c.get("align_feat") and tr_al is not None:
        tr, te = tr_al, te_al
    trm = tr[tr["attempt_id"].isin(list(seqs)) & tr["lift"].isin(LIFTS)]
    tem = te[te["attempt_id"].isin(list(seqs)) & te["lift"].isin(LIFTS)]
    if len(trm) < 40 or trm["y"].nunique() < 2 or not len(tem):
        return {}
    tcfg = {k: v for k, v in c.items() if k in TF.DEFAULT_CFG}
    batches = (len(trm) + int(tcfg["batch"]) - 1) // int(tcfg["batch"])
    epochs = int(round(np.clip(float(tcfg["steps"]) / batches, 40, 120) * passes))
    sc, pc = TF.scores(np.stack([seqs[a] for a in trm["attempt_id"]]), trm["lift"].values, trm["y"].values,
                       np.stack([seqs[a] for a in tem["attempt_id"]]), tem["lift"].values,
                       trm[feat_cols].astype(float).values if use_feat else None,
                       tem[feat_cols].astype(float).values if use_feat else None,
                       seeds=seeds, epochs=epochs, use_pose=use_pose, cfg=tcfg, card_tr=trm["y_card"].values,
                       return_cards=True)
    names = list(TF.CARD_IDS)
    cards = [names[1 + int(np.argmax(q[1:]))] for q in pc] if pc is not None else ["-"] * len(sc)
    return {a: (float(p), cc) for a, p, cc in zip(tem["attempt_id"], sc, cards)}


def gpu_free_gb() -> tuple[float, float] | None:
    """(free, total) GPU memory in GB, None without CUDA."""
    try:
        import torch

        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info()
            return free / 1e9, total / 1e9
    except Exception:
        pass
    return None


def with_retry(fn, log, tries: int = 3):
    """fn() again after freeing GPU memory when CUDA runs out of memory (another program on the GPU)."""
    import torch

    for k in range(tries):
        try:
            return fn()
        except Exception as e:
            if "out of memory" not in str(e).lower() or k == tries - 1:
                raise
            g = gpu_free_gb()
            log(f"   GPU out of memory ({'%.1f of %.1f GB free' % g if g else 'no reading'}) - freeing memory and "
                f"retrying in 60 s ({k + 1}/{tries - 1})")
            gc.collect()
            torch.cuda.empty_cache()
            time.sleep(60)


def rule_book(df, tr_idx, te_idx, found) -> dict:
    """Learned rule book of one split, as plj.train_eval fits it: {attempt id: (no?, P(no), card, top card)}."""
    dfa = AL.align(df, TE.RULE_COLS, df.index.isin(tr_idx)) if TE.RULES_LEARNED["align"] else df
    tra = dfa.loc[tr_idx]
    m = RB.fit(tra[found.loc[tr_idx]].to_dict("records"), **TE.rule_book_args(df))
    te = dfa.loc[te_idx]
    return {a: (q["decision"] == "no", q["p_no"], q["card"], q.get("top_card"))
            for a, q in zip(te["attempt_id"], RB.predict(m, te.to_dict("records")))}


def _ba(y, p):
    y, p = np.asarray(y, bool), np.asarray(p, bool)
    return ((p & y).sum() / max(1, y.sum()) + (~p & ~y).sum() / max(1, (~y).sum())) / 2


def compare(df, judges: dict, test_name: str, log) -> list[str]:
    """Markdown tables: every judge on the dev splits (pooled) and the test split."""
    import pandas as pd

    lab = df.set_index("attempt_id")
    rows = []
    for name, d in judges.items():           # d: {(split, attempt id): (no?, card)}
        for (split, a), (no, card) in d.items():
            rows.append({"judge": name, "split": split, "attempt_id": a, "no": bool(no), "card": card})
    P = pd.DataFrame(rows).join(lab[["y", "lift", "y_card"]], on="attempt_id")
    P["test"] = P["split"] == test_name
    out = ["| Judge | dev: squat | bench | deadlift | **mean** | test: squat | bench | deadlift | **mean** | test accuracy |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    stats = {}
    for name in judges:
        q = P[P["judge"] == name]
        cells, means = [], []
        for scope in (False, True):
            s = q[q["test"] == scope]
            v = [_ba(s.y[s.lift == l], s.no[s.lift == l]) for l in LIFTS]
            cells += [f"{x:.3f}" for x in v] + [f"**{np.mean(v):.3f}**"]
            means.append(np.mean(v))
        t = q[q["test"]]
        acc = float((t.no == (t.y == 1)).mean()) if len(t) else float("nan")
        stats[name] = means
        out.append(f"| {name} | " + " | ".join(cells) + f" | {acc:.3f} |")
    naive = P[(P["judge"] == next(iter(judges))) & P["test"]]
    out += ["", f"Test accuracy of always 'good lift': {float((naive.y == 0).mean()):.3f}.", ""]
    # paired bootstrap: is the change real?
    rng = np.random.default_rng(0)
    pairs = [("panel-3-long", "panel-3"), ("transformer-motion-long", "transformer-motion"),
             ("panel-3-long", "transformer-motion-long")]
    out += ["| Difference (mean BA over lifts) | dev | 95% CI | test | 95% CI |", "|---|---|---|---|---|"]
    for a, b in pairs:
        if a not in judges or b not in judges:
            continue
        cells = []
        for scope in (False, True):
            A = P[(P.judge == a) & (P.test == scope)].set_index(["split", "attempt_id"])
            B = P[(P.judge == b) & (P.test == scope)].set_index(["split", "attempt_id"])
            j = A[["no", "y", "lift"]].join(B[["no"]], rsuffix="_b", how="inner")
            groups = [np.where(j.lift.values == l)[0] for l in LIFTS]
            y, pa, pb = j.y.values, j.no.values, j.no_b.values
            diff = lambda idx: np.mean([_ba(y[i], pa[i]) - _ba(y[i], pb[i]) for i in idx])
            obs = diff(groups)
            bs = [diff([rng.choice(g, len(g)) for g in groups]) for _ in range(1000)]
            lo, hi = np.percentile(bs, [2.5, 97.5])
            cells += [f"{obs:+.3f}", f"{lo:+.3f} .. {hi:+.3f}"]
        out.append(f"| {a} - {b} | " + " | ".join(cells) + " |")
    # cards shown by the panels on the no-lifts they caught
    out += ["", "| Panel | lift | caught no-lifts | card right | card right, balanced |", "|---|---|---|---|---|"]
    for name in ("panel-3", "panel-3-long"):
        if name not in judges:
            continue
        for l in LIFTS:
            s = P[(P.judge == name) & (P.lift == l) & (P.y == 1) & P.no & P.y_card.isin(["red", "blue", "yellow"])
                  & P.card.isin(["red", "blue", "yellow"])]
            if len(s):
                bal = np.mean([float((g.card == c).mean()) for c, g in s.groupby("y_card")])
                out.append(f"| {name} | {l} | {len(s)} | {float((s.card == s.y_card).mean()):.2f} | {bal:.2f} |")
    log("   " + "; ".join(f"{k}: dev {v[0]:.3f} test {v[1]:.3f}" for k, v in stats.items()))
    return out


def main(argv=None) -> int:
    import pandas as pd
    import torch

    from .overnight import keep_awake

    ap = argparse.ArgumentParser()
    ap.add_argument("--passes", type=float, default=10.0)
    ap.add_argument("--extra", type=float, default=30.0, help="dev-only point with this many x passes (0: skip)")
    ap.add_argument("--seeds", type=int, default=TE.SEEDS)
    args = ap.parse_args(argv)
    ensure_dirs()
    log = Logger("7_longer")
    awake = keep_awake(True)
    t_start = time.time()
    try:
        c = tuned_setting()
        tag = f"{args.passes:g}x"
        log(f"longer training started on {'GPU' if torch.cuda.is_available() else 'CPU'} (keep-awake: "
            f"{'on' if awake else 'off'}): trial {c['trial']} {c['inputs']} d={c['d']} L={c['layers']}, {tag} passes, "
            f"{args.seeds} seeds; long model for {', '.join(LONG_LIFTS)}")
        g = gpu_free_gb()
        if g:
            log(f"GPU memory free: {g[0]:.1f} of {g[1]:.1f} GB" + ("  - LOW: close other programs that use the GPU"
                                                                    if g[0] < 1.0 else ""))
        df, seqs = TE.load_data()
        if c["window"] == "decision":
            seqs = TE.load_sequences("decision") or seqs
        found = df["found"].fillna(False).astype(bool)
        feat_cols = [x for x in dict.fromkeys(sum(TE.FEATURES.values(), [])) if x in df.columns]
        prev = pd.read_csv(RESULTS / "predictions.csv")
        out_path = RESULTS / "predictions_longer.csv"
        done = pd.read_csv(out_path) if out_path.exists() else pd.DataFrame(columns=["split", "attempt_id", "model"])
        done = done[done["model"] == f"transformer-motion-{tag}"]
        new_rows = done.to_dict("records")
        sp = TE.splits(df, log)
        test_name = sp[0][0]
        judges = {k: {} for k in ("rules-learned", "cnn-pose", "transformer-motion", f"transformer-motion-{tag}")}
        fallback = {}
        for n, (name, tr_idx, te_idx) in enumerate(sp):
            write_status("longer", {"split": name, "done": n, "total": len(sp),
                                    "elapsed_min": round((time.time() - t_start) / 60)})
            if name in set(done["split"]):
                log(f"{name}: {tag} transformer already trained - reused")
            else:
                t0 = time.time()
                dff = AL.align(df, TE.FEATURES, df.index.isin(tr_idx))
                tr, te = df.loc[tr_idx][found.loc[tr_idx]], df.loc[te_idx]
                sc = with_retry(lambda: train_split(c, tr, te, seqs, feat_cols, args.passes, args.seeds,
                                                    dff.loc[tr_idx][found.loc[tr_idx]], dff.loc[te_idx]), log)
                new_rows += [{"split": name, "attempt_id": a, "model": f"transformer-motion-{tag}", "pred_no": bool(p >= 0.5),
                              "score": p, "pred_card": cc} for a, (p, cc) in sc.items()]
                pd.DataFrame(new_rows).to_csv(out_path, index=False)
                log(f"{name}: {tag} transformer trained on {int(len(tr))} lifts in {(time.time() - t0) / 60:.1f} min")
            rb = rule_book(df, tr_idx, te_idx, found)
            for a, (no, p, card, top) in rb.items():
                judges["rules-learned"][(name, a)] = (no, card)
                fallback[(name, a)] = top
        # usual-length judges from the last full evaluation; the long model from this run
        for model in ("cnn-pose", "transformer-motion"):
            g = prev[prev["model"] == model]
            judges[model] = {(s, a): (bool(p), cc) for s, a, p, cc in zip(g["split"], g["attempt_id"], g["pred_no"],
                                                                         g.get("pred_card", ["-"] * len(g)))}
        g = pd.DataFrame(new_rows)
        judges[f"transformer-motion-{tag}"] = {(s, a): (bool(p), cc) for s, a, p, cc in
                                               zip(g["split"], g["attempt_id"], g["pred_no"], g["pred_card"])}
        lift_of = df.set_index("attempt_id")["lift"].to_dict()
        long_ = judges[f"transformer-motion-{tag}"]
        judges["transformer-motion-long"] = {k: (long_[k] if lift_of.get(k[1]) in LONG_LIFTS and k in long_ else v)
                                             for k, v in judges["transformer-motion"].items()}
        # referee panels: rules + CNN + transformer (usual / long), majority of 3, cards as in train_eval
        for pname, tf_name in (("panel-3", "transformer-motion"), ("panel-3-long", "transformer-motion-long"),
                               (f"panel-3-{tag}", f"transformer-motion-{tag}")):
            keys = [k for k in judges[tf_name] if k in judges["rules-learned"] and k in judges["cnn-pose"]]
            votes = {j: {k: judges[src][k][0] for k in keys} for j, src in
                     (("rules-learned", "rules-learned"), ("cnn-pose", "cnn-pose"), ("transformer-motion", tf_name))}
            cards = {j: {k: judges[src][k][1] for k in keys} for j, src in
                     (("rules-learned", "rules-learned"), ("transformer-motion", tf_name))}
            pv = TE.panel_votes(keys, votes, cards, ("rules-learned", "cnn-pose", "transformer-motion"), (),
                                fallback=fallback, card_pref=TE.CARD_TRUST)
            judges[pname] = {k: (q["no"], q["card"] or "-") for k, q in zip(keys, pv)}
        lines = ["# The pose transformer trained longer, in the referee panel", "",
                 f"Tuned setting (trial {c['trial']}: {c['inputs']}, d={c['d']}, {c['layers']} layers) trained with {tag} the "
                 f"usual passes, {args.seeds} seed networks averaged, on the leave-one-competition-out splits of "
                 f"train_eval. transformer-motion-long = the {tag} model for {' and '.join(LONG_LIFTS)}, the usual one "
                 "for deadlift (chosen on dev in results/experiments.md). Dev = the folds of the other competitions "
                 f"(pooled), test = {test_name.replace('test: ', '')}. Balanced accuracy.", ""]
        lines += compare(df, judges, test_name, log)
        (RESULTS / "longer.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        log("results/longer.md written")
        if args.extra > 0:                     # dev only: does the trend go on?
            from .experiments import run as exp_run
            from .tune import Data, score

            write_status("longer", {"stage": f"dev point {args.extra:g}x", "elapsed_min": round((time.time() - t_start) / 60)})
            t0 = time.time()
            res = score(exp_run(Data(log), c, 1, passes_x=args.extra))
            msg = (f"dev only, 1 network per fold, {args.extra:g}x passes: AUC {res['auc']:.3f} (squat {res.get('auc_squat', float('nan')):.3f}, "
                   f"bench {res.get('auc_bench', float('nan')):.3f}, deadlift {res.get('auc_deadlift', float('nan')):.3f}), "
                   f"BA {res['ba']:.3f}, {(time.time() - t0) / 60:.0f} min - compare 1x / 3x / 10x in results/experiments.md")
            log(msg)
            with open(RESULTS / "longer.md", "a", encoding="utf-8") as fh:
                fh.write("\n## Even longer (dev only)\n\n" + msg + "\n")
        write_status("longer", {"stage": "done", "elapsed_min": round((time.time() - t_start) / 60)})
        log(f"finished after {(time.time() - t_start) / 3600:.1f} h - results/longer.md")
    except Exception as e:
        if "out of memory" in str(e).lower():
            g = gpu_free_gb()
            log(f"STOPPED: the GPU ran out of memory ({'%.1f of %.1f GB free' % g if g else 'no reading'}). Another "
                "program is probably using the GPU - close it (or restart the laptop) and run 7_longer.bat again; "
                "finished splits are kept.")
            return 1
        raise
    finally:
        keep_awake(False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
