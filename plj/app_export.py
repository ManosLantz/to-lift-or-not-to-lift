"""Judges for the phone app (app/): the three panel judges trained on EVERY competition, saved as JSON.

    python -m plj.app_export [--out <dir>]

  rules.json        learned rule book (train_eval.RULES_LEARNED settings; a phone video is one session,
                    so its features are used as measured - no broadcast alignment)
  transformer.json  the tuned pose transformer (results/transformer_best.json), 3 seed networks
  cnn.json          the 1D CNN, one set of 5 seed networks per lift; BatchNorm folded into the convolutions
  fixtures.json     a few training sequences with the PyTorch outputs, for the JavaScript parity test
Weights are rounded to 6 significant digits (the JavaScript port matches PyTorch to ~1e-5).
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np

from . import align as AL
from . import rulebook as RB
from . import train_eval as TE
from . import transformer as TF
from .paths import Logger

LIFTS = TE.LIFTS


def _arr(t) -> dict:
    a = t.detach().cpu().numpy().astype(np.float64)
    return {"shape": list(a.shape), "data": [float(f"{v:.6g}") for v in a.ravel()]}


def transformer_nets(X, lifts, y, cards, cfg, seeds, log):
    tcfg = {k: v for k, v in cfg.items() if k in TF.DEFAULT_CFG}
    p, pc, models = TF.scores(X, lifts, y, X[:8], lifts[:8], seeds=seeds, epochs=None, cfg=tcfg, card_tr=cards,
                              return_cards=True, return_models=True, use_pose=cfg.get("inputs", "pose") != "img",
                              log=log)
    return models, tcfg


def cnn_nets(Xtr, ytr, seeds=5, epochs=150):
    """train_eval.cnn_scores, returning the trained networks (eval mode, CPU)."""
    import torch
    from torch import nn

    C = Xtr.shape[1]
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
    pos = max(1, int(ytr.sum()))
    neg = max(1, len(ytr) - pos)
    weight = torch.tensor([len(ytr) / (2 * neg), len(ytr) / (2 * pos)], dtype=torch.float32)
    models = []
    for seed in range(seeds):
        torch.manual_seed(seed)
        model = net()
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
                    xf[:, 0:24:2] *= -1
                    xb[flip] = xf
                xb = xb + 0.02 * torch.randn_like(xb)
                opt.zero_grad()
                lossf(model(xb), yb).backward()
                opt.step()
        models.append(model.eval())
    return models


def cnn_json(model) -> dict:
    """Conv1d + BatchNorm (eval) folded into one convolution per layer, then the linear layer."""
    layers = []
    mods = list(model)
    for ci, bi in ((0, 1), (4, 5), (8, 9)):
        conv, bn = mods[ci], mods[bi]
        g = (bn.weight / (bn.running_var + bn.eps).sqrt()).detach()
        w = conv.weight.detach() * g[:, None, None]
        b = (conv.bias.detach() - bn.running_mean) * g + bn.bias.detach()
        layers.append({"w": _arr(w), "b": _arr(b), "dilation": conv.dilation[0], "padding": conv.padding[0]})
    lin = mods[-1]
    return {"convs": layers, "fc_w": _arr(lin.weight), "fc_b": _arr(lin.bias)}


def main(argv=None) -> int:
    import torch

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(TE.RESULTS / "app"))
    ap.add_argument("--seeds", type=int, default=TE.SEEDS)
    args = ap.parse_args(argv)
    from pathlib import Path

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log = Logger("8_app_export")
    t0 = time.time()
    df, seqs = TE.load_data()
    found = df["found"].fillna(False).astype(bool)
    d = df[found & df["attempt_id"].isin(list(seqs)) & df["lift"].isin(LIFTS)].reset_index(drop=True)
    X = np.stack([seqs[a] for a in d["attempt_id"]]).astype(np.float32)
    lifts, y, cards = d["lift"].values, d["y"].values.astype(int), d["y_card"].values
    log(f"app judges: {len(d)} lifts ({int(y.sum())} no-lifts), sequences {X.shape}")

    # 1. learned rule book on every competition
    dfa = AL.align(df, TE.RULE_COLS, np.ones(len(df), bool)) if TE.RULES_LEARNED["align"] else df
    book = RB.fit(dfa[found].to_dict("records"), **TE.rule_book_args(df))
    (out / "rules.json").write_text(json.dumps({"settings": TE.RULES_LEARNED, "lifts": book}, default=float), encoding="utf-8")
    log("rule book saved")

    # 2. pose transformer, tuned setting
    best = json.loads((TE.RESULTS / "transformer_best.json").read_text(encoding="utf-8"))
    cfg = {**best["cfg"], "inputs": best.get("inputs", "pose")}
    torch.manual_seed(0)
    models, tcfg = transformer_nets(X, lifts, y, cards, cfg, args.seeds, log)
    nets = [{k: _arr(v) for k, v in m.state_dict().items()} for m in models]
    (out / "transformer.json").write_text(json.dumps({
        "cfg": tcfg, "inputs": cfg["inputs"], "trial": best.get("trial"), "T": int(X.shape[2]), "C": int(X.shape[1]),
        "limbs": TF.LIMBS, "lift_ids": TF.LIFT_IDS, "card_ids": TF.CARD_IDS, "n_joint_ch": TF.N_JOINT_CH, "nets": nets}),
        encoding="utf-8")
    log(f"transformer saved ({len(nets)} networks, {(time.time() - t0) / 60:.1f} min so far)")

    # 3. 1D CNN per lift
    cnn, cnn_models = {}, {}
    for lift in LIFTS:
        m = lifts == lift
        cnn_models[lift] = cnn_nets(X[m], y[m])
        cnn[lift] = [cnn_json(mm) for mm in cnn_models[lift]]
        log(f"cnn {lift}: {m.sum()} lifts, {len(cnn[lift])} networks")
    (out / "cnn.json").write_text(json.dumps({"C": int(X.shape[1]), "lifts": cnn}), encoding="utf-8")

    # 4. parity fixtures: 6 sequences (2 per lift) with every network's output
    idx = np.concatenate([np.where(lifts == l)[0][:2] for l in LIFTS])
    fx = []
    with torch.no_grad():
        xe = torch.tensor(np.transpose(X[idx], (0, 2, 1)))
        le = torch.tensor([TF.LIFT_IDS[l] for l in lifts[idx]])
        tf_out = []
        for mm in models:
            mm.eval()
            lg, cl = mm(xe, le, with_card=True)
            tf_out.append({"p": torch.sigmoid(lg).tolist(), "cards": torch.softmax(cl, -1).tolist() if cl is not None else None})
        cnn_p = [[float(torch.softmax(mm(torch.tensor(X[i:i + 1])), 1)[0, 1]) for mm in cnn_models[lifts[i]]]
                 for i in idx]
    for n, i in enumerate(idx):
        fx.append({"attempt_id": str(d["attempt_id"][i]), "lift": str(lifts[i]), "X": X[i].round(6).tolist(),
                   "transformer_p": [o["p"][n] for o in tf_out],
                   "transformer_cards": [o["cards"][n] for o in tf_out] if tf_out[0]["cards"] else None,
                   "cnn_p": cnn_p[n]})
    (out / "fixtures.json").write_text(json.dumps(fx), encoding="utf-8")
    log(f"app judges saved to {out} in {(time.time() - t0) / 60:.1f} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
