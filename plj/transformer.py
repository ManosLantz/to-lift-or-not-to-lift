"""Skeleton transformer judge: limbs as tokens, attention over the body and over time.

Input: the pose sequence of the lift from features.sequence (64 frames from the
start to the end of the lift; 12 joints relative to the hip in body units, the
lift signal, knee / hip / elbow angles, a validity mask).

Tokens. In every frame the model builds 13 tokens:
    12 limb tokens   shoulders, hips, left/right torso side, upper arms, forearms,
                     thighs, shins - each with its direction and length, the
                     position of its middle relative to the hip and its velocity
    1 frame token    lift signal, joint angles, validity
Learned embeddings say which limb a token is, which frame it is in and which
lift is being judged.

Blocks (divided space-time attention, as in TimeSformer, on a skeleton):
    space   the 13 tokens of one frame attend to each other; a learned bias per
            head and per distance between limbs on the skeleton (sharing a joint
            = 1 hop) tells the model how the body is connected
    time    every limb attends to itself across the 64 frames of the lift
    MLP
Read-out: average over limbs and frames (+ optionally an embedding of the
measured features of the attempt) -> P(no lift).

CNN-transformer hybrid (n_img > 0): every frame gets one more token, the ResNet-18
description of the lifter crop at that moment (plj/appearance.py), so the space
attention mixes what the skeleton does with what the camera sees (bar, plates,
bench, spotters). Without the skeleton (use_pose=False) the model is a plain
CNN + temporal transformer on the images - the appearance-only baseline.

One model is shared by squat, bench and deadlift (a few hundred lifts each are
few for a transformer). Training: class-balanced loss inside each lift,
augmentation that does not change the referees' decision (left/right mirror,
time warping, body-size scale, joint jitter), several random seeds averaged.
"""

from __future__ import annotations

import numpy as np

LIFT_IDS = {"squat": 0, "bench": 1, "deadlift": 2}
N_JOINT_CH = 24          # 12 joints x (x, y) in the sequence channels
# joints in features.SEQ_JOINTS order: 0 l_sh 1 r_sh 2 l_el 3 r_el 4 l_wr 5 r_wr 6 l_hip 7 r_hip 8 l_kn 9 r_kn 10 l_an 11 r_an
LIMBS = [(0, 1), (6, 7), (0, 6), (1, 7), (0, 2), (1, 3), (2, 4), (3, 5), (6, 8), (7, 9), (8, 10), (9, 11)]
LIMB_NAMES = ["shoulders", "hips", "torso L", "torso R", "upper arm L", "upper arm R", "forearm L", "forearm R",
              "thigh L", "thigh R", "shin L", "shin R"]


def limb_hops() -> np.ndarray:
    """(13, 13) skeleton distance between tokens: limbs sharing a joint are 1 hop apart;
    the frame token gets its own index (max hop + 1)."""
    n = len(LIMBS)
    adj = np.zeros((n, n), bool)
    for i, a in enumerate(LIMBS):
        for j, b in enumerate(LIMBS):
            adj[i, j] = i != j and bool(set(a) & set(b))
    hop = np.full((n, n), n, int)
    for s in range(n):
        hop[s, s] = 0
        frontier, d = [s], 0
        while frontier:
            d += 1
            nxt = [j for i in frontier for j in np.where(adj[i])[0] if hop[s, j] > d]
            for j in nxt:
                hop[s, j] = d
            frontier = nxt
    special = hop.max() + 1
    out = np.full((n + 1, n + 1), special, int)
    out[:n, :n] = hop
    out[n, n] = 0
    return out


def token_hops(use_pose: bool = True, use_img: bool = False) -> np.ndarray:
    """Skeleton distance matrix of the tokens of one frame: the 13 skeleton tokens
    (limb_hops) and/or the image token, which gets an index of its own."""
    h = limb_hops() if use_pose else np.zeros((0, 0), int)
    if use_img:
        n = len(h)
        out = np.full((n + 1, n + 1), (int(h.max()) + 1) if n else 1, int)
        out[:n, :n] = h
        out[n, n] = 0
        h = out
    return h


def mirror_permutation(C: int) -> list[int]:
    """Channel order of the left/right mirrored sequence (joints come in l, r pairs)."""
    perm = []
    for j in range(0, N_JOINT_CH, 4):
        perm += [j + 2, j + 3, j, j + 1]
    return perm + list(range(N_JOINT_CH, C))


def standardise(F_tr: np.ndarray, F_te: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Feature matrix -> [standardised values with NaN = 0, missing flags]."""
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)         # columns that are all NaN in training
        mu = np.nanmean(F_tr, axis=0)
        sd = np.nanstd(F_tr, axis=0)
    mu = np.where(np.isfinite(mu), mu, 0.0)
    sd = np.where(np.isfinite(sd) & (sd > 1e-9), sd, 1.0)

    def f(F):
        Z = (F - mu) / sd
        miss = ~np.isfinite(Z)
        return np.concatenate([np.where(miss, 0.0, np.clip(Z, -5, 5)), miss.astype(float)], axis=1)

    return f(F_tr).astype(np.float32), f(F_te).astype(np.float32)


# Hyper-parameters of the transformer judges; plj/tune.py searches over them and writes the
# winner to results/transformer_best.json, which train_eval then uses.
DEFAULT_CFG = {
    "d": 48, "heads": 4, "layers": 2, "dropout": 0.1, "mlp_ratio": 2,
    "lr": 5e-4, "wd": 0.05, "batch": 32, "steps": 4000,
    "feat_drop": 0.3, "img_drop": 0.2,                     # whole input stream dropped in training
    "mirror": 0.5, "warp": 0.5, "scale": 0.2, "jitter": 0.02,   # augmentation
    "label_smooth": 0.0, "pool": "mean", "hop_bias": True,
    "card_aux": 0.0,          # weight of the second output: which card (good / red / blue / yellow)
    # phone app (plj.app_export): robustness to the phone's camera angle and to arms not on a bar. Off for the
    # report's judges. view: share of squat / deadlift sequences re-seen from a random camera yaw (view_augment);
    # drop_arms: lifts whose elbow and wrist channels (and the elbow angle) are zeroed in training and use.
    "view": 0.0, "view_theta0": 30.0, "drop_arms": [],
}
ARM_CH = list(range(4, 12)) + [N_JOINT_CH + 3]   # elbows and wrists (x, y), the elbow angle
CARD_IDS = {"good": 0, "red": 1, "blue": 2, "yellow": 3}


def make_cfg(cfg: dict | None = None, **kw) -> dict:
    out = dict(DEFAULT_CFG)
    out.update(cfg or {})
    out.update({k: v for k, v in kw.items() if v is not None})
    return out


def build_model(c_in: int, n_feat: int, T: int, d: int = 48, heads: int = 4, layers: int = 2,
                dropout: float = 0.1, n_img: int = 0, use_pose: bool = True, cfg: dict | None = None):
    import torch
    import torch.nn.functional as Fn
    from torch import nn

    if cfg is not None:
        d, heads, layers, dropout = int(cfg["d"]), int(cfg["heads"]), int(cfg["layers"]), float(cfg["dropout"])
    mlp_ratio = int(cfg["mlp_ratio"]) if cfg else 2
    pool = cfg["pool"] if cfg else "mean"
    use_hop = bool(cfg["hop_bias"]) if cfg else True
    n_cards = len(CARD_IDS) if cfg and float(cfg.get("card_aux", 0)) > 0 else 0

    hops = torch.tensor(token_hops(use_pose, n_img > 0), dtype=torch.long)
    n_tok = hops.shape[0]
    ia = torch.tensor([a for a, _ in LIMBS])
    ib = torch.tensor([b for _, b in LIMBS])

    class Attention(nn.Module):
        def __init__(self):
            super().__init__()
            self.qkv = nn.Linear(d, 3 * d)
            self.out = nn.Linear(d, d)

        def forward(self, x, bias=None):
            N, L, _ = x.shape
            q, k, v = self.qkv(x).reshape(N, L, 3, heads, d // heads).permute(2, 0, 3, 1, 4)
            o = Fn.scaled_dot_product_attention(q, k, v, attn_mask=None if bias is None else bias.to(q.dtype),
                                                dropout_p=dropout if self.training else 0.0)
            return self.out(o.transpose(1, 2).reshape(N, L, d))

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm_s, self.attn_s = nn.LayerNorm(d), Attention()
            self.norm_t, self.attn_t = nn.LayerNorm(d), Attention()
            self.norm_m = nn.LayerNorm(d)
            self.mlp = nn.Sequential(nn.Linear(d, mlp_ratio * d), nn.GELU(), nn.Dropout(dropout),
                                     nn.Linear(mlp_ratio * d, d))
            self.hop_bias = nn.Embedding(int(hops.max()) + 1, heads)
            nn.init.zeros_(self.hop_bias.weight)
            self.register_buffer("hops", hops, persistent=False)

        def forward(self, x):                                   # x (B, T, S, d)
            B, T_, S, _ = x.shape
            bias = self.hop_bias(self.hops).permute(2, 0, 1)[None] if use_hop else None   # (1, heads, S, S)
            h = self.norm_s(x).reshape(B * T_, S, d)
            x = x + self.attn_s(h, bias).reshape(B, T_, S, d)               # limbs of one frame
            h = self.norm_t(x).permute(0, 2, 1, 3).reshape(B * S, T_, d)
            x = x + self.attn_t(h).reshape(B, S, T_, d).permute(0, 2, 1, 3)  # one limb over time
            return x + self.mlp(self.norm_m(x))

    class SkeletonTransformer(nn.Module):
        def __init__(self):
            super().__init__()
            self.use_pose = use_pose
            self.limb_in = nn.Linear(7, d) if use_pose else None
            self.frame_in = nn.Linear(c_in - N_JOINT_CH, d) if use_pose else None
            # image token: the 512-d CNN description of the lifter crop, squeezed to d
            self.img_in = (nn.Sequential(nn.LayerNorm(n_img), nn.Dropout(0.2), nn.Linear(n_img, d))
                           if n_img else None)
            self.token_emb = nn.Parameter(torch.zeros(1, 1, n_tok, d))
            self.time_emb = nn.Parameter(torch.zeros(1, T, 1, d))
            nn.init.trunc_normal_(self.token_emb, std=0.02)
            nn.init.trunc_normal_(self.time_emb, std=0.02)
            self.lift = nn.Embedding(len(LIFT_IDS), d)
            self.feat = nn.Sequential(nn.Linear(n_feat, d), nn.GELU(), nn.Linear(d, d)) if n_feat else None
            self.blocks = nn.ModuleList([Block() for _ in range(layers)])
            self.norm = nn.LayerNorm(d)
            self.query = nn.Parameter(torch.zeros(1, 1, d)) if pool == "attn" else None   # attention pooling
            self.head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Dropout(dropout), nn.Linear(d, 1))
            # multi-task: the card (failed lift vs. technical fault) from the same summary vector
            self.card_head = nn.Linear(d, n_cards) if n_cards else None
            self.register_buffer("ia", ia, persistent=False)
            self.register_buffer("ib", ib, persistent=False)

        def tokens(self, x, img=None, img_on=None):             # x (B, T, C), img (B, T, n_img)
            B, T_, _ = x.shape
            parts = []
            if self.use_pose:
                J = x[..., :N_JOINT_CH].reshape(B, T_, 12, 2)
                a, b = J[:, :, self.ia], J[:, :, self.ib]
                vec = b - a
                length = vec.norm(dim=-1, keepdim=True)
                mid = (a + b) / 2
                vel = torch.cat([torch.zeros_like(mid[:, :1]), mid[:, 1:] - mid[:, :-1]], dim=1) * T_ / 8
                parts.append(self.limb_in(torch.cat([vec, length, mid, vel], dim=-1)))    # (B, T, 12, d)
                parts.append(self.frame_in(x[..., N_JOINT_CH:])[:, :, None])               # (B, T, 1, d)
            if self.img_in is not None:
                im = self.img_in(img)
                if img_on is not None:                           # whole image stream dropped (training)
                    im = im * img_on[:, None, None]
                parts.append(im[:, :, None])                                                # (B, T, 1, d)
            return torch.cat(parts, dim=2)

        def forward(self, x, lift, feat=None, feat_on=None, img=None, img_on=None, with_card=False):
            h = (self.tokens(x, img, img_on) + self.token_emb + self.time_emb[:, :x.shape[1]]
                 + self.lift(lift)[:, None, None])
            for blk in self.blocks:
                h = blk(h)
            h = self.norm(h)
            if self.query is not None:                           # which frames and limbs matter
                flat = h.reshape(h.shape[0], -1, h.shape[-1])
                a = torch.softmax((flat * self.query).sum(-1) / flat.shape[-1] ** 0.5, dim=1)
                g = (a[..., None] * flat).sum(1)
            else:
                g = h.mean(dim=(1, 2))
            if self.feat is not None and feat is not None:
                fe = self.feat(feat)
                g = g + (fe * feat_on[:, None] if feat_on is not None else fe)
            logit = self.head(g).squeeze(-1)
            if with_card:
                return logit, (self.card_head(g) if self.card_head is not None else None)
            return logit

    return SkeletonTransformer()


def view_augment(xb, gen, p: float, theta0: float = 30.0, mask=None):
    """Camera-angle augmentation of pose sequences xb (B, T, C), C as features.sequence. A left/right joint pair seen
    from yaw theta0 has x_l = f sin + w cos, x_r = f sin - w cos (f: the forward offset they share, w: half their
    lateral spread); seen from theta ~ U(0, 90 deg) the shared part scales by sin(theta) / sin(theta0) and the
    opposite part by cos(theta) / cos(theta0), y unchanged: front views to side views, where the hips overlap and
    the knees go forward. The knee, hip and elbow angles are recomputed from the new joints. A share p of the
    sequences (mask: which may be re-seen, e.g. not a lying bench lifter) is changed. Returns a new tensor."""
    import math

    import torch

    pick = torch.rand(xb.shape[0], generator=gen) < p
    if mask is not None:
        pick = pick & mask
    if not bool(pick.any()):
        return xb
    xb = xb.clone()
    x = xb[pick]
    th = torch.rand(x.shape[0], generator=gen) * (math.pi / 2)
    t0 = math.radians(theta0)
    km = (torch.sin(th) / math.sin(t0))[:, None]
    kd = (torch.cos(th) / math.cos(t0))[:, None]
    for j in range(0, N_JOINT_CH, 4):                     # channels (l_x, l_y, r_x, r_y) of each pair
        m, d = (x[:, :, j] + x[:, :, j + 2]) / 2, (x[:, :, j] - x[:, :, j + 2]) / 2
        x[:, :, j], x[:, :, j + 2] = m * km + d * kd, m * km - d * kd
    J = torch.stack([x[:, :, 0:N_JOINT_CH:2], x[:, :, 1:N_JOINT_CH:2]], dim=-1)   # (n, T, 12 joints, 2)

    def side(a, b, c):                                     # mean of the left and right angle at b, degrees
        out = 0
        for o in (0, 1):
            u, v = J[:, :, a + o] - J[:, :, b + o], J[:, :, c + o] - J[:, :, b + o]
            cos = (u * v).sum(-1) / (u.norm(dim=-1) * v.norm(dim=-1)).clamp(min=1e-6)
            out = out + torch.rad2deg(torch.acos(cos.clamp(-1, 1))) / 2
        return out

    x[:, :, N_JOINT_CH + 1] = side(6, 8, 10) / 180        # knee: hip, knee, ankle
    x[:, :, N_JOINT_CH + 2] = side(0, 6, 8) / 180         # hip: shoulder, hip, knee
    x[:, :, N_JOINT_CH + 3] = side(0, 2, 4) / 180         # elbow: shoulder, elbow, wrist
    xb[pick] = x
    return xb


def drop_arms(xb, mask):
    """Zero the arm channels (elbows, wrists, elbow angle) of the sequences in mask; xb (B, T, C). In place."""
    if mask is not None and bool(mask.any()):
        sub = xb[mask]
        sub[:, :, ARM_CH] = 0
        xb[mask] = sub
    return xb


def _lift_mask(lifts, names):
    import torch

    if isinstance(names, str):                             # read back from a tuning trials table: "['squat']"
        names = names.replace("[", " ").replace("]", " ").replace("'", " ").replace('"', " ").replace(",", " ").split()
    ids = [LIFT_IDS[n] for n in (names or []) if n in LIFT_IDS]
    if lifts is None or not ids:
        return None
    return torch.isin(lifts.cpu(), torch.tensor(ids))


def _augment(xb, perm, gen, img=None, cfg: dict | None = None, lifts=None):
    """xb (B, T, C) -> augmented copy: mirror, time warp, scale, jitter.
    img (B, T, 2, n_img): CNN features of the crops and of the mirrored crops; the image
    stream is mirrored and re-timed together with the pose. Returns (xb, img (B, T, n_img) or None)."""
    import torch

    cfg = cfg or DEFAULT_CFG
    B, T, C = xb.shape
    xb = xb.clone()
    flip = torch.rand(B, generator=gen) < float(cfg["mirror"])
    if flip.any():
        xf = xb[flip][:, :, perm]
        xf[:, :, 0:N_JOINT_CH:2] *= -1                         # mirror the x coordinates
        xb[flip] = xf
    if img is not None:
        img = torch.where(flip[:, None, None], img[:, :, 1], img[:, :, 0]).float()
    # time warp: a random monotone re-timing of the lift, same start and end
    gamma = torch.exp((torch.rand(B, generator=gen) - 0.5) * float(cfg["warp"]))   # 0.78 .. 1.28 at 0.5
    src = torch.linspace(0, 1, T)[None, :] ** gamma[:, None] * (T - 1)     # (B, T)
    lo = src.floor().long().clamp(0, T - 1)
    hi = (lo + 1).clamp(0, T - 1)
    w = (src - lo.float())[..., None]
    xb = torch.gather(xb, 1, lo[..., None].expand(-1, -1, C)) * (1 - w) + \
        torch.gather(xb, 1, hi[..., None].expand(-1, -1, C)) * w
    if img is not None:
        D = img.shape[-1]
        img = torch.gather(img, 1, lo[..., None].expand(-1, -1, D)) * (1 - w) + \
            torch.gather(img, 1, hi[..., None].expand(-1, -1, D)) * w
    if float(cfg.get("view", 0.0)) > 0 and lifts is not None:      # phone app: a random camera angle
        xb = view_augment(xb, gen, float(cfg["view"]), float(cfg.get("view_theta0", 30.0)),
                          _lift_mask(lifts, ["squat", "deadlift"]))
    scale = 1.0 + (torch.rand(B, 1, 1, generator=gen) - 0.5) * float(cfg["scale"])   # +-10 % body size at 0.2
    xb[:, :, :N_JOINT_CH + 1] = xb[:, :, :N_JOINT_CH + 1] * scale
    xb[:, :, :N_JOINT_CH] += float(cfg["jitter"]) * torch.randn(B, T, N_JOINT_CH, generator=gen)
    drop_arms(xb, _lift_mask(lifts, cfg.get("drop_arms")))
    return xb, img


def scores(X_tr: np.ndarray, lift_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, lift_te: np.ndarray,
           F_tr: np.ndarray | None = None, F_te: np.ndarray | None = None, seeds: int = 5, epochs: int | None = 120,
           batch: int = 32, lr: float = 5e-4, log=None, return_models: bool = False,
           I_tr: np.ndarray | None = None, I_te: np.ndarray | None = None, use_pose: bool = True,
           cfg: dict | None = None, seed0: int = 0, card_tr: np.ndarray | None = None,
           return_cards: bool = False, out_seeds: dict | None = None):
    """P(no lift) for the test sequences. X: (N, C, T) from features.sequence; lift: names.
    I: (N, T, 2, n_img) CNN features of the lifter crops (and mirrored crops), or None.
    cfg: hyper-parameters (DEFAULT_CFG keys); explicit batch / lr arguments win over it
    only when cfg is not given. card_tr: card names of the training lifts (good / red / blue /
    yellow) for the card output (cfg["card_aux"] > 0); return_cards adds P(card) for the test lifts.
    out_seeds: if a dict, out_seeds["p"] = (seeds, N_test) P(no lift) of each seed's network."""
    import torch

    cfg = make_cfg(cfg) if cfg is not None else make_cfg(batch=batch, lr=lr)
    batch, lr = int(cfg["batch"]), float(cfg["lr"])

    if len(set(np.asarray(y_tr).tolist())) < 2:
        p = np.full(len(X_te), float(np.mean(y_tr)))
        if out_seeds is not None:
            out_seeds["p"] = np.tile(p, (seeds, 1))
        if return_cards:
            return (p, None, []) if return_models else (p, None)
        return (p, []) if return_models else p
    card_w = float(cfg.get("card_aux", 0.0)) if card_tr is not None else 0.0
    if card_w <= 0:
        cfg = {**cfg, "card_aux": 0.0}
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    xt = torch.tensor(np.transpose(X_tr, (0, 2, 1)), dtype=torch.float32)
    xe = torch.tensor(np.transpose(X_te, (0, 2, 1)), dtype=torch.float32)
    lt = torch.tensor([LIFT_IDS[l] for l in lift_tr], dtype=torch.long)
    le = torch.tensor([LIFT_IDS[l] for l in lift_te], dtype=torch.long)
    drop_arms(xe, _lift_mask(le, cfg.get("drop_arms")))          # phone app: arms not used for these lifts
    xe, le = xe.to(dev), le.to(dev)
    yt = torch.tensor(np.asarray(y_tr, float), dtype=torch.float32)
    n_feat = 0
    if F_tr is not None:
        Ftr, Fte = standardise(F_tr, F_te)
        ft, fe = torch.tensor(Ftr), torch.tensor(Fte).to(dev)
        n_feat = Ftr.shape[1]
    # class-balanced weights inside each lift
    wt = torch.ones(len(yt))
    for l in range(len(LIFT_IDS)):
        m = lt == l
        pos = float(yt[m].sum())
        neg = float(m.sum()) - pos
        if pos > 0 and neg > 0:
            wt[m & (yt == 1)] = (pos + neg) / (2 * pos)
            wt[m & (yt == 0)] = (pos + neg) / (2 * neg)
    if card_w > 0:                         # card labels; unknown cards of no-lifts count as yellow
        ct = torch.tensor([CARD_IDS.get(str(c), 0 if y == 0 else 3) for c, y in zip(card_tr, y_tr)], dtype=torch.long)
        cnt = torch.bincount(ct, minlength=len(CARD_IDS)).float()
        card_cw = (cnt.sum() / (len(CARD_IDS) * cnt.clamp(min=1))).clamp(max=10.0)   # rare cards count more
    n_img = 0
    if I_tr is not None:
        it = torch.tensor(np.asarray(I_tr, np.float16))                  # stays on the CPU (large)
        ie = torch.tensor(np.asarray(I_te, np.float16)[:, :, 0]).float().to(dev)
        n_img = it.shape[-1]
    T, C = xt.shape[1], xt.shape[2]
    perm = mirror_permutation(C)
    probs, models, card_probs = [], [], []
    n = len(xt)
    if epochs is None:                    # cfg["steps"] optimiser steps, 40..120 passes over the data
        epochs = int(np.clip(float(cfg["steps"]) / ((n + batch - 1) // batch), 40, 120))
    steps = epochs * ((n + batch - 1) // batch)
    smooth = float(cfg["label_smooth"])
    amp = dev == "cuda"
    scaler = torch.amp.GradScaler("cuda") if amp else None
    for seed in range(seed0, seed0 + seeds):
        torch.manual_seed(seed)
        gen = torch.Generator().manual_seed(seed)
        model = build_model(C, n_feat, T, n_img=n_img, use_pose=use_pose, cfg=cfg).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=float(cfg["wd"]))
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
        for ep in range(epochs):
            model.train()
            order = torch.randperm(n, generator=gen)
            for b in range(0, n, batch):
                i = order[b:b + batch]
                xb, ib = _augment(xt[i], perm, gen, it[i] if n_img else None, cfg, lifts=lt[i])
                xb = xb.to(dev)
                args = {}
                if n_feat:
                    args = {"feat": ft[i].to(dev),
                            "feat_on": (torch.rand(len(i), generator=gen) >= float(cfg["feat_drop"])).float().to(dev)}
                if n_img:
                    args["img"] = ib.to(dev)
                    if use_pose:                                 # hybrid: sometimes judge from the pose alone
                        args["img_on"] = (torch.rand(len(i), generator=gen) >= float(cfg["img_drop"])).float().to(dev)
                target = yt[i].to(dev) * (1 - smooth) + 0.5 * smooth
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
                    logit, card_logit = model(xb, lt[i].to(dev), with_card=True, **args)
                loss = (torch.nn.functional.binary_cross_entropy_with_logits(logit.float(), target, reduction="none")
                        * wt[i].to(dev)).mean()
                if card_w > 0:
                    loss = loss + card_w * torch.nn.functional.cross_entropy(
                        card_logit.float(), ct[i].to(dev), weight=card_cw.to(dev))
                opt.zero_grad()
                if amp:
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(opt)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                sched.step()
        model.eval()
        with torch.no_grad():                      # in chunks: a test competition can have 1000+ lifts
            out, outc = [], []
            for c in range(0, len(xe), 256):
                sl = slice(c, c + 256)
                args = {"feat": fe[sl]} if n_feat else {}
                if n_img:
                    args["img"] = ie[sl]
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
                    logit, card_logit = model(xe[sl], le[sl], with_card=True, **args)
                out.append(torch.sigmoid(logit.float()).cpu().numpy())
                if card_logit is not None:
                    outc.append(torch.softmax(card_logit.float(), dim=-1).cpu().numpy())
            probs.append(np.concatenate(out) if out else np.zeros(0))
            if outc:
                card_probs.append(np.concatenate(outc))
        if return_models:
            models.append(model.cpu())
        if log:
            log(f"   transformer seed {seed + 1 - seed0}/{seeds} done")
    p = np.mean(probs, axis=0)
    if out_seeds is not None:
        out_seeds["p"] = np.stack(probs)
    if return_cards:
        pc = np.mean(card_probs, axis=0) if card_probs else None
        return (p, pc, models) if return_models else (p, pc)
    return (p, models) if return_models else p


def limb_attention(model, X: np.ndarray, lift: list[str]) -> np.ndarray:
    """Attention each limb receives from the other tokens of its frame in the last block's
    spatial attention (mean over heads and queries): (N, T, 12). For figures."""
    import torch

    model.eval()
    blk = model.blocks[-1]
    captured = {}
    h = blk.norm_s.register_forward_hook(lambda m, i, o: captured.__setitem__("h", o))
    try:
        res = []
        for c in range(0, len(X), 128):
            x = torch.tensor(np.transpose(X[c:c + 128], (0, 2, 1)), dtype=torch.float32)
            lt = torch.tensor([LIFT_IDS[l] for l in lift[c:c + 128]], dtype=torch.long)
            with torch.no_grad():
                model(x, lt)
                hh = captured["h"]                               # (B, T, S, d) normalised input to space attention
                B, T, S, d = hh.shape
                a = blk.attn_s
                heads = blk.hop_bias.weight.shape[1]
                q, k, _ = a.qkv(hh.reshape(B * T, S, d)).reshape(B * T, S, 3, heads, d // heads).permute(2, 0, 3, 1, 4)
                bias = blk.hop_bias(blk.hops).permute(2, 0, 1)[None]
                att = torch.softmax(q @ k.transpose(-1, -2) / (d // heads) ** 0.5 + bias, dim=-1)   # (BT, H, S, S)
                received = att.mean(dim=1).mean(dim=1)[:, :len(LIMBS)]                             # attention each limb gets
                res.append(received.reshape(B, T, len(LIMBS)).numpy())
        return np.concatenate(res)
    finally:
        h.remove()
