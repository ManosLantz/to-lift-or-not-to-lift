"""Random-weight judges in the app's JSON format + PyTorch outputs, to check the JavaScript forward passes
before the real (trained) judges are ready. Every parameter is perturbed so that nothing is trivially zero.

    python make_rand_judges.py <code dir> <parity_pipeline.json> <out dir>
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

code, pipe, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
sys.path.insert(0, str(code))
from plj import app_export as AE          # noqa: E402
from plj import transformer as TF         # noqa: E402

out.mkdir(parents=True, exist_ok=True)
torch.manual_seed(1)
rows = json.loads(pipe.read_text())
rows = [r for r in rows if r.get("X")]
X = np.array([r["X"] for r in rows], np.float32)          # N x C x T
lifts = [r["lift"] for r in rows]
N, C, T = X.shape

# transformer: the tuned setting, 2 networks
best = {"d": 32, "layers": 2, "heads": 4, "dropout": 0.2, "mlp_ratio": 4, "lr": 1e-3, "wd": 0.1, "batch": 16,
        "steps": 10, "feat_drop": 0.5, "img_drop": 0.5, "mirror": 0.5, "warp": 0.8, "scale": 0.2, "jitter": 0.01,
        "label_smooth": 0.0, "pool": "attn", "hop_bias": False, "card_aux": 0.3}
cfg = TF.make_cfg(best)
nets, tf_p, tf_c = [], [], []
for s in range(2):
    m = TF.build_model(C, 0, T, use_pose=True, cfg=cfg)
    with torch.no_grad():
        for p in m.parameters():
            p.add_(0.15 * torch.randn_like(p))
    sd = {k: AE._arr(v) for k, v in m.state_dict().items()}
    # load the rounded weights back, so PyTorch and JavaScript use the same numbers
    m.load_state_dict({k: torch.tensor(np.array(v["data"], np.float32).reshape(v["shape"])) for k, v in sd.items()})
    m.eval()
    with torch.no_grad():
        lg, cl = m(torch.tensor(np.transpose(X, (0, 2, 1))), torch.tensor([TF.LIFT_IDS[l] for l in lifts]), with_card=True)
    tf_p.append(torch.sigmoid(lg).tolist())
    tf_c.append(torch.softmax(cl, -1).tolist())
    nets.append(sd)
(out / "transformer.json").write_text(json.dumps({
    "cfg": {k: v for k, v in cfg.items() if k in TF.DEFAULT_CFG}, "inputs": "pose", "trial": None, "T": T, "C": C,
    "limbs": TF.LIMBS, "lift_ids": TF.LIFT_IDS, "card_ids": TF.CARD_IDS, "n_joint_ch": TF.N_JOINT_CH, "nets": nets}))

# CNN: 2 networks per lift, briefly trained on noise, BatchNorm statistics randomised
rng = np.random.default_rng(0)
cnn, cnn_models = {}, {}
for lift in ("squat", "bench", "deadlift"):
    ms = AE.cnn_nets(rng.normal(size=(64, C, T)).astype(np.float32), rng.integers(0, 2, 64), seeds=2, epochs=1)
    for mm in ms:
        with torch.no_grad():
            for mod in mm:
                if isinstance(mod, torch.nn.BatchNorm1d):
                    mod.running_mean.copy_(0.3 * torch.randn_like(mod.running_mean))
                    mod.running_var.copy_(0.5 + torch.rand_like(mod.running_var))
                    mod.weight.add_(0.2 * torch.randn_like(mod.weight))
                    mod.bias.add_(0.2 * torch.randn_like(mod.bias))
        mm.eval()
    cnn_models[lift] = ms
    cnn[lift] = [AE.cnn_json(mm) for mm in ms]
(out / "cnn.json").write_text(json.dumps({"C": C, "lifts": cnn}))

fx = []
with torch.no_grad():
    for n, r in enumerate(rows):
        cp = [float(torch.softmax(mm(torch.tensor(X[n:n + 1])), 1)[0, 1]) for mm in cnn_models[r["lift"]]]
        fx.append({"attempt_id": r["attempt_id"], "lift": r["lift"], "X": X[n].tolist(),
                   "transformer_p": [o[n] for o in tf_p], "transformer_cards": [o[n] for o in tf_c], "cnn_p": cp})
(out / "fixtures.json").write_text(json.dumps(fx))
print(f"{len(fx)} fixtures, transformer p range {np.min(tf_p):.3f}..{np.max(tf_p):.3f}, "
      f"cnn p range {min(min(f['cnn_p']) for f in fx):.3f}..{max(max(f['cnn_p']) for f in fx):.3f}")
