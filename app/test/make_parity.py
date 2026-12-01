"""Python reference for the JavaScript port: phone mode (one shot, no decision-light timing).

    python app/test/make_parity.py <picks.json: [[stream, attempt id, lift, decision], ...]> <out.json>

Reads the YOLO pose files from $PLJ_DATA/pose (default ~/plj_data/pose)."""
import json, os, sys, warnings
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")
from plj import pose, lifter as lif, kinematics as kin, features as feat
POSE_DIR = Path(os.environ.get("PLJ_POSE_DIR", Path(os.environ.get("PLJ_DATA", Path.home() / "plj_data")) / "pose"))
PICKS, OUT = sys.argv[1], sys.argv[2]
picks = json.load(open(PICKS))
def clean(v):
    if isinstance(v, (np.floating, float)): return None if not np.isfinite(v) else float(v)
    if isinstance(v, (np.integer,)): return int(v)
    if isinstance(v, (np.bool_,)): return bool(v)
    if isinstance(v, np.ndarray): return [clean(x) for x in v.tolist()] if v.ndim == 1 else [clean(np.asarray(x)) for x in v]
    if isinstance(v, list): return [clean(x) for x in v]
    if isinstance(v, dict): return {k: clean(x) for k, x in v.items()}
    return v
out = []
for sid, aid, lift, dec in picks:
    d = pose.variant(pose.load(POSE_DIR / sid / f"{aid}.npz"), "upright")
    sel, _ = lif.select_lifter(d, lift)
    k, c, box = lif.lifter_arrays(d, sel)
    T = len(d["t"])
    sig = kin.make_signals(d["t"], k, c, [(0, T - 1)])
    guess, info = kin.classify_lift(sig)
    seg = kin.find_lift(sig, lift)
    rec = {"attempt_id": aid, "lift": lift, "decision": dec, "t": d["t"].tolist(), "kps": clean(k.reshape(T, 34)),
           "conf": clean(c), "sig_kps": clean(sig.kps.reshape(T, 34)), "unit": clean(sig.unit), "s": clean(sig.s),
           "L": clean(sig.L), "fs": float(sig.fs), "guess": guess, "guess_info": clean(info), "seg": clean(seg)}
    if seg is not None:
        rec["features"] = clean(feat.compute(sig, lift, seg))
        rec["X"] = clean(feat.sequence(sig, lift, seg).astype(np.float64))
    out.append(rec)
    print(aid, lift, "guess", guess, "seg", None if seg is None else (seg["start"], seg["key"], seg["top"], seg["end"]), "T", T)
json.dump(out, open(OUT, "w"))
print("KP order:", pose.KP)
