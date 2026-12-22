"""Squat depth from the meet camera with D-PoSE (Vasilikopoulos, Drosakis and Argyros, 2024, FORTH; arXiv 2410.04889,
github.com/nvasilik/D-PoSE), next to SAM 3D Body (meet_sam3d.py). D-PoSE estimates a 3D body (SMPL-X) from one image
of one person, and on the way it predicts a depth map of the body: how far each part is from the camera. From the
meet camera, in front of the lifter, that is the part a 2D skeleton cannot see (how far back the hips are).

Same squats, same frames and same box around the lifter as SAM 3D Body: the jobs of meet_depth_jobs.py
(results/sam3d/jobs_all.json). Per squat it saves <out>/npz/<id>.npz (the SMPL-X joints in camera space and in the
image, per frame) and one line in <out>/features.jsonl with the same measures as plj/depth3d.py (depth_3d: hip
below the knee in thigh lengths, "up" from the plane of the feet, deepest frame; knee_angle_3d: the smallest knee
angle), so meet_dpose_eval.py can compare the two models squat by squat.

    python app/test/meet_dpose.py --download <ckpt file>        # the authors' weights (Google Drive)
    python app/test/meet_dpose.py --jobs <jobs.json> --repo <D-PoSE clone> --ckpt <ckpt file> --smplx <dir with
                                  SMPLX_NEUTRAL.npz> --out <dir> [--first ids.json] [--all] [--limit N]
Without --all only the squats in --first are done (the 292 of the meet depth test); it resumes where it stopped.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from plj import depth3d as D3  # noqa: E402

DPOSE_COMMIT = "7cedf7435f8e4b07f6ea03afcbde8cd37ac2e5d4"     # github.com/nvasilik/D-PoSE, checked 18 Dec 2026
CKPT_GDRIVE = "1j1ruKg4Wvul8eGMM3KjDkrcjWTFXk6yN"               # paper_arxiv.ckpt, linked from the D-PoSE README
IMG_RES = 224
IMG_MEAN, IMG_STD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])
# SMPL-X joints as the smplx package orders them: 55 skeleton joints, nose, eyes, ears (55-59), then the feet
# (60-65: left big toe, small toe, heel, right big toe, small toe, heel)
S_SHOULDER, S_HIP, S_KNEE, S_ANKLE, S_FEET = (16, 17), (1, 2), (4, 5), (7, 8), list(range(60, 66))
KEEP_JOINTS = 66                                                  # skeleton, face points and feet


def to_mhr70(j: np.ndarray) -> np.ndarray:
    """SMPL-X joints (>= 66 x 3) placed at the MHR70 indices that plj/depth3d.py reads (shoulders 5-6, hips 9-10,
    knees 11-12, ankles 13-14, feet 15-20, left before right), the rest NaN, so both models are measured by the
    same code."""
    kp = np.full((70, 3), np.nan)
    kp[[5, 6]] = j[list(S_SHOULDER)]
    kp[[9, 10]] = j[list(S_HIP)]
    kp[[11, 12]] = j[list(S_KNEE)]
    kp[[13, 14]] = j[list(S_ANKLE)]
    kp[15:21] = j[S_FEET]
    return kp


def frame_features(j: np.ndarray) -> dict:
    """One frame's measures from SMPL-X joints in camera space (x right, y down, z forward)."""
    kp = to_mhr70(j)
    cam = []
    for h, k in ((9, 11), (10, 12)):
        thigh = np.linalg.norm(kp[h] - kp[k])
        if thigh > 1e-6:
            cam.append(float(kp[h][1] - kp[k][1]) / thigh)        # y down: hip lower than the knee = +
    return {"margin_feet": D3.frame_depth(kp), "margin_cam": float(np.mean(cam)) if cam else float("nan"),
            "knee_angle": D3.frame_knee_angle(kp)}


def download(dest: str) -> None:
    dest = Path(dest)
    if dest.exists() and dest.stat().st_size > 50e6:
        print(f"weights already in {dest}")
        return
    import gdown

    dest.parent.mkdir(parents=True, exist_ok=True)
    gdown.download(id=CKPT_GDRIVE, output=str(dest), quiet=False)
    if not dest.exists() or dest.stat().st_size < 50e6:
        sys.exit(f"The download of the D-PoSE weights did not finish. Download paper_arxiv.ckpt by hand from "
                 f"https://drive.google.com/file/d/{CKPT_GDRIVE}/view and save it as {dest}")
    print(f"weights saved in {dest}")


def torch_load(path: str, device):
    """The authors' Lightning checkpoint. Besides the weights it holds pickled training settings; if a class in them
    cannot be imported here (another Lightning version), a stand-in is used, since only the weights are needed."""
    import pickle
    import types

    import torch

    try:
        return torch.load(path, map_location=device, weights_only=False)
    except (ImportError, AttributeError):
        pass

    class Stub(dict):
        def __init__(self, *a, **k):
            super().__init__()

        def __setstate__(self, state):
            pass

    class Unpickler(pickle.Unpickler):
        def find_class(self, module, name):
            try:
                return super().find_class(module, name)
            except (ImportError, AttributeError):
                return Stub

    pm = types.SimpleNamespace(Unpickler=Unpickler, load=pickle.load, __name__="pickle")
    return torch.load(path, map_location=device, weights_only=False, pickle_module=pm)


def unzip_smplx(smplx_dir: str) -> bool:
    """SMPLX_NEUTRAL.npz in smplx_dir, taken out of a downloaded SMPL-X zip there if needed."""
    import shutil
    import zipfile

    d = Path(smplx_dir)
    target = d / "SMPLX_NEUTRAL.npz"
    if target.exists():
        return True
    for z in sorted(d.glob("*.zip")):
        with zipfile.ZipFile(z) as zf:
            names = [n for n in zf.namelist() if n.replace("\\", "/").split("/")[-1] == "SMPLX_NEUTRAL.npz"]
            if names:
                with zf.open(names[0]) as src, open(target, "wb") as dst:
                    shutil.copyfileobj(src, dst)
                print(f"SMPLX_NEUTRAL.npz taken out of {z.name}")
                return True
    return False


def fit_body_model(layer, sd: dict, device) -> None:
    """The SMPL-X body model the authors trained with. Its arrays are saved in the checkpoint (smpl.smplx.*), so they
    replace the ones read from SMPLX_NEUTRAL.npz, whichever SMPL-X release that file is (v1.0 has 10 shape
    components, v1.1 300; D-PoSE uses 11). Without them in the checkpoint, a v1.0 file gets an 11th, empty shape
    component (the 11th body shape number is then ignored; the pose, which the depth depends on, is not)."""
    import torch

    took = []
    for k, v in sd.items():
        name = k[len("smpl.smplx."):] if k.startswith("smpl.smplx.") else None
        if name and name in layer._buffers and layer._buffers[name] is not None:
            layer._buffers[name] = v.to(device=device, dtype=layer._buffers[name].dtype)
            took.append(name)
    if layer.shapedirs.shape[-1] < 11:
        pad = torch.zeros(*layer.shapedirs.shape[:-1], 11 - layer.shapedirs.shape[-1], dtype=layer.shapedirs.dtype,
                          device=layer.shapedirs.device)
        layer._buffers["shapedirs"] = torch.cat([layer.shapedirs, pad], -1)
        print(f"note: the body model has {layer.shapedirs.shape[-1] - pad.shape[-1]} shape components and the "
              "checkpoint none, an empty 11th was added")
    layer._num_betas = layer.shapedirs.shape[-1]                  # smplx keeps these counts behind read-only names
    if getattr(layer, "expr_dirs", None) is not None:
        layer._num_expression_coeffs = layer.expr_dirs.shape[-1]
    print(f"body model: {len(took)} SMPL-X arrays from the checkpoint" if took else
          "body model: SMPL-X arrays from SMPLX_NEUTRAL.npz (none in the checkpoint)")


def load_model(repo: str, ckpt: str, smplx_dir: str, device=None):
    """D-PoSE's network (train/models/hmr.py) with the authors' weights. Their demo also loads a person detector and
    a renderer; neither is needed here (the box comes from the pipeline's YOLO joints)."""
    import torch

    repo = Path(repo).resolve()
    sys.path.insert(0, str(repo))
    if not unzip_smplx(smplx_dir):
        sys.exit(f"SMPLX_NEUTRAL.npz is missing in {smplx_dir} (free sign-up on https://smpl-x.is.tue.mpg.de, "
                 "download the SMPL-X model, put the zip or SMPLX_NEUTRAL.npz there).")
    from train.core import config as C
    C.SMPLX_MODEL_DIR = str(smplx_dir)
    # The mean pose, shape and camera the regressor starts from are buffers saved in the checkpoint; the file D-PoSE
    # reads them from at build time (from the BEDLAM data) is replaced by a placeholder of the right shapes, and
    # the check below makes sure the checkpoint overwrote it.
    mean = Path(ckpt).with_name("mean_params_placeholder.npz")
    if not mean.exists():
        np.savez(mean, pose=np.tile(np.array([1, 0, 0, 1, 0, 0], np.float32), 24),
                 shape=np.zeros(10, np.float32), cam=np.array([0.9, 0, 0], np.float32))
    from train.models.head import refit_regressor as RR
    RR.SMPL_MEAN_PARAMS = str(mean)
    from train.models.hmr import HMR

    cfg = C.update_hparams(str(repo / "configs" / "dpose_conf.yaml"))
    cfg.TRAINING.PRETRAINED_CKPT = "scratch"         # the backbone's COCO start weights: the checkpoint has them all
    device = device or torch.device("cuda")
    model = HMR(backbone=cfg.MODEL.BACKBONE, img_res=cfg.DATASET.IMG_RES,
                pretrained_ckpt=cfg.TRAINING.PRETRAINED_CKPT, hparams=cfg).to(device)
    sd = torch_load(ckpt, device).get("state_dict")
    sd = {k[6:] if k.startswith("model.") else k: v for k, v in sd.items()}
    fit_body_model(model.smpl.smplx, sd, device)
    own = model.state_dict()
    use = {k: v for k, v in sd.items() if k in own and tuple(own[k].shape) == tuple(v.shape)}
    missing = [k for k in own if k not in use and not k.startswith("smpl.")]   # SMPL-X buffers come from the npz
    if missing:
        sys.exit(f"The checkpoint does not fit the network: {len(missing)} weights missing, e.g. {missing[:5]}")
    model.load_state_dict(use, strict=False)
    model.eval()
    print(f"D-PoSE loaded ({sum(p.numel() for p in model.parameters()) / 1e6:.1f} M parameters, "
          f"{len(use)} of {len(own)} tensors from the checkpoint)")
    return model


def square_box(kp, W: int, H: int):
    """Centre and side of the square box D-PoSE crops: around the box SAM 3D Body got (meet_sam3d.bbox_from_kp)."""
    pts = np.array([[p[0], p[1]] for p in kp if p[0] is not None and p[2] > 0.2], float)
    x0, y0 = pts.min(0)
    x1, y1 = pts.max(0)
    pad = 0.12 * max(x1 - x0, y1 - y0)
    x0, y0, x1, y1 = max(0, x0 - pad), max(0, y0 - 1.5 * pad), min(W - 1, x1 + pad), min(H - 1, y1 + pad)
    return (x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, y1 - y0)


def crop(img: np.ndarray, cx: float, cy: float, side: float, res: int = IMG_RES) -> np.ndarray:
    """A side x side square around (cx, cy), black outside the image, resized to res x res with skimage as D-PoSE's
    own crop does (values stay 0-255)."""
    from skimage.transform import resize

    s = max(int(round(side)), 2)
    x0, y0 = int(round(cx - s / 2)), int(round(cy - s / 2))
    out = np.zeros((s, s, 3), np.float64)
    H, W = img.shape[:2]
    ax0, ay0, ax1, ay1 = max(0, x0), max(0, y0), min(W, x0 + s), min(H, y0 + s)
    if ax1 > ax0 and ay1 > ay0:
        out[ay0 - y0:ay1 - y0, ax0 - x0:ax1 - x0] = img[ay0:ay1, ax0:ax1]
    return resize(out, (res, res))


def read_frame(cap, t: float, W: int, H: int):
    import cv2

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * fps)))
    ok, bgr = cap.read()
    if not ok:
        return None
    if bgr.shape[1] != W or bgr.shape[0] != H:
        bgr = cv2.resize(bgr, (W, H), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def process(job: dict, model) -> dict | None:
    """D-PoSE on every frame of one squat (one batch)."""
    import cv2
    import torch

    cap = cv2.VideoCapture(job["clip"])
    if not cap.isOpened():
        return None
    W, H = job["W"], job["H"]
    imgs, boxes, kept = [], [], []
    for f in job["frames"]:
        img = read_frame(cap, f["t"], W, H)
        if img is None:
            continue
        cx, cy, side = square_box(f["kp"], W, H)
        x = (crop(img, cx, cy, side) / 255.0 - IMG_MEAN) / IMG_STD
        imgs.append(x.transpose(2, 0, 1))
        boxes.append((cx, cy, side))
        kept.append(f)
    cap.release()
    if not kept:
        return None
    dev = next(model.parameters()).device
    n = len(kept)
    b = torch.tensor(boxes, dtype=torch.float32, device=dev)
    with torch.no_grad():
        out = model(torch.tensor(np.stack(imgs), dtype=torch.float32, device=dev),
                    bbox_center=b[:, :2], bbox_scale=b[:, 2] / 200.0,
                    img_w=torch.full((n,), float(W), device=dev), img_h=torch.full((n,), float(H), device=dev))
    out = out[0] if isinstance(out, tuple) else out
    cam_t = out["pred_cam_t"].float().cpu().numpy()
    kp3d = out["joints3d"][:, :KEEP_JOINTS].float().cpu().numpy() + cam_t[:, None]
    kp2d = out["joints2d"][:, :KEEP_JOINTS].float().cpu().numpy()
    feats = [frame_features(k) for k in kp3d]
    arrays = {"t": np.array([f["t"] for f in kept]), "i": np.array([f["i"] for f in kept]),
              "kp3d": kp3d.astype(np.float32), "kp2d": kp2d.astype(np.float32), "cam_t": cam_t.astype(np.float32),
              "bbox": np.array(boxes, np.float32)}
    row = {"id": job["id"], "competition": job["competition"], "decision": job["decision"], "card": job["card"],
           "depth_margin": job.get("depth_margin"), "frames": n,
           **D3.squat_features(np.stack([to_mhr70(k) for k in kp3d]))}
    for k in ("margin_cam", "margin_feet"):
        v = np.array([x[k] for x in feats], float)
        row[k] = float(np.nanmax(v)) if np.isfinite(v).any() else None
        row[k + "_frame"] = int(np.nanargmax(v)) if np.isfinite(v).any() else None
    for k in ("depth_3d", "knee_angle_3d"):
        row[k] = row[k] if np.isfinite(row[k]) else None
    return {"arrays": arrays, "row": row}


def run(jobs: list, model, out: Path, first: list | None, do_all: bool, limit: int | None) -> int:
    (out / "npz").mkdir(parents=True, exist_ok=True)
    feats_path = out / "features.jsonl"
    done = set()
    if feats_path.exists():
        done = {json.loads(ln)["id"] for ln in feats_path.read_text(encoding="utf-8").splitlines() if ln.strip()}
    order = {aid: n for n, aid in enumerate(first or [])}
    todo = [j for j in jobs if (do_all or j["id"] in order) and j["id"] not in done]
    todo.sort(key=lambda j: order.get(j["id"], len(order)))
    if limit:
        todo = todo[:limit]
    print(f"{len(done)} squats already done, {len(todo)} to do")
    t0 = time.time()
    for n, job in enumerate(todo, 1):
        res = process(job, model)
        if res is None:
            print(f"  {job['id']}: no frames read - skipped")
            continue
        np.savez_compressed(out / "npz" / f"{job['id']}.npz", **res["arrays"])
        with feats_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(res["row"]) + "\n")
        if n % 20 == 0 or n == len(todo):
            el = time.time() - t0
            print(f"  {n}/{len(todo)} squats, {el / n:.1f} s each, about {(len(todo) - n) * el / n / 60:.0f} min left",
                  flush=True)
    return len(todo)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--download", help="download the weights to this file and stop")
    ap.add_argument("--unzip-smplx", help="take SMPLX_NEUTRAL.npz out of a SMPL-X zip in this folder and stop")
    ap.add_argument("--jobs")
    ap.add_argument("--repo")
    ap.add_argument("--ckpt")
    ap.add_argument("--smplx")
    ap.add_argument("--out")
    ap.add_argument("--first", help="JSON list of attempt ids to do first (and only these without --all)")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    if a.download:
        download(a.download)
        return
    if a.unzip_smplx:
        sys.exit(0 if unzip_smplx(a.unzip_smplx) else 1)
    import torch

    if not torch.cuda.is_available():
        sys.exit("D-PoSE's code needs the NVIDIA GPU (CUDA), and PyTorch does not see one.")
    jobs = json.loads(Path(a.jobs).read_text(encoding="utf-8"))
    first = json.loads(Path(a.first).read_text(encoding="utf-8")) if a.first else None
    model = load_model(a.repo, a.ckpt, a.smplx)
    run(jobs, model, Path(a.out), first, a.all, a.limit)


if __name__ == "__main__":
    main()
