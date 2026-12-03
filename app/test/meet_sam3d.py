"""Squat depth from the meet camera with a 3D body model: SAM 3D Body (Meta, 2025; MHR mesh) on the frames around the
bottom of each squat (meet_depth_jobs.py), aimed at the lifter with a box around the pipeline's YOLO joints. In 3D the
thighs pointing at the camera are no longer foreshortened, so the hip can be compared with the knee as heights.

Per squat it saves <out>/npz/<id>.npz (the 70 MHR keypoints and the mesh, camera space, per frame) and appends one
line to <out>/features.jsonl with the depth measures, deepest frame per squat:
  margin_cam    hip below the knee, thigh lengths (+ = deeper), "up" = the camera's up
  margin_feet   the same, "up" = the normal of the plane through the feet (toes and heels) in that frame, so the
                camera's tilt does not matter (the feet are flat on the platform at the bottom)
meet_sam3d_eval.py compares them with the pipeline's YOLO depth_margin (AUC, depth red card vs good squat).

    python app/test/meet_sam3d.py --download <dir>                       # weights from Hugging Face (gated)
    python app/test/meet_sam3d.py --jobs <jobs.json> --ckpt <dir> --repo <sam-3d-body clone> --out <dir>
                                  [--first ids.json] [--all] [--limit N]
Without --all only the squats in --first are done (the 292 of the meet depth test); it resumes where it stopped.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
import time
from pathlib import Path

import numpy as np

HF_REPO = "facebook/sam-3d-body-vith"          # ViT-H, 631M parameters: fits a 6 GB GPU
HIP, KNEE, FEET = (9, 10), (11, 12), list(range(15, 21))   # MHR70: hips, knees, toes and heels


def download(dest: str) -> None:
    """The checkpoint (gated: request access on the model's Hugging Face page first), logging in if needed."""
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError

    dest = Path(dest)
    if (dest / "model.ckpt").exists() and (dest / "assets" / "mhr_model.pt").exists():
        print(f"weights already in {dest}")
        return
    for attempt in (1, 2):
        try:
            snapshot_download(repo_id=HF_REPO, local_dir=str(dest))
            print(f"weights saved in {dest}")
            return
        except (GatedRepoError, RepositoryNotFoundError) as e:
            if attempt == 2:
                sys.exit(f"No access to {HF_REPO} yet: request it on https://huggingface.co/{HF_REPO} with the same "
                         f"Hugging Face account as the token, wait for the e-mail, and run this again.\n({e})")
            print(f"Hugging Face says no access ({type(e).__name__}). Log in with a read token from "
                  "https://huggingface.co/settings/tokens (the account that requested access):")
            from huggingface_hub import login
            login()


def up_from_feet(kp: np.ndarray) -> np.ndarray | None:
    """Unit normal of the best plane through the six foot points, pointing from the feet towards the hips."""
    p = kp[FEET]
    c = p.mean(0)
    _, s, vt = np.linalg.svd(p - c)
    n = vt[-1]
    if s[1] < 1e-6:
        return None
    hips = kp[list(HIP)].mean(0)
    return n if np.dot(hips - c, n) > 0 else -n


def margins(kp: np.ndarray, up: np.ndarray) -> float:
    """Hip below the knee along `up`, in thigh lengths, both legs averaged (+ = deeper)."""
    out = []
    for h, k in zip(HIP, KNEE):
        thigh = np.linalg.norm(kp[h] - kp[k])
        if thigh > 1e-6:
            out.append((np.dot(kp[k], up) - np.dot(kp[h], up)) / thigh)
    return float(np.mean(out)) if out else float("nan")


def frame_features(kp: np.ndarray) -> dict:
    """kp: 70 x 3 MHR keypoints in camera space (x right, y down, z forward)."""
    feet = up_from_feet(kp)
    return {"margin_cam": margins(kp, np.array([0.0, -1.0, 0.0])),
            "margin_feet": margins(kp, feet) if feet is not None else float("nan"),
            "up_feet": feet.tolist() if feet is not None else None}


def bbox_from_kp(kp, W: int, H: int) -> np.ndarray:
    """A box around the lifter's YOLO joints (17 x [x, y, conf]), padded so the head and feet are inside."""
    pts = np.array([[p[0], p[1]] for p in kp if p[0] is not None and p[2] > 0.2], float)
    x0, y0 = pts.min(0)
    x1, y1 = pts.max(0)
    pad = 0.12 * max(x1 - x0, y1 - y0)
    return np.array([max(0, x0 - pad), max(0, y0 - 1.5 * pad), min(W - 1, x1 + pad), min(H - 1, y1 + pad)], float)


def read_frame(cap, t: float, W: int, H: int):
    """RGB frame at time t (s), at the size the joints were measured in."""
    import cv2

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * fps)))
    ok, bgr = cap.read()
    if not ok:
        return None
    if bgr.shape[1] != W or bgr.shape[0] != H:
        bgr = cv2.resize(bgr, (W, H), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def process(job: dict, estimator) -> dict | None:
    """SAM 3D Body on each frame of one squat; arrays for the .npz and the per-squat features."""
    import cv2

    cap = cv2.VideoCapture(job["clip"])
    if not cap.isOpened():
        return None
    keep = {"t": [], "i": [], "kp3d": [], "kp2d": [], "cam_t": [], "focal": [], "verts": [], "bbox": []}
    feats = []
    for f in job["frames"]:
        img = read_frame(cap, f["t"], job["W"], job["H"])
        if img is None:
            continue
        box = bbox_from_kp(f["kp"], job["W"], job["H"])
        with contextlib.redirect_stdout(io.StringIO()):          # the estimator prints on every call
            out = estimator.process_one_image(img, bboxes=box[None], inference_type="body")
        if not out:
            continue
        o = out[0]
        cam_t = np.asarray(o["pred_cam_t"], np.float32)
        kp3d = np.asarray(o["pred_keypoints_3d"], np.float32)[:70] + cam_t
        keep["t"].append(f["t"]); keep["i"].append(f["i"]); keep["kp3d"].append(kp3d)
        keep["kp2d"].append(np.asarray(o["pred_keypoints_2d"], np.float32)[:70])
        keep["cam_t"].append(cam_t); keep["focal"].append(float(np.asarray(o["focal_length"]).reshape(-1)[0]))
        keep["verts"].append((np.asarray(o["pred_vertices"], np.float32) + cam_t).astype(np.float16))
        keep["bbox"].append(box.astype(np.float32))
        feats.append(frame_features(kp3d))
    cap.release()
    if not feats:
        return None
    arrays = {k: np.asarray(v) for k, v in keep.items()}
    row = {"id": job["id"], "competition": job["competition"], "decision": job["decision"], "card": job["card"],
           "depth_margin": job["depth_margin"], "frames": len(feats)}
    for k in ("margin_cam", "margin_feet"):
        v = np.array([x[k] for x in feats], float)
        row[k] = float(np.nanmax(v)) if np.isfinite(v).any() else None
        row[k + "_frame"] = int(np.nanargmax(v)) if np.isfinite(v).any() else None
    row["up_feet"] = [x["up_feet"] for x in feats]
    return {"arrays": arrays, "row": row}


def load_estimator(ckpt: str, repo: str):
    sys.path.insert(0, str(Path(repo).resolve()))
    import torch
    from sam_3d_body import SAM3DBodyEstimator, load_sam_3d_body

    if not torch.cuda.is_available():
        sys.exit("SAM 3D Body needs the NVIDIA GPU (CUDA), and PyTorch does not see one.")
    ckpt = Path(ckpt)
    model, cfg = load_sam_3d_body(str(ckpt / "model.ckpt"), device=torch.device("cuda"),
                                  mhr_path=str(ckpt / "assets" / "mhr_model.pt"))
    with contextlib.redirect_stdout(io.StringIO()):
        est = SAM3DBodyEstimator(sam_3d_body_model=model, model_cfg=cfg)
    print(f"SAM 3D Body loaded on {torch.cuda.get_device_name(0)}")
    return est


def run(jobs: list, estimator, out: Path, first: list | None, do_all: bool, limit: int | None) -> int:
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
        res = process(job, estimator)
        if res is None:
            print(f"  {job['id']}: no frames read - skipped")
            continue
        np.savez_compressed(out / "npz" / f"{job['id']}.npz", **res["arrays"])
        with feats_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(res["row"]) + "\n")
        if n % 10 == 0 or n == len(todo):
            el = time.time() - t0
            print(f"  {n}/{len(todo)} squats, {el / n:.1f} s each, about {(len(todo) - n) * el / n / 60:.0f} min left",
                  flush=True)
    return len(todo)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--download", help="download the weights into this folder and stop")
    ap.add_argument("--jobs")
    ap.add_argument("--ckpt")
    ap.add_argument("--repo")
    ap.add_argument("--out")
    ap.add_argument("--first", help="JSON list of attempt ids to do first (the meet depth test's 292)")
    ap.add_argument("--all", action="store_true", help="also every other squat in --jobs")
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    if a.download:
        download(a.download)
        return
    jobs = json.loads(Path(a.jobs).read_text(encoding="utf-8"))
    first = json.loads(Path(a.first).read_text(encoding="utf-8")) if a.first else None
    if not first and not a.all:
        sys.exit("give --first ids.json, or --all")
    run(jobs, load_estimator(a.ckpt, a.repo), Path(a.out), first, a.all, a.limit)


if __name__ == "__main__":
    main()
