"""2D pose of everyone in an attempt clip, tracked over time.

Backend: Ultralytics YOLO pose (one-stage person detection + 17 COCO keypoints)
on the GPU when available. Pose models are trained on mostly upright people and
miss a bench presser seen from behind the head (the body is upside down in the
image), so every frame is also processed rotated by 180 degrees and the two sets
of detections are merged joint by joint; both the upright and the merged version
are saved (see variant()). Identities come from a simple IoU
tracker (the people on the platform barely move). Results per clip are saved as
compressed .npz:

    t          (T,)            time of each processed frame in the clip [s]
    ids        (T, P)          track id per detected person (-1 = untracked / padding)
    boxes      (T, P, 4)       xyxy pixels (NaN = padding)
    box_conf   (T, P)
    kps        (T, P, 17, 2)   keypoint xy pixels
    kps_conf   (T, P, 17)
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .paths import DATA_DIR

MODEL_DIR = DATA_DIR / "models"
DEFAULT_WEIGHTS = "yolo26m-pose.pt"

KP_NAMES = ["nose", "l_eye", "r_eye", "l_ear", "r_ear", "l_shoulder", "r_shoulder", "l_elbow",
            "r_elbow", "l_wrist", "r_wrist", "l_hip", "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle"]
KP = {n: i for i, n in enumerate(KP_NAMES)}


def weights_path(name: str = DEFAULT_WEIGHTS) -> Path:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    target = MODEL_DIR / name
    if not target.exists():
        from ultralytics.utils.downloads import attempt_download_asset

        attempt_download_asset(str(target))
    return target


def load_model(name: str = DEFAULT_WEIGHTS):
    from ultralytics import YOLO

    return YOLO(str(weights_path(name)))


def default_device() -> str:
    try:
        import torch

        return "cuda:0" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def _iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU between every box of a (N,4) and b (M,4), xyxy."""
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)))
    x0 = np.maximum(a[:, None, 0], b[None, :, 0])
    y0 = np.maximum(a[:, None, 1], b[None, :, 1])
    x1 = np.minimum(a[:, None, 2], b[None, :, 2])
    y1 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def _detections(r) -> dict:
    b, k = r.boxes, r.keypoints
    n = 0 if b is None else len(b)
    if not n:
        return {"boxes": np.zeros((0, 4)), "box_conf": np.zeros(0), "kps": np.zeros((0, 17, 2)),
                "kps_conf": np.zeros((0, 17))}
    return {"boxes": b.xyxy.cpu().numpy().astype(float), "box_conf": b.conf.cpu().numpy().astype(float),
            "kps": k.xy.cpu().numpy().astype(float),
            "kps_conf": k.conf.cpu().numpy().astype(float) if k.conf is not None else np.ones((n, 17))}


def _unrotate(det: dict, W: int, H: int) -> dict:
    """Detections made on the frame rotated by 180 degrees, back in frame coordinates.
    (A rotation is not a mirror image: the person's left stays left.)"""
    out = dict(det)
    b = det["boxes"]
    out["boxes"] = np.stack([W - 1 - b[:, 2], H - 1 - b[:, 3], W - 1 - b[:, 0], H - 1 - b[:, 1]], axis=1) \
        if len(b) else b
    k = det["kps"].copy()
    if len(k):
        k[..., 0] = W - 1 - k[..., 0]
        k[..., 1] = H - 1 - k[..., 1]
    out["kps"] = k
    return out


def merge_detections(a: dict, b: dict, iou_thr: float = 0.5) -> dict:
    """Upright + rotated detections: a matched pair (same person, IoU >= iou_thr) keeps
    the larger box confidence and, joint by joint, the more confident keypoint;
    unmatched detections are kept."""
    from scipy.optimize import linear_sum_assignment

    iou = _iou_matrix(a["boxes"], b["boxes"])
    pairs = []
    if iou.size:
        ra, rb = linear_sum_assignment(-iou)
        pairs = [(i, j) for i, j in zip(ra, rb) if iou[i, j] >= iou_thr]
    used_a, used_b = {i for i, _ in pairs}, {j for _, j in pairs}
    rows = []
    for i, j in pairs:
        better = b["kps_conf"][j] > a["kps_conf"][i]
        kps = np.where(better[:, None], b["kps"][j], a["kps"][i])
        kc = np.maximum(a["kps_conf"][i], b["kps_conf"][j])
        src, idx = (a, i) if a["box_conf"][i] >= b["box_conf"][j] else (b, j)
        rows.append((src["boxes"][idx], max(a["box_conf"][i], b["box_conf"][j]), kps, kc))
    for src, used in ((a, used_a), (b, used_b)):
        for i in range(len(src["boxes"])):
            if i not in used:
                rows.append((src["boxes"][i], src["box_conf"][i], src["kps"][i], src["kps_conf"][i]))
    if not rows:
        return a
    return {"boxes": np.array([r[0] for r in rows]), "box_conf": np.array([r[1] for r in rows]),
            "kps": np.array([r[2] for r in rows]), "kps_conf": np.array([r[3] for r in rows])}


class IoUTracker:
    """Frame-to-frame identities by box overlap (Hungarian assignment)."""

    def __init__(self, iou_thr: float = 0.3, max_age: int = 30):
        self.iou_thr, self.max_age = iou_thr, max_age
        self.tracks: dict[int, tuple[np.ndarray, int]] = {}     # id -> (last box, frames since seen)
        self.next_id = 1

    def update(self, boxes: np.ndarray) -> np.ndarray:
        from scipy.optimize import linear_sum_assignment

        ids = np.full(len(boxes), -1, int)
        tids = list(self.tracks)
        if tids and len(boxes):
            iou = _iou_matrix(boxes, np.array([self.tracks[t][0] for t in tids]))
            ra, rc = linear_sum_assignment(-iou)
            for i, c in zip(ra, rc):
                if iou[i, c] >= self.iou_thr:
                    ids[i] = tids[c]
        for t in tids:
            self.tracks[t] = (self.tracks[t][0], self.tracks[t][1] + 1)
        for i in range(len(boxes)):
            if ids[i] < 0:
                ids[i] = self.next_id
                self.next_id += 1
            self.tracks[int(ids[i])] = (boxes[i], 0)
        self.tracks = {t: v for t, v in self.tracks.items() if v[1] <= self.max_age}
        return ids


KEYS = ("ids", "boxes", "box_conf", "kps", "kps_conf")


def _pack(frames: list[dict], T: int) -> dict:
    P = max([len(f["ids"]) for f in frames] + [1])
    out = {"ids": np.full((T, P), -1, int), "boxes": np.full((T, P, 4), np.nan), "box_conf": np.zeros((T, P)),
           "kps": np.full((T, P, 17, 2), np.nan), "kps_conf": np.zeros((T, P, 17))}
    for i, f in enumerate(frames):
        n = len(f["ids"])
        for key in KEYS:
            out[key][i, :n] = f[key]
    return out


def pose_clip(model, clip: str | Path, target_fps: float = 15.0, imgsz: int = 640,
              conf: float = 0.25, max_people: int = 8, device: str | None = None,
              rotate: bool = True) -> dict:
    """Pose of everyone in every sampled frame. With `rotate`, the file holds two versions:
    the upright pass (ids, boxes, ...) and the upright + rotated merge (rot_ids, rot_boxes, ...),
    see variant()."""
    import cv2

    from .video import iter_frames, probe

    meta = probe(clip)
    W, H = meta["width"], meta["height"]
    stride = max(1, int(round(meta["fps"] / target_fps)))
    device = device or default_device()
    max_age = int(round(2.0 * meta["fps"] / stride))
    trackers = {"up": IoUTracker(max_age=max_age), "rot": IoUTracker(max_age=max_age)}
    frames: dict[str, list[dict]] = {"up": [], "rot": []}
    for _, fr in iter_frames(clip, fps=meta["fps"] / stride):
        imgs = [fr, cv2.rotate(fr, cv2.ROTATE_180)] if rotate else [fr]
        res = model.predict(imgs, imgsz=imgsz, conf=conf, verbose=False, device=device,
                            quantize=16 if str(device).startswith("cuda") else 32)
        dets = {"up": _detections(res[0])}
        if rotate:
            dets["rot"] = merge_detections(dets["up"], _unrotate(_detections(res[1]), W, H))
        for name, det in dets.items():
            order = np.argsort(-det["box_conf"])[:max_people]
            det = {k: v[order] for k, v in det.items()}
            det["ids"] = trackers[name].update(det["boxes"])
            frames[name].append(det)
    T = len(frames["up"])
    out = {"t": np.arange(T) * stride / meta["fps"], **_pack(frames["up"], T)}
    if rotate:
        out.update({f"rot_{k}": v for k, v in _pack(frames["rot"], T).items()})
    out["meta"] = {"fps": meta["fps"], "stride": stride, "width": W, "height": H,
                   "model": str(getattr(model, "ckpt_path", "")), "target_fps": target_fps, "imgsz": imgsz,
                   "rotate": rotate, "tracker": "iou"}
    return out


def variant(d: dict, which: str = "upright") -> dict:
    """The upright-only detections, or ("rotated") the merge with the 180-degree pass.
    The merge rescues a bench presser seen from behind the head, but can mix up the legs
    of overlapping people (a squatting lifter and the spotter behind him), so it is only
    used for the bench press."""
    if which == "rotated" and "rot_ids" in d:
        return {**{k: v for k, v in d.items() if not k.startswith("rot_")},
                **{k: d[f"rot_{k}"] for k in KEYS}}
    return {k: v for k, v in d.items() if not k.startswith("rot_")}


def save(path: str | Path, d: dict) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    d = dict(d)
    d["meta"] = json.dumps(d.get("meta", {}))
    np.savez_compressed(path, **d)


def load(path: str | Path) -> dict:
    z = np.load(path, allow_pickle=False)
    d = {k: z[k] for k in z.files}
    d["meta"] = json.loads(str(d["meta"]))
    return d
