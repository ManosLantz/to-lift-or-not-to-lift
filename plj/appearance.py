"""Step 2b: what the lift LOOKS like - CNN features of the lifter in every frame of the lift.

    python -m plj.appearance            # every analysed stream (cached per stream)

For every attempt whose lift was located, the lifter is cut out of the clip at the
same 64 time steps as the pose sequence (features.sequence: start -> end of the lift),
as a square around the lifter's box (1.25 x its larger side, so the bar, the plates and
the platform under the feet are in it). Each crop goes through a ResNet-18 trained on
ImageNet (torchvision; its classifier removed) -> a 512-number description of the
image. The same crop mirrored left/right is described too, so the transformer can
mirror pose and image together during training.

The skeleton only knows 12 joints; the image also shows the bar, the plates, the
spotters' hands, the bench and the floor - e.g. whether the bar is still on the floor
in a deadlift, or a spotter touching the bar in a bench press.

Output: <PLJ_DATA>/work/appearance.npz  (ids, F (N, 64, 512) float16, F_flip (same)) -
a few hundred MB, so it stays out of the synced shared folder.
"""

from __future__ import annotations

import time
import warnings
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .paths import WORK_DIR, Logger, load_streams, write_status

CROP_PX = 224
CONTEXT = 1.25          # crop side = CONTEXT x the larger side of the lifter's box
MIN_SIDE = 48
MEAN = np.array([0.485, 0.456, 0.406], np.float32)      # ImageNet normalisation
STD = np.array([0.229, 0.224, 0.225], np.float32)


def square_crop(frame: np.ndarray, box: np.ndarray, size: int = CROP_PX) -> np.ndarray:
    """Square cut-out around box (x1, y1, x2, y2), padded with black outside the frame, resized to size."""
    import cv2

    H, W = frame.shape[:2]
    if not np.isfinite(box).all():
        side = min(H, W)
        cx, cy = W / 2, H / 2
    else:
        x1, y1, x2, y2 = box
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        side = max(MIN_SIDE, CONTEXT * max(x2 - x1, y2 - y1))
    a = int(round(cx - side / 2))
    b = int(round(cy - side / 2))
    s = int(round(side))
    pad = max(0, -a, -b, a + s - W, b + s - H)
    if pad:
        frame = cv2.copyMakeBorder(frame, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(0, 0, 0))
        a, b = a + pad, b + pad
    crop = frame[b:b + s, a:a + s]
    return cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)


def read_frames(clip: str, times: np.ndarray) -> list[np.ndarray | None]:
    """Frames of `clip` nearest to each time (s), decoding forward from the first one."""
    import cv2

    cap = cv2.VideoCapture(str(clip))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    idx = np.clip(np.round(np.asarray(times) * fps).astype(int), 0, None)
    out: list[np.ndarray | None] = [None] * len(idx)
    first, last = int(idx.min()), int(idx.max())
    cap.set(cv2.CAP_PROP_POS_FRAMES, first)
    want: dict[int, list[int]] = {}
    for k, i in enumerate(idx):
        want.setdefault(int(i), []).append(k)
    frame, f = None, first
    while f <= last:
        ok, fr = cap.read()
        if not ok:
            break
        frame = fr
        for k in want.get(f, []):
            out[k] = fr
        f += 1
    cap.release()
    for k in range(len(out)):                    # past the end of the file: last decoded frame
        if out[k] is None:
            out[k] = frame
    return out


def attempt_crops(clip: str, times: np.ndarray, boxes: np.ndarray) -> np.ndarray | None:
    """(T, CROP_PX, CROP_PX, 3) RGB uint8; None if the clip cannot be read."""
    try:
        frames = read_frames(clip, times)
    except Exception:
        return None
    if any(f is None for f in frames):
        return None
    return np.ascontiguousarray(np.stack([square_crop(f, b) for f, b in zip(frames, boxes)])[..., ::-1])


def load_backbone(device: str):
    import torch
    import torchvision

    try:
        w = torchvision.models.ResNet18_Weights.IMAGENET1K_V1
        net = torchvision.models.resnet18(weights=w)
    except Exception:                                          # older torchvision
        net = torchvision.models.resnet18(pretrained=True)
    net.fc = torch.nn.Identity()
    net.eval().to(device)
    if device.startswith("cuda"):
        net = net.half().to(memory_format=torch.channels_last)
    return net


def describe(net, crops: np.ndarray, device: str) -> tuple[np.ndarray, np.ndarray]:
    """512-d features of every crop and of its mirror image: two (T, 512) float16 arrays."""
    import torch

    x = torch.from_numpy(crops).to(device).permute(0, 3, 1, 2).float() / 255.0
    mean = torch.tensor(MEAN, device=device)[None, :, None, None]
    std = torch.tensor(STD, device=device)[None, :, None, None]
    x = (x - mean) / std
    x = torch.cat([x, torch.flip(x, dims=[3])])                # + mirrored left/right
    if device.startswith("cuda"):
        x = x.half().contiguous(memory_format=torch.channels_last)
    with torch.no_grad():
        f = net(x).float().cpu().numpy()
    T = len(crops)
    return f[:T].astype(np.float16), f[T:].astype(np.float16)


def stream_features(sid: str, net, device: str, log: Logger) -> bool:
    seq_cache = WORK_DIR / f"{sid}_sequences.npz"
    out = WORK_DIR / f"{sid}_appearance.npz"
    if not seq_cache.exists():
        return False
    z = np.load(seq_cache)
    if "crop_t" not in z or "clips" not in z:
        log(f"{sid}: sequences have no crop positions yet (run step 2 with --redo-analysis first) - skipped")
        return False
    ids = [str(a) for a in z["ids"]]
    windows = [("", "crop_t", "crop_box")]
    if "crop_t_dec" in z and z["crop_t_dec"].ndim == 2:
        windows.append(("_dec", "crop_t_dec", "crop_box_dec"))       # the 12 s before the lights
    if out.exists():
        o = np.load(out)
        same_crops = all(k in o and o[k].shape == z[k].shape and np.allclose(o[k], z[k], atol=1e-3)
                         for _, k, _ in windows)          # step 2 may have moved the lift (--redo-analysis)
        if [str(a) for a in o["ids"]] == ids and all(f"F{w}" in o for w, _, _ in windows) and same_crops:
            return True
    if not ids:
        return False
    result = {}
    ok_all = np.ones(len(ids), bool)
    for w, kt, kb in windows:
        F, Ff, ok = _window_features(sid, z, kt, kb, net, device, log, w)
        result[f"F{w}"], result[f"F{w}_flip"] = F, Ff
        ok_all &= ok
    np.savez_compressed(out, ids=np.array(ids)[ok_all], **{k: v[ok_all] for k, v in result.items()},
                        **{k: z[k] for _, k, _ in windows})     # the crop times, to see when they change
    log(f"{sid}: appearance features of {int(ok_all.sum())}/{len(ids)} attempts")
    return True


def _window_features(sid, z, kt, kb, net, device, log, label):
    ids = z["ids"]
    T = z[kt].shape[1]
    F = np.zeros((len(ids), T, 512), np.float16)
    Ff = np.zeros_like(F)
    ok = np.zeros(len(ids), bool)
    t0 = time.time()
    jobs = iter(enumerate(zip([str(c) for c in z["clips"]], z[kt], z[kb])))
    with ThreadPoolExecutor(max_workers=4) as pool:             # decoding overlaps with the GPU
        pending: deque = deque()

        def submit() -> None:                                   # at most 8 attempts decoded ahead
            nxt = next(jobs, None)
            if nxt is not None:
                pending.append((nxt[0], pool.submit(attempt_crops, *nxt[1])))

        for _ in range(8):
            submit()
        while pending:
            i, fut = pending.popleft()
            crops = fut.result()
            submit()
            if crops is not None:
                F[i], Ff[i] = describe(net, crops, device)
                ok[i] = True
            if (i + 1) % 100 == 0:
                log(f"{sid}{label}: appearance {i + 1}/{len(ids)} ({(time.time() - t0) / (i + 1):.2f} s per attempt)")
                write_status("appearance", {"stream": sid + label, "done": i + 1, "total": len(ids)})
    log(f"{sid}{label}: {int(ok.sum())}/{len(ids)} attempts in {time.time() - t0:.0f} s")
    return F, Ff, ok


def collect() -> int:
    parts: dict[str, list] = {}
    for st in load_streams()["streams"]:
        p = WORK_DIR / f"{st['id']}_appearance.npz"
        if p.exists():
            z = np.load(p)
            if len(z["ids"]):
                parts.setdefault("ids", []).append(z["ids"].astype(str))
                for k in ("F", "F_flip", "F_dec", "F_dec_flip"):
                    parts.setdefault(k, []).append(z[k] if k in z else None)
    if "ids" not in parts:
        return 0
    out = {"ids": np.concatenate(parts["ids"])}
    for k in ("F", "F_flip", "F_dec", "F_dec_flip"):
        if all(x is not None for x in parts[k]):                # a window only if every stream has it
            out[k] = np.concatenate(parts[k])
    np.savez(WORK_DIR / "appearance.npz", **out)
    return len(out["ids"])


def load_all(window: str = "lift") -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """{attempt id: (features (T, 512), features of the mirrored crops)} for the lift window
    ("lift") or the 12 s before the decision ("decision"); empty if not computed."""
    p = WORK_DIR / "appearance.npz"
    if not p.exists():
        return {}
    z = np.load(p)
    k = "F" if window == "lift" else "F_dec"
    if k not in z:
        return {}
    return {str(a): (f, g) for a, f, g in zip(z["ids"], z[k], z[f"{k}_flip"])}


def main(argv=None) -> int:
    import torch

    warnings.filterwarnings("ignore")
    log = Logger("2b_appearance")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = load_backbone(device)
    log(f"ResNet-18 (ImageNet) on {device}")
    done = []
    for st in load_streams()["streams"]:
        try:
            if stream_features(st["id"], net, device, log):
                done.append(st["id"])
        except Exception as e:
            log(f"{st['id']}: appearance features failed: {e}")
    n = collect()
    log(f"appearance.npz: {n} attempts from {len(done)} streams")
    write_status("appearance", {"stage": "done", "attempts": n, "streams": done})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
