"""Step 2: from downloaded streams to a labelled table of attempts with features.

    python -m plj.process                 # every downloaded stream with an overlay calibration
    python -m plj.process wc24_m93b       # one stream
    python -m plj.process --redo-analysis # keep clips and pose, recompute features

Per stream:
  1. decision events from the referee-light graphic       -> labels (lights, cards)
  2. lift type of each attempt from the YouTube chapters   (fallback: pose + session order)
  3. a clip of the PRE seconds before each decision         -> clips/<stream>/<attempt>.mp4
  4. pose of everyone in the clip, tracked (GPU)            -> pose/<stream>/<attempt>.npz
  5. camera shots, the lifter in each shot, the lift and its features
Outputs in the shared folder:
  attempts.csv         one row per attempt (labels, timing, features, quality)
  sequences.npz        fixed-length joint sequences for the learned judge
  qa/<stream>_*.jpg    key frame of every attempt with the skeleton, for checking by eye
"""

from __future__ import annotations

import argparse
import json
import warnings
import time
import traceback
from pathlib import Path

import numpy as np

from . import features as feat
from . import kinematics as kin
from . import lifter as lif
from . import overlay as ov
from .paths import (CLIP_DIR, CONFIG_DIR, POSE_DIR, RAW_DIR, SHARED_DIR, WORK_DIR, Logger, ensure_dirs,
                    load_streams, memory_note, raw_video, write_status)

PRE_S = 25.0      # seconds of video before the decision appears
POST_S = 0.5
POSE_FPS = 15.0
# Clips are stored at 640x360, 30 fps: the pose model works at 640 px anyway (a 1280x720
# frame is shrunk to 640x360 inside the model), and it is 4x cheaper to cut and decode.
CLIP_HEIGHT = 360
CLIP_FPS = 30.0
MIN_DECISIONS = 20      # fewer decisions in a whole session = the light graphic was not found


# ----------------------------------------------------------------------------- helpers

def overlay_config(stream: dict) -> ov.OverlayConfig | None:
    name = stream.get("overlay", stream["id"])
    path = CONFIG_DIR / "overlays" / f"{name}.yaml"
    if not path.exists():
        return None
    import yaml

    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    known = set(ov.OverlayConfig.__dataclass_fields__)
    return ov.OverlayConfig(**{k: v for k, v in data.items() if k in known})


def stream_info(sid: str) -> dict:
    p = RAW_DIR / f"{sid}.info.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def chapter_at(chapters: list[dict] | None, t: float) -> str | None:
    for c in chapters or []:
        if c.get("start_time", 0) <= t < c.get("end_time", 1e12):
            return c.get("title")
    return None


def lift_from_title(title: str | None) -> str | None:
    if not title:
        return None
    s = title.lower()
    if "squat" in s:
        return "squat"
    if "bench" in s:
        return "bench"
    if "dead" in s:
        return "deadlift"
    return None


def sub_pose(d: dict, a: int, b: int) -> dict:
    out = {k: (v[a:b + 1] if isinstance(v, np.ndarray) else v) for k, v in d.items()}
    return out


# ----------------------------------------------------------------------------- stage 1: events

def detect_events(stream: dict, video: Path, cfg: ov.OverlayConfig, log: Logger) -> list[dict]:
    cache = WORK_DIR / f"{stream['id']}_events.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    t0 = time.time()
    rows = ov.scan(video, cfg)
    events = ov.events_from_scan(rows, cfg)
    cache.write_text(json.dumps(events, indent=1), encoding="utf-8")
    log(f"{stream['id']}: {len(events)} decisions found in {time.time() - t0:.0f} s")
    return events


def make_calibration_material(stream: dict, video: Path, log: Logger) -> None:
    """For a stream whose overlay is not calibrated yet: samples + an automatic proposal."""
    from .download import make_samples
    from .video import probe

    sid = stream["id"]
    dur = probe(video)["duration"] or float(stream_info(sid).get("duration") or 0)
    samples = make_samples(video, sid, dur, log)
    props = []
    for s in samples:
        props += ov.propose_boxes(s, fps=2)
    (SHARED_DIR / "calib").mkdir(parents=True, exist_ok=True)
    (SHARED_DIR / "calib" / f"{sid}.json").write_text(json.dumps(props[:6], indent=1), encoding="utf-8")
    log(f"{sid}: no overlay calibration yet - samples and a proposal written to plj_shared")


# ----------------------------------------------------------------------------- stage 2-4

def attempt_table(stream: dict, events: list[dict]) -> list[dict]:
    info = stream_info(stream["id"])
    chapters = info.get("chapters")
    rows = []
    for i, e in enumerate(events):
        title = chapter_at(chapters, e["t_on"] - 8.0)
        rows.append({
            "attempt_id": f"{stream['id']}_{i:03d}",
            "stream_id": stream["id"],
            "competition": stream["competition"],
            "session": stream["session"],
            "t_on": e["t_on"], "t_off": e["t_off"],
            "light_1": e["lights"][0], "light_2": e["lights"][1], "light_3": e["lights"][2],
            "card_1": e["cards"][0], "card_2": e["cards"][1], "card_3": e["cards"][2],
            "n_white": sum(x == "white" for x in e["lights"]),
            "decision": ov.decision(e["lights"]),
            "card": ov.main_card(e["lights"], e["cards"]),
            "light_consistency": e.get("consistency"),
            "chapter": title,
            "lift_chapter": lift_from_title(title),
        })
    return rows


def save_decisions(sid: str, rows: list[dict]) -> None:
    """The referee decisions found in a stream, for checking while the rest runs."""
    import csv

    out = SHARED_DIR / "decisions"
    out.mkdir(parents=True, exist_ok=True)
    cols = ["attempt_id", "t_on", "light_1", "light_2", "light_3", "card_1", "card_2", "card_3", "decision",
            "card", "light_consistency", "lift_block", "chapter"]
    with open(out / f"{sid}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def cut_clips(stream: dict, video: Path, rows: list[dict], log: Logger) -> None:
    from .video import cut_clip

    out_dir = CLIP_DIR / stream["id"]
    out_dir.mkdir(parents=True, exist_ok=True)
    t0, made = time.time(), 0
    for r in rows:
        dst = out_dir / f"{r['attempt_id']}.mp4"
        r["clip"] = str(dst)
        r["clip_t0"] = max(0.0, r["t_on"] - PRE_S)
        if dst.exists() and dst.stat().st_size > 10_000:
            continue
        cut_clip(video, dst, r["clip_t0"], r["t_on"] + POST_S - r["clip_t0"], height=CLIP_HEIGHT, fps=CLIP_FPS)
        made += 1
    if made:
        log(f"{stream['id']}: cut {made} clips in {time.time() - t0:.0f} s")


def pose_clips(stream: dict, rows: list[dict], log: Logger) -> None:
    from . import pose

    todo = [r for r in rows if not (POSE_DIR / stream["id"] / f"{r['attempt_id']}.npz").exists()]
    if not todo:
        return
    import gc

    model = pose.load_model()
    dev = pose.default_device()
    log(f"{stream['id']}: pose for {len(todo)} clips on {dev} ({memory_note()})")
    t0 = time.time()
    for k, r in enumerate(todo):
        # the 180-degree pass rescues bench pressers seen from behind the head; squat and
        # deadlift clips (known from the session breaks) do not need it - half the GPU time
        rotate = r.get("lift_hint") in (None, "bench")
        d = pose.pose_clip(model, r["clip"], target_fps=POSE_FPS, device=dev, rotate=rotate)
        pose.save(POSE_DIR / stream["id"] / f"{r['attempt_id']}.npz", d)
        if (k + 1) % 20 == 0:
            el = time.time() - t0
            gc.collect()
            log(f"{stream['id']}: pose {k + 1}/{len(todo)} ({el / (k + 1):.1f} s per clip; {memory_note()})")
            write_status(f"process_{stream['id']}", {"stage": "pose", "done": k + 1, "total": len(todo)})


# ----------------------------------------------------------------------------- stage 5

def lifter_signals(d: dict, shots: list[tuple[int, int]], lift: str | None):
    """The lifter's keypoints over the whole clip, chosen shot by shot, as kinematics.Signals.
    Shots without a convincing lifter (cut-aways to the officials, the hall) stay NaN.
    Returns (signals, lifter box per frame, shots used)."""
    from . import pose

    d = pose.variant(d, "rotated" if lift == "bench" else "upright")
    H, W = d["meta"]["height"], d["meta"]["width"]
    T = len(d["t"])
    K = np.full((T, 17, 2), np.nan)
    C = np.zeros((T, 17))
    B = np.full((T, 4), np.nan)
    used = []
    for a, b in shots:
        sd = sub_pose(d, a, b)
        sel, _ = lif.select_lifter(sd, lift)
        if (sel >= 0).mean() < 0.5:
            continue
        k, c, box = lif.lifter_arrays(sd, sel)
        size = max(np.nanmedian(box[:, 3] - box[:, 1]) / H, np.nanmedian(box[:, 2] - box[:, 0]) / W)
        if not size >= 0.12:                      # too small to measure (wide shot of the hall)
            continue
        if lift == "bench" and not lif.holds_bar_up(k, c):
            continue                              # a standing person: cut-away to the officials
        K[a:b + 1], C[a:b + 1], B[a:b + 1] = k, c, box
        used.append((a, b))
    return kin.make_signals(d["t"], K, C, used), B, used


def analyse_attempt(r: dict) -> tuple[dict, np.ndarray | None, dict | None]:
    """Find the lift in the clip and measure it. Returns (row additions, sequence, drawing info)."""
    from . import pose
    from .shots import clip_shots

    d = pose.load(POSE_DIR / r["stream_id"] / f"{r['attempt_id']}.npz")
    shots = clip_shots(r["clip"], d["t"]) or [(0, len(d["t"]) - 1)]
    H = d["meta"]["height"]
    lift = r.get("lift_forced") or r.get("lift_hint")
    sig, box, used = lifter_signals(d, shots, lift)
    out = {"n_shots": len(shots), "lifter_shots": len(used), "lift_pose_guess": None, "found": False}
    if not used:
        return out, None, None
    guess, ginfo = kin.classify_lift(sig)
    out.update({"lift_pose_guess": guess, "lift_pose_conf": ginfo.get("confidence")})
    if lift is None:
        if guess not in kin.LIFTS:
            return out, None, None
        lift = guess
        sig, box, used = lifter_signals(d, shots, lift)      # again, with the lift-specific lifter cues
    seg = kin.find_lift(sig, lift, t_ref=r["t_on"] - r["clip_t0"])
    if seg is None:
        return out, None, None
    f = feat.compute(sig, lift, seg)
    s, k, e = seg["start"], seg["key"], seg["end"]
    t_abs = lambda i: float(r["clip_t0"] + d["t"][i])
    sw = np.linalg.norm(sig.p("l_shoulder") - sig.p("r_shoulder"), axis=1) / sig.unit
    out.update({
        "found": True, "lift": lift,
        "shot_index": next((i for i, (a, b) in enumerate(shots) if a <= k <= b), -1),
        "lift_complete": seg["complete"], "lift_score": seg["score"],
        "lifter_presence": float(np.isfinite(sig.unit[s:e + 1]).mean()),
        "lifter_height_frac": float(np.nanmedian((box[s:e + 1, 3] - box[s:e + 1, 1]) / H)),
        "shoulder_ratio": float(np.nanmedian(sw[s:e + 1])),
        "t_lift_start": t_abs(s), "t_lift_key": t_abs(k), "t_lift_top": t_abs(seg["top"]), "t_lift_end": t_abs(e),
        **{kk: v for kk, v in f.items() if kk != "lift"},
    })
    seq = feat.sequence(sig, lift, seg)
    # the same, over the fixed window before the decision lights (independent of the lift finder)
    t_dec = r["t_on"] - r["clip_t0"]
    w0, w1 = t_dec + feat.DEC_WINDOW[0], t_dec + feat.DEC_WINDOW[1]
    seq_dec = feat.sequence_window(sig, lift, w0, w1, feat.DEC_T)
    dec_track = crop_track_times(d["t"], box, np.linspace(w0, w1, feat.DEC_T))
    draw = {"t_clip": float(d["t"][k]), "kps": sig.kps[k], **crop_track(d["t"], box, s, e, seq.shape[1]),
            "seq_dec": seq_dec, "crop_t_dec": dec_track["crop_t"], "crop_box_dec": dec_track["crop_box"]}
    return out, seq, draw


def crop_track_times(t: np.ndarray, box: np.ndarray, times: np.ndarray) -> dict:
    """crop_track at given clip times (clipped to the clip)."""
    idx = np.interp(np.clip(times, t[0], t[-1]), t, np.arange(len(t)))
    out = crop_track(t, box, 0, 0, 0, idx=idx)
    out["crop_t"] = np.clip(times, t[0], t[-1]).astype(np.float32)
    return out


def crop_track(t: np.ndarray, box: np.ndarray, s: int, e: int, T: int, idx: np.ndarray | None = None) -> dict:
    """Clip times and lifter boxes at the T time steps of features.sequence (same resampling
    of the lift from its start to its end), for cutting the lifter out of the video frames.
    Frames where the lifter was not found take the nearest known box."""
    if idx is None:
        idx = np.linspace(s, e, T)
    T = len(idx)
    ct = np.interp(idx, np.arange(len(t)), t)
    ok = np.isfinite(box).all(axis=1)
    cb = np.full((T, 4), np.nan)
    if ok.any():
        known = np.where(ok)[0]
        near = known[np.abs(known[None, :] - idx[:, None]).argmin(axis=1)]
        lo = np.floor(idx).astype(int)
        hi = np.minimum(lo + 1, len(t) - 1)
        w = (idx - lo)[:, None]
        both = (ok[lo] & ok[hi])[:, None]                 # interpolate only between two known boxes
        cb = np.where(both, np.nan_to_num(box[lo]) * (1 - w) + np.nan_to_num(box[hi]) * w, box[near])
    return {"crop_t": ct.astype(np.float32), "crop_box": cb.astype(np.float32)}


SKELETON = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15),
            (12, 14), (14, 16)]


def qa_tile(r: dict, draw: dict | None, w: int = 320) -> np.ndarray:
    import cv2

    from .video import read_frame

    if draw is None:
        tile = np.full((180, w, 3), 40, np.uint8)
    else:
        fr = read_frame(r["clip"], draw["t_clip"])
        kp = draw["kps"]
        for a, b in SKELETON:
            if np.isfinite(kp[[a, b]]).all():
                cv2.line(fr, tuple(int(v) for v in kp[a]), tuple(int(v) for v in kp[b]), (0, 255, 0), 3)
        for j in range(5, 17):
            if np.isfinite(kp[j]).all():
                cv2.circle(fr, tuple(int(v) for v in kp[j]), 5, (0, 0, 255), -1)
        tile = cv2.resize(fr, (w, int(round(fr.shape[0] * w / fr.shape[1]))))
    lab = f"{r['attempt_id'][-3:]} {str(r.get('lift') or r.get('lift_session_order'))[:5]} {r['decision']}/{r['card']}"
    cv2.rectangle(tile, (0, 0), (w, 18), (0, 0, 0), -1)
    cv2.putText(tile, lab, (3, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
    m = {"squat": "depth_margin", "bench": "elbow_angle_bottom", "deadlift": "knee_angle_top"}.get(r.get("lift"))
    if m and r.get(m) is not None and np.isfinite(r.get(m, np.nan)):
        cv2.putText(tile, f"{m}={r[m]:.2f}", (3, tile.shape[0] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                    (0, 255, 255), 1)
    return tile


def save_contact_sheets(sid: str, tiles: list[tuple[str, np.ndarray]]) -> None:
    import cv2

    qa = SHARED_DIR / "qa"
    qa.mkdir(parents=True, exist_ok=True)
    by_lift: dict[str, list[np.ndarray]] = {}
    for lift, tile in tiles:
        by_lift.setdefault(lift or "unknown", []).append(tile)
    for lift, ts in by_lift.items():
        h = max(t.shape[0] for t in ts)
        ts = [np.pad(t, ((0, h - t.shape[0]), (0, 0), (0, 0))) for t in ts]
        cols = 6
        while len(ts) % cols:
            ts.append(np.zeros_like(ts[0]))
        sheet = np.vstack([np.hstack(ts[i:i + cols]) for i in range(0, len(ts), cols)])
        cv2.imwrite(str(qa / f"{sid}_{lift}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 80])


# ----------------------------------------------------------------------------- driver

def process_stream(stream: dict, log: Logger, redo_analysis: bool = False) -> list[dict]:
    sid = stream["id"]
    video = raw_video(sid)
    if video is None or not (RAW_DIR / f"{sid}.done").exists():
        log(f"{sid}: not downloaded yet, skipped")
        return []
    cfg = overlay_config(stream)
    if cfg is None:
        if not (SHARED_DIR / "calib" / f"{sid}.json").exists():
            make_calibration_material(stream, video, log)
        return []
    write_status(f"process_{sid}", {"stage": "events"})
    events = detect_events(stream, video, cfg, log)
    rows = attempt_table(stream, events)
    if len(rows) < MIN_DECISIONS:
        log(f"{sid}: only {len(rows)} decisions read - the referee-light graphic probably sits elsewhere in this "
            f"broadcast. Skipped; samples for a new calibration are written to plj_shared")
        if not (SHARED_DIR / "calib" / f"{sid}.json").exists():
            make_calibration_material(stream, video, log)
        write_status(f"process_{sid}", {"stage": "skipped", "reason": "overlay mismatch", "decisions": len(rows)})
        return []
    # lift type: the long warm-up breaks split squat / bench / deadlift; checked below against the
    # lifter's posture. (YouTube's automatic chapters are kept for reference only - they are often wrong.)
    times = [r["t_on"] for r in rows]
    blocks = kin.blocks_from_gaps(times)
    for i, r in enumerate(rows):
        r["lift_block"] = blocks[i] if blocks else None
        r["lift_hint"] = r["lift_block"]
    if blocks:
        n_sq, n_bp = blocks.count("squat"), blocks.count("bench")
        log(f"{sid}: session breaks -> {n_sq} squat, {n_bp} bench, {len(blocks) - n_sq - n_bp} deadlift attempts")
    else:
        log(f"{sid}: no clear session breaks; lift type from the lifter's posture")
    save_decisions(sid, rows)
    write_status(f"process_{sid}", {"stage": "clips", "attempts": len(rows)})
    cut_clips(stream, video, rows, log)
    write_status(f"process_{sid}", {"stage": "pose", "attempts": len(rows)})
    pose_clips(stream, rows, log)
    write_status(f"process_{sid}", {"stage": "analysis", "attempts": len(rows)})
    cache = WORK_DIR / f"{sid}_analysis.json"
    seq_cache = WORK_DIR / f"{sid}_sequences.npz"
    if cache.exists() and seq_cache.exists() and not redo_analysis:
        done = json.loads(cache.read_text(encoding="utf-8"))
        return done
    base_keys = set(rows[0]) | {"lift_forced", "lift_session_order"} if rows else set()
    results: dict[str, tuple] = {}

    def run(r: dict) -> None:
        for key in [k for k in r if k not in base_keys]:
            del r[key]
        try:
            extra, seq, draw = analyse_attempt(r)
        except Exception as e:
            extra, seq, draw = {"found": False, "error": f"{e.__class__.__name__}: {e}"}, None, None
            log(f"{r['attempt_id']}: analysis failed: {e}")
        r.update(extra)
        results[r["attempt_id"]] = (seq, draw)

    t0 = time.time()
    for k, r in enumerate(rows):
        run(r)
        if (k + 1) % 25 == 0:
            write_status(f"process_{sid}", {"stage": "analysis", "done": k + 1, "total": len(rows)})
    # final lift type: squat -> bench -> deadlift order over the posture guesses, changing lift at long breaks
    guesses = [r.get("lift_pose_guess") or "unknown" for r in rows]
    confs = [float(r.get("lift_pose_conf") or 0) for r in rows]
    order = kin.enforce_session_order(guesses, confs, [0.0] + list(np.diff(times)), cyclic=True)
    if blocks:
        sure = [(bl, g) for bl, g, c in zip(blocks, guesses, confs) if g in kin.LIFTS and c >= 0.5]
        agree = float(np.mean([bl == g for bl, g in sure])) if sure else 1.0
        log(f"{sid}: the lifter's posture agrees with the session breaks for {agree:.0%} of {len(sure)} clear attempts")
        if agree >= 0.8 or len(sure) < 10:
            order = blocks
    changed = 0
    for r, l in zip(rows, order):
        r["lift_session_order"] = l
        if r.get("lift") != l:
            r["lift_forced"] = l
            run(r)
            changed += 1
    if changed:
        log(f"{sid}: {changed} attempts measured again as {', '.join(sorted({r['lift_session_order'] for r in rows if r.get('lift_forced')}))}")
    keep = [r["attempt_id"] for r in rows if results[r["attempt_id"]][0] is not None]
    seqs = [results[a][0] for a in keep]
    seq_ids = keep
    crop_t = [results[a][1]["crop_t"] for a in keep]
    crop_box = [results[a][1]["crop_box"] for a in keep]
    X_dec = [results[a][1]["seq_dec"] for a in keep]
    crop_t_dec = [results[a][1]["crop_t_dec"] for a in keep]
    crop_box_dec = [results[a][1]["crop_box_dec"] for a in keep]
    tiles = []
    for r in rows:
        try:
            tiles.append((r.get("lift") or r.get("lift_session_order"), qa_tile(r, results[r["attempt_id"]][1])))
        except Exception:
            pass
    found = sum(bool(r.get("found")) for r in rows)
    log(f"{sid}: lift found in {found}/{len(rows)} attempts ({time.time() - t0:.0f} s)")
    save_contact_sheets(sid, tiles)
    clean = [{k: (None if isinstance(v, float) and not np.isfinite(v) else
                  (float(v) if isinstance(v, (np.floating,)) else (bool(v) if isinstance(v, np.bool_) else v)))
              for k, v in r.items()} for r in rows]
    cache.write_text(json.dumps(clean, indent=1), encoding="utf-8")
    np.savez_compressed(seq_cache, X=np.array(seqs, np.float32) if seqs else np.zeros((0, 1, 1), np.float32),
                        ids=np.array(seq_ids), clips=np.array([next(r["clip"] for r in rows if r["attempt_id"] == a)
                                                                for a in seq_ids]),
                        crop_t=np.array(crop_t, np.float32) if keep else np.zeros((0, 1), np.float32),
                        crop_box=np.array(crop_box, np.float32) if keep else np.zeros((0, 1, 4), np.float32),
                        X_dec=np.array(X_dec, np.float32) if keep else np.zeros((0, 1, 1), np.float32),
                        crop_t_dec=np.array(crop_t_dec, np.float32) if keep else np.zeros((0, 1), np.float32),
                        crop_box_dec=np.array(crop_box_dec, np.float32) if keep else np.zeros((0, 1, 4), np.float32))
    write_status(f"process_{sid}", {"stage": "done", "attempts": len(rows), "lift_found": found})
    return clean


def collect_outputs() -> int:
    """attempts.csv and sequences.npz in the shared folder, from every stream analysed so far."""
    import pandas as pd

    rows, X, ids, Xd, ids_d = [], [], [], [], []
    for st in load_streams()["streams"]:
        p = WORK_DIR / f"{st['id']}_analysis.json"
        if not p.exists():
            continue
        rows += json.loads(p.read_text(encoding="utf-8"))
        q = WORK_DIR / f"{st['id']}_sequences.npz"
        if q.exists():
            z = np.load(q)
            if z["X"].ndim == 3 and len(z["ids"]):
                X.append(z["X"])
                ids += list(z["ids"])
                if "X_dec" in z and z["X_dec"].ndim == 3:        # decision window (newer analyses)
                    Xd.append(z["X_dec"])
                    ids_d += list(z["ids"])
    if rows:
        pd.DataFrame(rows).to_csv(SHARED_DIR / "attempts.csv", index=False)
    if X:
        extra = {"X_dec": np.concatenate(Xd), "ids_dec": np.array(ids_d)} if Xd else {}
        np.savez_compressed(SHARED_DIR / "sequences.npz", X=np.concatenate(X), ids=np.array(ids), **extra)
    return len(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("streams", nargs="*")
    ap.add_argument("--redo-analysis", action="store_true")
    args = ap.parse_args(argv)
    warnings.filterwarnings("ignore", category=RuntimeWarning)   # all-NaN slices are expected
    ensure_dirs()
    log = Logger("2_process")
    streams = load_streams()["streams"]
    if args.streams:
        streams = [s for s in streams if s["id"] in args.streams]
    # 1) streams whose referee-light graphic is not calibrated yet: samples + proposal first (fast)
    for s in streams:
        v = raw_video(s["id"])
        if v is not None and overlay_config(s) is None and not (SHARED_DIR / "calib" / f"{s['id']}.json").exists():
            try:
                make_calibration_material(s, v, log)
            except Exception as e:
                log(f"{s['id']}: calibration material failed: {e}")
    # 2) process calibrated streams; streams calibrated while this runs get a second chance at the end
    done = set()
    failed = 0
    for _ in range(2):
        for s in streams:
            if s["id"] in done or overlay_config(s) is None:
                continue
            try:
                process_stream(s, log, redo_analysis=args.redo_analysis)
            except Exception as e:
                failed += 1
                log(f"{s['id']}: FAILED: {e} ({memory_note()})")
                log(traceback.format_exc())
            done.add(s["id"])
            collect_outputs()
    for s in streams:
        if s["id"] not in done:
            log(f"{s['id']}: skipped (not downloaded or overlay not calibrated)")
    n = collect_outputs()
    log(f"attempts.csv: {n} attempts")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
