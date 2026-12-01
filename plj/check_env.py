"""Check the ML environment and pre-download the pose model weights.

    python -m plj.check_env
"""

from __future__ import annotations

import json
import sys
import traceback

from .paths import DATA_DIR, Logger, load_streams, raw_video, write_status

MODEL_DIR = DATA_DIR / "models"


def main() -> int:
    log = Logger("1_setup")
    rep: dict = {"python": sys.version.split()[0]}
    try:
        import torch

        rep["torch"] = torch.__version__
        rep["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            rep["gpu"] = torch.cuda.get_device_name(0)
            rep["gpu_mem_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1)
    except Exception as e:
        rep["torch"] = f"error: {e}"
    for mod in ("ultralytics", "rtmlib", "onnxruntime", "sklearn", "scipy", "cv2", "pandas"):
        try:
            m = __import__(mod)
            rep[mod] = getattr(m, "__version__", "ok")
        except Exception as e:
            rep[mod] = f"error: {e}"
    try:
        import onnxruntime as ort

        rep["onnx_providers"] = ort.get_available_providers()
    except Exception:
        pass

    # pose weights (stored outside OneDrive)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    try:
        from ultralytics import YOLO

        for name in ("yolo26m-pose.pt",):
            target = MODEL_DIR / name
            if not target.exists():
                from ultralytics.utils.downloads import attempt_download_asset

                got = attempt_download_asset(str(target))
                rep[f"weights_{name}"] = str(got)
            YOLO(str(target))  # loads = file is valid
            rep[f"weights_{name}"] = "ok"
    except Exception as e:
        rep["weights"] = f"error: {e}"
        log(traceback.format_exc())

    # can OpenCV decode the downloaded videos?
    try:
        import cv2

        dec = {}
        for s in load_streams()["streams"]:
            p = raw_video(s["id"])
            if p is None:
                continue
            cap = cv2.VideoCapture(str(p))
            ok, frame = cap.read()
            dec[s["id"]] = {"opened": cap.isOpened(), "first_frame": bool(ok),
                            "fps": cap.get(cv2.CAP_PROP_FPS),
                            "size": [int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                                     int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))]}
            cap.release()
        rep["decode"] = dec
    except Exception as e:
        rep["decode"] = f"error: {e}"

    write_status("env_ml", rep)
    log("ML environment:", json.dumps(rep, ensure_ascii=False))
    print("\nGPU available:", rep.get("cuda_available"), "|", rep.get("gpu", "no GPU"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
