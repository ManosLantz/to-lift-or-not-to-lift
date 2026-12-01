"""Judges' weight arrays as float16 in base64: {"shape", "data": [...]} -> {"shape", "f16": "..."} (judge-core unpack)."""
import base64
import json
import sys

import numpy as np


def pack16(o):
    if isinstance(o, dict):
        if isinstance(o.get("data"), list) and "shape" in o:
            a = np.asarray(o["data"], np.float32).astype("<f2")
            return {"shape": o["shape"], "f16": base64.b64encode(a.tobytes()).decode("ascii")}
        return {k: pack16(v) for k, v in o.items()}
    if isinstance(o, list):
        return [pack16(v) for v in o]
    return o


if __name__ == "__main__":
    src, dst = sys.argv[1], sys.argv[2]
    json.dump(pack16(json.load(open(src, encoding="utf-8"))), open(dst, "w", encoding="utf-8"), separators=(",", ":"))
