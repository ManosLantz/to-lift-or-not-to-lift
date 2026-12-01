"""Build the phone judge page: index.html (judge-core.js and pose-core.js inlined) + the files it loads.

    python build.py --judges <dir: rules.json transformer.json cnn.json>
                    --movenet <dir: movenet-lightning.json/.bin, movenet-multipose.json/.bin>
                    --parity <make_parity.py output with the example> --example wc24_m93b_053 --attempts attempts.csv
                    [--standalone] --out dist

Judges' weights ship as float16 (pack_judges.py; outputs change by < 1e-3). MoveNet weights ship as .bin with
--standalone (any web server) and as base64 text chunks otherwise (the claude.ai artifact host serves only web
media types).
"""
import argparse
import base64
import csv
import json
import shutil
from pathlib import Path

from pack_judges import pack16

HERE = Path(__file__).parent
MEETS = {"wc24": "IPF World Classic Open 2024", "wjr25": "IPF Sub-Junior & Junior Worlds 2025",
         "eu25": "EPF European Open Classic 2025"}


def r(v, nd):
    return None if v is None else round(float(v), nd)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--judges", required=True)
    ap.add_argument("--movenet", required=True)
    ap.add_argument("--parity", required=True)
    ap.add_argument("--example", required=True)
    ap.add_argument("--attempts", required=True)
    ap.add_argument("--out", default=str(HERE / "dist"))
    ap.add_argument("--chunk_mb", type=float, default=7.5)
    ap.add_argument("--cal", default=str(HERE / "test" / "movenet_cal.json"), help="MoveNet -> YOLO joint correction")
    ap.add_argument("--standalone", action="store_true",
                    help="a complete HTML document (for GitHub Pages or any web server); without it, the page body for a claude.ai artifact")
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        shutil.rmtree(out)
    (out / "judges").mkdir(parents=True)
    (out / "movenet").mkdir()

    page = (HERE / "src" / "page.html").read_text(encoding="utf-8")
    for mark, name in (("/*JUDGE_CORE*/", "judge-core.js"), ("/*POSE_CORE*/", "pose-core.js")):
        code = (HERE / "src" / name).read_text(encoding="utf-8")
        assert "</script" not in code.lower() and mark in page
        page = page.replace(mark, code)
    assert "/*STANDALONE_FLAG*/false" in page
    page = page.replace("/*STANDALONE_FLAG*/false", "true" if a.standalone else "false")
    if a.standalone:   # the artifact host adds this skeleton itself; title, metas and font links go to <head>
        cut = page.index("<style>")
        page = ('<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
                '<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">\n'
                + page[:cut] +
                '<style>*, *::before, *::after { box-sizing: border-box; } html, body { margin: 0; }</style>\n'
                '</head>\n<body>\n' + page[cut:] + '\n</body>\n</html>\n')
    (out / "index.html").write_text(page, encoding="utf-8")

    for name in ("rules.json", "transformer.json", "cnn.json"):
        d = json.loads((Path(a.judges) / name).read_text(encoding="utf-8"))
        if name != "rules.json":
            d = pack16(d)
        (out / "judges" / name).write_text(json.dumps(d, separators=(",", ":")), encoding="utf-8")
    if Path(a.cal).exists():
        shutil.copy(a.cal, out / "judges" / "movenet_cal.json")

    # MoveNet Lightning (one person's joints; as accurate as Thunder for the judges, 3.6x faster, 4.6 MB)
    # and MultiPose Lightning (everyone: finds the lifter)
    # + BlazePose Full (squat depth from the side; loaded only when a squat is filmed from the side)
    for model, sub in (("movenet-lightning", "single"), ("movenet-multipose", "multipose"), ("blazepose-full", "blazepose")):
        d = out / "movenet" / sub
        d.mkdir(parents=True)
        mj = json.loads((Path(a.movenet) / f"{model}.json").read_text(encoding="utf-8"))
        blob = b"".join((Path(a.movenet) / p).read_bytes() for g in mj["weightsManifest"] for p in g["paths"])
        if a.standalone:
            (d / "weights.bin").write_bytes(blob)
            mj["weightsManifest"] = [{"paths": ["weights.bin"], "weights": [w for g in mj["weightsManifest"] for w in g["weights"]]}]
            (d / "model.json").write_text(json.dumps(mj, separators=(",", ":")), encoding="utf-8")
            continue
        b64 = base64.b64encode(blob).decode("ascii")
        step = int(a.chunk_mb * 1e6) // 4 * 4
        chunks = []
        for i in range(0, len(b64), step):
            name = f"w{len(chunks) + 1}.txt"
            (d / name).write_text(b64[i:i + step], encoding="ascii")
            chunks.append(name)
        mj["b64_chunks"] = chunks
        mj["weight_bytes"] = len(blob)
        (d / "model.json").write_text(json.dumps(mj, separators=(",", ":")), encoding="utf-8")

    rows = {x["attempt_id"]: x for x in json.loads(Path(a.parity).read_text(encoding="utf-8"))}
    ex = rows[a.example]
    att = {x["attempt_id"]: x for x in csv.DictReader(open(a.attempts, encoding="utf-8"))}[a.example]
    lights = [att["light_1"], att["light_2"], att["light_3"]]
    n_white = sum(x == "white" for x in lights)
    verdict = "Good lift" if att["decision"] == "good" else "No lift"
    card = att.get("card") or "-"
    text = f"{verdict}: {3 - n_white} red, {n_white} white" + (f" · {card} card" if card in ("red", "blue", "yellow") else "")
    meta = json.loads((Path(a.parity).parent / "parity_meta.json").read_text()) if (Path(a.parity).parent / "parity_meta.json").exists() else {}
    W, H = meta.get(a.example, {}).get("W", 640), meta.get(a.example, {}).get("H", 360)
    example = {
        "attempt_id": a.example, "lift": ex["lift"], "meet": MEETS.get(a.example.split("_")[0], ""),
        "W": W, "H": H, "t": [r(v, 4) for v in ex["t"]],
        "kps": [[r(v, 1) for v in f] for f in ex["kps"]],          # per frame x0, y0, x1, y1, ... (null: missing)
        "conf": [[r(c, 2) for c in f] for f in ex["conf"]],
        "ref_lights": lights, "ref_text": text,
    }
    (out / "example.json").write_text(json.dumps(example, separators=(",", ":")), encoding="utf-8")
    sizes = {str(p.relative_to(out)): p.stat().st_size for p in sorted(out.rglob("*")) if p.is_file()}
    for k, v in sizes.items():
        print(f"{v / 1e6:7.2f} MB  {k}")
    print(f"{sum(sizes.values()) / 1e6:7.2f} MB  total")


if __name__ == "__main__":
    main()
